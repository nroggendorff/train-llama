import copy
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
from datasets import (
    Dataset,
    DatasetDict,
    DownloadConfig,
    get_dataset_config_names,
    load_dataset,
    load_from_disk,
)
from tokenizers import ByteLevelBPETokenizer
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from agent import Harness, choose_budget, write_prompt
from config import Config
from sandbox import SandboxError, SandboxPool, build_image, image_folder
from verifier import UnreadableDataset, Verifier, read_task

REPLY_PLACEHOLDER = "REPLYPLACEHOLDER"
FILE_TYPES = ("jsonl", "json", "csv", "parquet")


def retry(config, function):
    for attempt in range(config.max_retries):
        try:
            return function()
        except Exception as error:
            if attempt == config.max_retries - 1:
                print(f"All {config.max_retries} attempts failed")
                raise
            print(f"Attempt {attempt + 1}/{config.max_retries} failed: {error}")
            print(f"Retrying in {2**attempt} seconds...")
            time.sleep(2**attempt)


def stream(config, dataset_id):
    return load_dataset(
        dataset_id,
        split="train",
        streaming=True,
        download_config=DownloadConfig(max_retries=config.max_retries),
    )


def split_template(tokenizer, conversation):
    prefix, suffix = tokenizer.apply_chat_template(
        [*conversation[:-1], {"role": "assistant", "content": REPLY_PLACEHOLDER}],
        tokenize=False,
    ).split(REPLY_PLACEHOLDER)
    return prefix, suffix


def has_chat_setup(config, tokenizer):
    vocabulary = tokenizer.get_vocab()
    return tokenizer.chat_template is not None and all(
        token in vocabulary for token in config.chat_tokens
    )


def special_tokens(config, chat_tokens):
    return {
        "bos_token": config.bos_token,
        "eos_token": config.eos_token,
        "unk_token": config.unknown_token,
        "pad_token": config.padding_token,
        "mask_token": config.mask_token,
        "additional_special_tokens": list(chat_tokens),
    }


def configure_chat(config, tokenizer):
    if has_chat_setup(config, tokenizer):
        print("Tokenizer already has the chat template and chat tokens")
        return tokenizer
    tokenizer.add_special_tokens(special_tokens(config, config.chat_tokens))
    tokenizer.chat_template = config.chat_template
    return tokenizer


def build_tokenizer(config):
    if config.stage_names[0] != "pretrain":
        return retry(
            config, lambda: AutoTokenizer.from_pretrained(config.start_model_id)
        )
    print("Training a tokenizer on the pretraining corpus..")
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(
        (
            [text for text in batch["text"] if text and text.strip()]
            for batch in stream(config, config.pretrain_dataset_id)
            .take(config.pretrain_document_limit)
            .iter(1000)
        ),
        vocab_size=config.vocabulary_size,
        min_frequency=2,
        special_tokens=[
            config.bos_token,
            config.padding_token,
            config.eos_token,
            config.unknown_token,
            config.mask_token,
        ],
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer._tokenizer)
    tokenizer.add_special_tokens(special_tokens(config, ()))
    print(f"Created a tokenizer with {len(tokenizer)} tokens.")
    return tokenizer


def read_conversation(text):
    parts = text.split("<|end|>")
    return [
        turn
        for index in range(0, len(parts) - 1, 2)
        for turn in (
            {"role": "user", "content": parts[index].replace("<|user|>", "").strip()},
            {
                "role": "assistant",
                "content": parts[index + 1].replace("<|bot|>", "").strip(),
            },
        )
    ]


def format_text(text, tokenizer, is_chat):
    conversation = read_conversation(text)
    return (
        tokenizer.apply_chat_template(conversation, tokenize=False)
        if is_chat and conversation
        else tokenizer.bos_token + text + tokenizer.eos_token
    )


def format_batch(texts, tokenizer, is_chat):
    def attempt(text):
        try:
            return format_text(text, tokenizer, is_chat)
        except Exception as error:
            print(f"Formatting error: {error}")
            return None

    formatted = [
        result
        for result in (attempt(text) for text in texts if text and text.strip())
        if result is not None
    ]
    if not formatted:
        raise ValueError("No valid texts found in examples for formatting.")
    return formatted


def text_rows(config, dataset_id, limit, tokenizer, is_chat):
    def generate():
        with tqdm(desc="Processing examples", unit=" examples") as progress:
            for batch in stream(config, dataset_id).take(limit).iter(100):
                for text in format_batch(batch["text"], tokenizer, is_chat):
                    progress.update(1)
                    yield {"text": text}

    return Dataset.from_generator(generate)


def rlhf_examples(config, tokenizer):
    for example in stream(config, config.instruct_dataset_id).shuffle(
        seed=config.seed, buffer_size=config.shuffle_buffer
    ):
        try:
            conversation = read_conversation(example["text"])
            if conversation[-1]["role"] != "assistant":
                continue
            prompt = split_template(tokenizer, conversation)[0]
        except Exception:
            continue

        reply_length = len(
            tokenizer(conversation[-1]["content"], add_special_tokens=False)[
                "input_ids"
            ]
        )
        if (
            0 < reply_length < config.rlhf_max_new_tokens
            and len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            <= config.max_length - config.rlhf_max_new_tokens
        ):
            yield {"prompt": prompt, "conversation": json.dumps(conversation)}


def load_verifiable_rows(config):
    source = config.rlvr_dataset
    download_config = DownloadConfig(max_retries=config.max_retries)
    if os.path.isfile(source):
        file_type = next((name for name in FILE_TYPES if f".{name}" in source), None)
        if file_type is None:
            raise ValueError(f"{source} has to be a {', '.join(FILE_TYPES)} file.")
        splits = load_dataset(
            file_type.replace("jsonl", "json"), data_files=source, streaming=True
        )
    elif os.path.isdir(source):
        splits = load_dataset(source, streaming=True)
    else:
        repo, chosen = "/".join(source.split("/")[:2]), source.split("/")[2:]
        subsets = get_dataset_config_names(repo)
        usual = [name for name in ("default", "main", "all") if name in subsets]
        subset = (chosen or usual or subsets)[0]
        splits = load_dataset(
            repo, subset, streaming=True, download_config=download_config
        )
        print(f"Using subset {subset} out of {len(subsets)}.")

    def size(name):
        known = splits[name].info.splits or {}
        return known[name].num_examples if name in known else 0

    split = max(
        splits,
        key=lambda name: (name == "train", "train" in name, size(name), name == "test"),
    )
    print(f"Using split {split} out of {list(splits)}.")
    return splits[split].shuffle(seed=config.seed, buffer_size=config.shuffle_buffer)


def fold_system_turn(tokenizer, turns):
    if turns[0]["role"] != "system" or len(turns) == 1:
        return turns
    try:
        split_template(tokenizer, [*turns, {"role": "assistant", "content": ""}])
        return turns
    except Exception:
        return [
            {
                "role": "user",
                "content": f"{turns[0]['content']}\n\n{turns[1]['content']}",
            },
            *turns[2:],
        ]


def rlvr_examples(config, tokenizer):
    seen, skipped = set(), Counter()
    try:
        for row in load_verifiable_rows(config):
            if not seen and sum(skipped.values()) >= 1000:
                break
            try:
                task = read_task(row)
                agent = None
                if task["environment"]:
                    request = task["turns"][-1]["content"]
                    agent = {
                        "environment": task["environment"],
                        "budget": choose_budget(request, config.rl_max_commands),
                        "replies": task["replies"],
                    }
                    task["turns"][-1]["content"] = write_prompt(
                        request, agent["environment"], agent["budget"]
                    )
                conversation = [
                    *fold_system_turn(tokenizer, task["turns"]),
                    {"role": "assistant", "content": task["solution"]},
                ]
                prompt = split_template(tokenizer, conversation)[0]
            except UnreadableDataset:
                raise
            except Exception as error:
                skipped[f"{type(error).__name__}: {error}"] += 1
                continue

            key = hash((prompt, json.dumps(agent)))
            if key in seen:
                skipped["duplicate prompt"] += 1
            elif len(
                tokenizer(prompt, add_special_tokens=False)["input_ids"]
            ) > config.max_length - (
                config.rl_episode_tokens if agent else config.rlvr_max_new_tokens
            ):
                skipped["prompt too long"] += 1
            else:
                if not seen:
                    print("Reading prompts and verifiers from", task["columns"])
                seen.add(key)
                yield {
                    "prompt": prompt,
                    "conversation": json.dumps(conversation),
                    "verifier": json.dumps(task["verifier"], default=str),
                    "category": task["category"],
                    "agent": json.dumps(agent),
                    "demonstration": "[]",
                }
    finally:
        if skipped:
            print("Skipped rows:", dict(skipped.most_common(5)))


def prepare_environments(environments):
    environments = {
        image_folder(environment): environment for environment in environments
    }
    ready, failure = set(), None
    for folder, environment in environments.items():
        packages = environment["packages"] + environment["python_packages"]
        print(
            f"Preparing {environment['os']} ({', '.join(packages) or 'nothing added'}).."
        )
        try:
            build_image(environment)
            ready.add(folder)
        except RuntimeError as error:
            failure = error
            print(f"{error}\nSkipping the tasks that need it.")
    if environments and not ready:
        raise failure
    return ready


def check_agent_tasks(config, examples, tokenizer):
    tasks, goals = [
        [json.loads(example[column]) for example in examples]
        for column in ("agent", "verifier")
    ]
    ready = prepare_environments([task["environment"] for task in tasks])
    pool, verifier = SandboxPool(), Verifier(os.cpu_count())
    harness = Harness(tokenizer, config.rl_output_tokens)

    def rehearse(task, goal):
        if image_folder(task["environment"]) not in ready:
            return None
        untouched, sandbox = [pool.open(task["environment"]) for _ in range(2)]
        try:
            turns = harness.replay(sandbox, task["replies"], task["budget"])
            return turns, [
                (reply, verifier.submit(reply, goal, place))
                for reply, place in (
                    ("", untouched),
                    (turns[-1]["content"] if turns else "", sandbox),
                )
            ]
        except SandboxError as error:
            verifier.last_error = str(error)
            return None
        finally:
            untouched.close()
            sandbox.close()

    checked = []
    with ThreadPoolExecutor(4 * os.cpu_count()) as threads:
        for example, task, goal, rehearsal in zip(
            examples,
            tasks,
            goals,
            tqdm(
                threads.map(rehearse, tasks, goals),
                total=len(examples),
                desc="Trying example solutions",
            ),
        ):
            turns, attempts = rehearsal or ([], [])
            passes_untouched, passes = [
                verifier.judge(reply, goal, verdict) > 0 for reply, verdict in attempts
            ] or (True, False)
            checked.append(
                None
                if passes_untouched or (turns and not passes)
                else {
                    **example,
                    "agent": json.dumps(
                        {
                            "environment": task["environment"],
                            "budget": task["budget"],
                        }
                    ),
                    "demonstration": json.dumps(turns),
                }
            )
    pool.shut_down()
    return checked, verifier.last_error


def check_verifiers(_, examples, __):
    verifier = Verifier(os.cpu_count())
    checked = []
    for start in tqdm(range(0, len(examples), 64), desc="Checking verifiers"):
        batch = examples[start : start + 64]
        tasks = [json.loads(example["verifier"]) for example in batch]
        solutions = [
            json.loads(example["conversation"])[-1]["content"] for example in batch
        ]
        checked += [
            (
                example
                if empty_score == 0 and (solution_score > 0 or not solution)
                else None
            )
            for example, solution, empty_score, solution_score in zip(
                batch,
                solutions,
                verifier.score([""] * len(batch), tasks),
                verifier.score(solutions, tasks),
            )
        ]
    return checked, verifier.last_error


def drop_broken_examples(config, examples, tokenizer):
    checked, problems = [None] * len(examples), []
    for is_agent, check in ((False, check_verifiers), (True, check_agent_tasks)):
        indices = [
            index
            for index, example in enumerate(examples)
            if (example["agent"] != "null") == is_agent
        ]
        if indices:
            results, problem = check(
                config, [examples[index] for index in indices], tokenizer
            )
            problems.append(problem)
            for index, result in zip(indices, results):
                checked[index] = result

    kept = [example for example in checked if example]
    if len(kept) < len(examples):
        print(
            f"Dropped {len(examples) - len(kept)} rows whose verifier passes without any work, fails the row's own solution, or can't run."
        )
        print(f"Last problem: {next(filter(None, problems), None)}")
    if len(kept) < config.rlvr_least_rows:
        raise ValueError(
            f"Only {len(kept)} usable rows in {config.rlvr_dataset}, RLVR needs at least {config.rlvr_least_rows}."
        )
    print(
        "Verifiers:",
        dict(Counter(json.loads(example["verifier"])["kind"] for example in kept)),
    )
    return kept


def rl_rows(config, tokenizer, examples):
    if tokenizer.chat_template is None:
        raise ValueError(
            "The tokenizer RL starts from has no chat template, so it can't be used for RL."
        )
    wanted = 2 * config.rl_evaluation_prompts + max(
        config.rl_evaluation_prompts,
        config.rl_steps
        * config.rl_prompts_per_step
        * max(1, torch.cuda.device_count()),
    )
    return [
        example
        for example, _ in zip(
            examples(config, tokenizer), tqdm(range(wanted), desc="Prompts")
        )
    ]


def rlhf_rows(config, _, chat_tokenizer):
    examples = rl_rows(config, chat_tokenizer, rlhf_examples)
    if len(examples) < 3 * config.rl_evaluation_prompts:
        raise ValueError(
            f"Only {len(examples)} usable prompts in {config.instruct_dataset_id}, RLHF needs at least {3 * config.rl_evaluation_prompts}. "
            "read_conversation in dataset.py has to turn its rows into conversations."
        )
    return Dataset.from_list(examples)


def rlvr_rows(config, _, chat_tokenizer):
    return Dataset.from_list(
        drop_broken_examples(
            config, rl_rows(config, chat_tokenizer, rlvr_examples), chat_tokenizer
        )
    )


BUILDERS = {
    "pretrain": lambda config, tokenizer, _: text_rows(
        config,
        config.pretrain_dataset_id,
        config.pretrain_document_limit,
        tokenizer,
        False,
    ),
    "instruct": lambda config, _, chat_tokenizer: text_rows(
        config,
        config.instruct_dataset_id,
        config.instruct_document_limit,
        chat_tokenizer,
        True,
    ),
    "rlhf": rlhf_rows,
    "rlvr": rlvr_rows,
}


def build(config):
    tokenizer = build_tokenizer(config)
    chat_tokenizer = (
        configure_chat(config, copy.deepcopy(tokenizer))
        if "instruct" in config.stage_names
        else tokenizer
    )
    return (
        DatasetDict(
            {
                name: BUILDERS[name](config, tokenizer, chat_tokenizer)
                for name in config.stage_names
            }
        ),
        tokenizer,
    )


def load(config):
    if not os.path.isdir(config.dataset_directory):
        return build(config)
    datasets = load_from_disk(config.dataset_directory)
    if "rlvr" in datasets:
        prepare_environments(
            [
                json.loads(task)["environment"]
                for task in datasets["rlvr"]["agent"]
                if task != "null"
            ]
        )
    return datasets, AutoTokenizer.from_pretrained(config.tokenizer_directory)


if __name__ == "__main__":
    config = Config()
    datasets, tokenizer = build(config)
    datasets.save_to_disk(config.dataset_directory)
    tokenizer.save_pretrained(config.tokenizer_directory)

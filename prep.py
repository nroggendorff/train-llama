import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import torch
import warnings

from datasets import (
    load_dataset,
    get_dataset_config_names,
    Dataset,
    DownloadConfig,
)
from tokenizers import ByteLevelBPETokenizer
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    LlamaConfig,
    LlamaForCausalLM,
)
import torch.distributed as dist

from agent import Harness, choose_budget, write_prompt
from config import Config
from rlhf import split_template
from sandbox import SandboxError, SandboxPool, build_image, image_folder
from verifier import UnreadableDataset, Verifier, read_task
from util import *

config = Config()
download_config = DownloadConfig(max_retries=config.MAX_RETRIES)

warnings.filterwarnings(
    "ignore", category=FutureWarning, module="torch.utils.checkpoint"
)
warnings.filterwarnings("ignore", message=".*Flash Attention 2.0.*")

MINIMUM_VERIFIABLE_PROMPTS = 48
FILE_TYPES = ("jsonl", "json", "csv", "parquet")


def load_model(tokenizer):
    if dist.is_initialized():
        dist.barrier()

    try:
        model_path = (
            config.INPUT_REPO + f"-{config.INST_SUFFIX}"
            if config.INSTRUCT_FINETUNE_BOOL and config.RESUME
            else config.INPUT_REPO
        )

        model = retry_on_failure(
            lambda: AutoModelForCausalLM.from_pretrained(model_path, use_cache=False)
        )
        model.resize_token_embeddings(len(tokenizer))
    except Exception as e:
        print(f"Failed to load model from {model_path}: {e}")
        raise

    if dist.is_initialized():
        dist.barrier()

    return model


def create_model(tokenizer):
    torch.manual_seed(config.SEED)
    torch.cuda.manual_seed_all(config.SEED)

    hidden_size = config.HIDDEN_SIZE
    num_hidden_layers = config.NUM_HIDDEN_LAYERS
    num_attention_heads = config.NUM_ATTENTION_HEADS
    num_key_value_heads = config.NUM_KEY_VALUE_HEADS
    intermediate_size = config.INTERMEDIATE_SIZE

    actual_head_dim = hidden_size // num_attention_heads

    print(
        f"Creating model targeting ~{config.TARGET_PARAMETERS} params, hidden_size={hidden_size}, "
        f"num_hidden_layers={num_hidden_layers}, num_attention_heads={num_attention_heads}, "
        f"num_key_value_heads={num_key_value_heads}, head_dim={actual_head_dim}, "
        f"intermediate_size={intermediate_size}, tie_word_embeddings={config.TIE_WORD_EMBEDDINGS}"
    )
    model_config = LlamaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=config.MAX_LENGTH,
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        use_cache=False,
        pad_token_id=getattr(tokenizer, "pad_token_id", 0),
        bos_token_id=getattr(tokenizer, "bos_token_id", 1),
        eos_token_id=getattr(tokenizer, "eos_token_id", 2),
        tie_word_embeddings=config.TIE_WORD_EMBEDDINGS,
    )

    try:
        model = LlamaForCausalLM(model_config)
    except Exception as e:
        print(f"Failed to create model with the derived topology: {e}")
        raise

    try:
        model.resize_token_embeddings(len(tokenizer))
    except Exception:
        pass

    return model


def load_data():
    return load_dataset(
        (
            config.INSTRUCT_DATASET
            if config.INSTRUCT_FINETUNE_BOOL or config.RLHF_BOOL
            else config.INPUT_DATASET
        ),
        split="train",
        streaming=True,
        download_config=download_config,
    )


def load_full_dataset():
    return load_dataset(
        config.INPUT_DATASET,
        split="train",
        streaming=True,
        download_config=download_config,
    )


def format_prompts(examples, tokenizer, isinst):
    custom_processor = config.get_custom_processor()

    def process_text(text):
        if not text or len(text.strip()) == 0:
            return None
        try:
            return custom_processor(text, tokenizer, isinst)
        except Exception as e:
            print(f"Custom processor error: {e}")
            return None

    texts = [
        t for t in (process_text(text) for text in examples["text"]) if t is not None
    ]

    if len(texts) == 0:
        raise ValueError("No valid texts found in examples for formatting.")

    return {"text": texts}


def create_tokenizer(training_corpus):
    tokenizer = ByteLevelBPETokenizer()
    special_tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    tokenizer.train_from_iterator(
        training_corpus,
        vocab_size=config.VOCAB_SIZE,
        min_frequency=2,
        special_tokens=special_tokens,
    )
    fast_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer._tokenizer)
    return fast_tokenizer


def load_tokenizer():
    def do_load():
        if config.INPUT_TOKENIZER != config.INPUT_REPO and not config.RESUME:
            return AutoTokenizer.from_pretrained(config.INPUT_TOKENIZER)
        return AutoTokenizer.from_pretrained(
            config.INPUT_REPO + f"-{config.INST_SUFFIX}"
            if config.INSTRUCT_FINETUNE_BOOL and config.RESUME
            else config.INPUT_REPO
        )

    return retry_on_failure(do_load)


def get_training_corpus(dataset):
    buffer = []
    for i, example in enumerate(dataset):
        if example["text"] and len(example["text"].strip()) > 0:
            buffer.append(example["text"])
            if len(buffer) >= 1000:
                yield buffer
                buffer = []
    if buffer:
        yield buffer


def configure_tokenizer(tokenizer):
    if config.INSTRUCT_FINETUNE_BOOL and check_tokenizer_has_instruct_config(tokenizer):
        print("Skipping tokenizer configuration - already configured for instructions")
        return

    special_tokens = config.SPECIAL_TOKENS.copy()

    if (
        not config.INSTRUCT_FINETUNE_BOOL
        and "additional_special_tokens" in special_tokens
    ):
        special_tokens["additional_special_tokens"] = []

    tokenizer.add_special_tokens(special_tokens)

    if config.INSTRUCT_FINETUNE_BOOL:
        additional_tokens = special_tokens.get("additional_special_tokens", [])
        if len(additional_tokens) >= 2:
            tokenizer.user_token_id = tokenizer.convert_tokens_to_ids(
                additional_tokens[0]
            )
            tokenizer.assistant_token_id = tokenizer.convert_tokens_to_ids(
                additional_tokens[1]
            )

        tokenizer.chat_template = config.CHAT_TEMPLATE


def batch_generator(dataset, batch_size):
    current_batch = []
    for example in dataset:
        current_batch.append(example)
        if len(current_batch) >= batch_size:
            yield current_batch
            current_batch = []
    if current_batch:
        yield current_batch


class ConversationRecorder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.conversation = None

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def apply_chat_template(self, conversation, **kwargs):
        self.conversation = conversation
        return self.tokenizer.apply_chat_template(conversation, **kwargs)


def generate_rl_examples(tokenizer):
    custom_processor = config.get_custom_processor()

    for example in load_data().shuffle(seed=config.SEED, buffer_size=10000):
        recorder = ConversationRecorder(tokenizer)
        try:
            custom_processor(example["text"], recorder, True)
            conversation = recorder.conversation
            if conversation[-1]["role"] != "assistant":
                continue
            prompt = split_template(tokenizer, conversation)[0]
        except Exception:
            continue

        reply_length = len(tokenizer(conversation[-1]["content"])["input_ids"])
        if (
            0 < reply_length < config.RL_MAX_NEW_TOKENS
            and len(tokenizer(prompt)["input_ids"])
            <= config.MAX_LENGTH - config.RL_MAX_NEW_TOKENS
        ):
            yield {"prompt": prompt, "conversation": json.dumps(conversation)}


def load_verifiable_rows():
    source = config.VERIFIER_DATASET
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
    return splits[split].shuffle(seed=config.SEED, buffer_size=10000)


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


def generate_rlvr_examples(tokenizer):
    seen, skipped = set(), Counter()
    try:
        for row in load_verifiable_rows():
            if not seen and sum(skipped.values()) >= 1000:
                break
            try:
                task = read_task(row)
                agent = None
                if task["environment"]:
                    request = task["turns"][-1]["content"]
                    agent = {
                        "environment": task["environment"],
                        "budget": choose_budget(request, config.RL_MAX_COMMANDS),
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
            elif len(tokenizer(prompt)["input_ids"]) > config.MAX_LENGTH - (
                config.RL_EPISODE_TOKENS if agent else config.RL_MAX_NEW_TOKENS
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
    ready = set()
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
    if not ready:
        raise failure
    return ready


def check_agent_tasks(examples, tokenizer):
    tasks, goals = [
        [json.loads(example[column]) for example in examples]
        for column in ("agent", "verifier")
    ]
    ready = prepare_environments([task["environment"] for task in tasks])
    pool, verifier = SandboxPool(), Verifier(os.cpu_count())
    harness = Harness(tokenizer, config.RL_OUTPUT_TOKENS)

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
    return checked, verifier.last_error


def check_verifiers(examples, _):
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


def drop_broken_examples(examples, tokenizer):
    checked, problems = [None] * len(examples), []
    for is_agent, check in ((False, check_verifiers), (True, check_agent_tasks)):
        indices = [
            index
            for index, example in enumerate(examples)
            if (example["agent"] != "null") == is_agent
        ]
        if indices:
            results, problem = check([examples[index] for index in indices], tokenizer)
            problems.append(problem)
            for index, result in zip(indices, results):
                checked[index] = result

    kept = [example for example in checked if example]
    if len(kept) < len(examples):
        print(
            f"Dropped {len(examples) - len(kept)} rows whose verifier passes without any work, fails the row's own solution, or can't run."
        )
        print(f"Last problem: {next(filter(None, problems), None)}")
    if len(kept) < MINIMUM_VERIFIABLE_PROMPTS:
        raise ValueError(
            f"Only {len(kept)} usable rows in {config.VERIFIER_DATASET}, RLVR needs at least {MINIMUM_VERIFIABLE_PROMPTS}."
        )
    print(
        "Verifiers:",
        dict(Counter(json.loads(example["verifier"])["kind"] for example in kept)),
    )
    return kept


def prepare_rl():
    print("Getting Tokenizer..")
    source_repo = config.RL_OUTPUT_REPO if config.RESUME else config.INSTRUCT_REPO
    tokenizer = retry_on_failure(lambda: AutoTokenizer.from_pretrained(source_repo))
    if tokenizer.chat_template is None:
        raise ValueError(
            f"{source_repo} has no chat template, so it can't be used for RL."
        )

    print("Collecting prompts..")
    wanted = 2 * config.RL_EVALUATION_PROMPTS + max(
        config.RL_EVALUATION_PROMPTS,
        config.RL_STEPS
        * config.RL_PROMPTS_PER_STEP
        * max(1, torch.cuda.device_count()),
    )
    examples = [
        example
        for example, _ in zip(
            (generate_rlvr_examples if config.RLVR_BOOL else generate_rl_examples)(
                tokenizer
            ),
            tqdm(range(wanted), desc="Prompts"),
        )
    ]
    if config.RLVR_BOOL:
        examples = drop_broken_examples(examples, tokenizer)
    elif len(examples) < 3 * config.RL_EVALUATION_PROMPTS:
        raise ValueError(
            f"Only {len(examples)} usable prompts in {config.INSTRUCT_DATASET}, RLHF needs at least {3 * config.RL_EVALUATION_PROMPTS}. "
            "CUSTOM_PROCESSOR has to build a conversation and pass it to tok.apply_chat_template."
        )

    print("Saving Prepared Data..")
    Dataset.from_list(examples).save_to_disk("prepared_dataset")
    tokenizer.save_pretrained("prepared_tokenizer")
    for repo, folder in (
        (source_repo, "prepared_model"),
        (config.INSTRUCT_REPO, "prepared_reference"),
    ):
        model = retry_on_failure(
            lambda: AutoModelForCausalLM.from_pretrained(repo, use_cache=False)
        )
        if len(tokenizer) > model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(len(tokenizer))
        model.to(
            torch.bfloat16
            if config.BF16
            else torch.float16 if config.FP16 else torch.float32
        ).save_pretrained(folder)
    print("Prepared data saved.")


def main(is_inst=config.INSTRUCT_FINETUNE_BOOL):
    if config.RL_BOOL:
        return prepare_rl()

    print("Getting Tokenizer..")
    if (
        config.INSTRUCT_FINETUNE_BOOL
        or config.RESUME
        or config.INPUT_TOKENIZER != config.INPUT_REPO
    ):
        tokenizer = load_tokenizer()
        print(f"Got Tokenizer with size {len(tokenizer)}.")

        print("Loading Data..")
        dataset = load_data()
        print("Loaded data.")
    else:
        print("Loading full dataset for tokenizer creation..")
        full_dataset = load_full_dataset()
        print("Making Corpus from full dataset..")
        training_corpus = get_training_corpus(full_dataset)
        print("Made Corpus.")
        tokenizer = create_tokenizer(training_corpus)
        print(f"Created Tokenizer with size {len(tokenizer)}.")

        print("Loading Data..")
        dataset = load_data()
        print("Loaded data.")

    print("Configuring Tokenizer..")
    configure_tokenizer(tokenizer)
    print("Tokenizer Configured.")

    print("Processing and saving data in streaming mode..")

    def generate_examples():
        with tqdm(desc="Processing examples", unit=" examples") as pbar:
            for batch in batch_generator(dataset, 100):
                texts = format_prompts(
                    {"text": [item["text"] for item in batch]},
                    tokenizer,
                    config.INSTRUCT_FINETUNE_BOOL,
                )["text"]
                for text in texts:
                    pbar.update(1)
                    yield {"text": text}

    final_dataset = Dataset.from_generator(generate_examples)

    print("Getting Model..")
    try:
        model = (
            load_model(tokenizer)
            if is_inst or config.RESUME
            else create_model(tokenizer)
        )
        print("Got Model.")
    except Exception as e:
        print(f"Failed to initialize model: {e}")
        raise

    if config.BF16:
        model = model.to(torch.bfloat16)
    elif config.FP16:
        model = model.half()

    print("Saving Prepared Data..")
    final_dataset.save_to_disk("prepared_dataset")
    tokenizer.save_pretrained("prepared_tokenizer")
    model.save_pretrained("prepared_model")
    print("Prepared data saved.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Critical error in main: {e}")
        import traceback

        traceback.print_exc()
        if config.IS_SPACE:
            try:
                from util import Space

                Space().stop(e)
            except Exception:
                pass
        raise

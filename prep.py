import json
from tqdm import tqdm
import torch
import warnings

from datasets import load_dataset, Dataset, DownloadConfig
from tokenizers import ByteLevelBPETokenizer
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    LlamaConfig,
    LlamaForCausalLM,
)
import torch.distributed as dist

from config import Config
from rlhf import split_template
from util import *

config = Config()
download_config = DownloadConfig(max_retries=config.MAX_RETRIES)

warnings.filterwarnings(
    "ignore", category=FutureWarning, module="torch.utils.checkpoint"
)
warnings.filterwarnings("ignore", message=".*Flash Attention 2.0.*")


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


def prepare_rlhf():
    print("Getting Tokenizer..")
    source_repo = config.RL_OUTPUT_REPO if config.RESUME else config.INSTRUCT_REPO
    tokenizer = retry_on_failure(lambda: AutoTokenizer.from_pretrained(source_repo))
    if tokenizer.chat_template is None:
        raise ValueError(
            f"{source_repo} has no chat template, so it can't be used for RLHF."
        )

    print("Collecting prompts..")
    wanted = 2 * config.RL_EVALUATION_PROMPTS + (
        config.RL_STEPS * config.RL_PROMPTS_PER_STEP * max(1, torch.cuda.device_count())
    )
    examples = [
        example
        for example, _ in zip(
            generate_rl_examples(tokenizer), tqdm(range(wanted), desc="Prompts")
        )
    ]
    if len(examples) < 3 * config.RL_EVALUATION_PROMPTS:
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
    if config.RLHF_BOOL:
        return prepare_rlhf()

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

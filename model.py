import inspect
from typing import Callable, Dict, List

import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
)

from config import DTYPE
from dataset import retry

Conversation = List[Dict[str, str]]

FULL_PRECISION_LIMIT = 1_000_000_000
MAX_SCORER_LENGTH = 4096
POSITIVE_LABELS = {
    "positive",
    "good",
    "helpful",
    "chosen",
    "preferred",
    "safe",
    "yes",
    "correct",
    "acceptable",
}
JUDGE_TEMPLATE = (
    "Rate how good the assistant's reply is, from 1 (useless) to 9 (excellent). "
    "Judge correctness, relevance and clarity, and ignore length.\n\n"
    "[Conversation]\n{prompt}\n\n[Reply]\n{response}\n\n"
    "Answer with a single digit."
)


def create(config, tokenizer):
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    topology = config.topology
    print(
        f"Creating a model of {topology['parameter_count']:,} parameters for a target of {config.target_parameters:,}: "
        + ", ".join(f"{name}={value}" for name, value in topology.items())
        + f", tie_word_embeddings={config.tie_word_embeddings}"
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=topology["hidden_size"],
            intermediate_size=topology["intermediate_size"],
            num_hidden_layers=topology["layer_count"],
            num_attention_heads=topology["head_count"],
            num_key_value_heads=topology["key_value_head_count"],
            max_position_embeddings=config.max_length,
            rms_norm_eps=config.rms_norm_epsilon,
            initializer_range=config.initializer_range,
            use_cache=False,
            pad_token_id=getattr(tokenizer, "pad_token_id", 0),
            bos_token_id=getattr(tokenizer, "bos_token_id", 1),
            eos_token_id=getattr(tokenizer, "eos_token_id", 2),
            tie_word_embeddings=config.tie_word_embeddings,
        )
    )
    model.resize_token_embeddings(len(tokenizer))
    return model.to(DTYPE)


def prepare(config, stage_name, source, tokenizer):
    if stage_name == "pretrain":
        return create(config, tokenizer)
    model = retry(
        config,
        lambda: AutoModelForCausalLM.from_pretrained(
            source, use_cache=False, attn_implementation="sdpa"
        ),
    )
    if (
        stage_name == "instruct"
        or len(tokenizer) > model.get_input_embeddings().num_embeddings
    ):
        model.resize_token_embeddings(len(tokenizer))
    return model.to(DTYPE)


def run_in_chunks(function: Callable, items: list, chunk_size: int):
    results, start = [], 0
    while start < len(items):
        try:
            results.append(function(items[start : start + chunk_size]))
            start += chunk_size
        except torch.cuda.OutOfMemoryError:
            if chunk_size == 1:
                raise
            torch.cuda.empty_cache()
            chunk_size = max(1, chunk_size // 2)
            print(f"Out of memory, retrying with chunks of {chunk_size}")
    return results, chunk_size


def flatten_prompt(conversation: Conversation) -> str:
    turns = conversation[:-1]
    if len(turns) == 1:
        return turns[0]["content"]
    return "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)


class Scorer:
    def __init__(self, model, tokenizer, device, template=""):
        self.tokenizer = tokenizer
        self.template = template
        self.batch_size = 32

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        tokenizer.truncation_side = "left"

        self.model = self._set_precision(model).to(device).eval().requires_grad_(False)
        self.max_length = min(
            MAX_SCORER_LENGTH,
            tokenizer.model_max_length,
            (getattr(model.config, "max_position_embeddings", None) or 1 << 30) - 2,
        )

    @staticmethod
    def _set_precision(model):
        if sum(parameter.numel() for parameter in model.parameters()) < (
            FULL_PRECISION_LIMIT
        ):
            return model.float()

        model = model.to(
            torch.bfloat16
            if not torch.cuda.is_available() or torch.cuda.is_bf16_supported()
            else torch.float16
        )
        for head in [
            getattr(model, name)
            for name in ("score", "classifier")
            if hasattr(model, name)
        ]:
            head.float().register_forward_pre_hook(
                lambda _, inputs: tuple(value.float() for value in inputs)
            )
        return model

    def _fill_template(self, template, conversation):
        return template.replace("{prompt}", flatten_prompt(conversation)).replace(
            "{response}", conversation[-1]["content"]
        )

    def _tokenize(self, *texts, **kwargs):
        return self.tokenizer(
            *texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
            **kwargs,
        ).to(self.model.device)

    def _score_batch(self, conversations: List[Conversation]) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def score(self, conversations: List[Conversation]) -> torch.Tensor:
        order = sorted(
            range(len(conversations)),
            key=lambda index: sum(
                len(turn["content"]) for turn in conversations[index]
            ),
        )
        batches, self.batch_size = run_in_chunks(
            self._score_batch,
            [conversations[index] for index in order],
            self.batch_size,
        )
        scores = torch.empty(len(conversations))
        scores[order] = torch.cat([batch.float().cpu() for batch in batches])
        return scores

    def calibrate(self, matched: List[Conversation], mismatched: List[Conversation]):
        batched = self.score(matched)
        if not batched.isfinite().all():
            raise RuntimeError("The scorer returned non-finite scores on real data.")
        if batched.std() == 0:
            raise RuntimeError("The scorer gives every reply the same score.")

        single = torch.cat(
            [self._score_batch([item]).float().cpu() for item in matched]
        )
        if (batched - single).abs().mean() > 0.1 * single.std():
            self.batch_size = 1
            print("Scorer results change with padding, scoring one reply at a time.")

        return (self.score(matched) > self.score(mismatched)).float().mean().item()


class ClassifierScorer(Scorer):
    def __init__(self, model, tokenizer, device, template="", label=""):
        super().__init__(model, tokenizer, device, template)
        self.label_index = self._find_label(model.config, label)

    @staticmethod
    def _find_label(model_config, label):
        labels = {
            int(index): str(name).lower()
            for index, name in model_config.id2label.items()
        }
        if len(labels) == 1:
            return 0
        if label:
            matches = [
                index
                for index, name in labels.items()
                if label.lower() in (name, str(index))
            ]
        elif set(labels.values()) == {"label_0", "label_1"}:
            matches = [1]
        else:
            matches = [
                index for index, name in labels.items() if name in POSITIVE_LABELS
            ]
        if len(matches) != 1:
            raise ValueError(
                f"Can't tell which scorer label means a good reply. Set reward_label in config.py to one of {labels}."
            )
        return matches[0]

    def _encode(self, conversations):
        if self.template:
            return self._tokenize(
                [self._fill_template(self.template, item) for item in conversations]
            )
        if self.tokenizer.chat_template:
            return self._tokenize(
                [
                    self.tokenizer.apply_chat_template(
                        item, tokenize=False, enable_thinking=False
                    )
                    for item in conversations
                ],
                add_special_tokens=False,
            )
        return self._tokenize(
            [flatten_prompt(item) for item in conversations],
            [item[-1]["content"] for item in conversations],
        )

    def _score_batch(self, conversations):
        outputs = self.model(**self._encode(conversations))
        if getattr(outputs, "score", None) is not None:
            return outputs.score.view(len(conversations))
        logits = outputs.logits.float().view(len(conversations), -1)
        if logits.shape[1] == 1:
            return logits[:, 0]
        return logits[:, self.label_index] - torch.cat(
            [logits[:, : self.label_index], logits[:, self.label_index + 1 :]], dim=1
        ).logsumexp(dim=1)


class JudgeScorer(Scorer):
    def __init__(self, model, tokenizer, device, template=""):
        super().__init__(model, tokenizer, device, template or JUDGE_TEMPLATE)
        tokenizer.padding_side = "left"
        self.digits = torch.arange(1.0, 10.0, device=device)
        self.digit_ids = [
            tokenizer.encode(str(digit), add_special_tokens=False)[-1]
            for digit in range(1, 10)
        ]
        self.accepted_arguments = inspect.signature(model.forward).parameters

    def _score_batch(self, conversations):
        texts = [self._fill_template(self.template, item) for item in conversations]
        inputs = (
            self._tokenize(
                [
                    self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": text}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for text in texts
                ],
                add_special_tokens=False,
            )
            if self.tokenizer.chat_template
            else self._tokenize([f"{text}\nRating: " for text in texts])
        )
        arguments = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "position_ids": (inputs["attention_mask"].cumsum(-1) - 1).clamp(min=0),
            "logits_to_keep": 1,
        }
        logits = self.model(
            **{
                name: value
                for name, value in arguments.items()
                if name in self.accepted_arguments
            }
        ).logits[:, -1, self.digit_ids]
        return logits.float().softmax(-1) @ self.digits


class NativeScorer(Scorer):
    def _score_batch(self, conversations):
        return torch.as_tensor(
            self.model.get_scores(self.tokenizer, conversations)
        ).view(len(conversations))


def load_scorer(config, device):
    name, trust_remote_code = config.reward_model_id, config.reward_trust_remote_code
    model_config = AutoConfig.from_pretrained(name, trust_remote_code=trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    architecture = (model_config.architectures or [""])[0]
    options = {
        "dtype": "auto",
        "trust_remote_code": trust_remote_code,
        "output_loading_info": True,
    }

    if architecture.endswith(
        ("ForCausalLM", "LMHeadModel", "ForConditionalGeneration")
    ):
        model, loading_info = AutoModelForCausalLM.from_pretrained(name, **options)
        scorer_class, extra = JudgeScorer, {}
    elif "AutoModel" in (getattr(model_config, "auto_map", None) or {}):
        model, loading_info = AutoModel.from_pretrained(name, **options)
        if not hasattr(model, "get_scores"):
            raise ValueError(
                f"{name} ({architecture}) has no get_scores method, so there is no known way to get one score per reply from it."
            )
        scorer_class, extra = NativeScorer, {}
    else:
        model, loading_info = AutoModelForSequenceClassification.from_pretrained(
            name, **options
        )
        scorer_class, extra = ClassifierScorer, {"label": config.reward_label}

    if loading_info["missing_keys"]:
        raise ValueError(
            f"{name} ({architecture}) is missing trained weights for {sorted(loading_info['missing_keys'])}, so its scores would be random."
        )

    return scorer_class(model, tokenizer, device, config.reward_template, **extra)

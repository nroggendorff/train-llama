# Train LLaMA

A containerized pipeline for training and fine-tuning LLaMA models using DeepSpeed and Hugging Face's TRL library.

## Overview

This project provides a streamlined workflow for training LLaMA models with the following features:

- Configurable model architecture and training parameters
- Support for pre-training, instruction fine-tuning, and RLHF against any scorer model
- Distributed training using DeepSpeed
- Automatic data preprocessing and tokenization
- Hugging Face Hub integration for model hosting

## Configuration

The training pipeline can be configured through environment variables. Reference the [config file](./config.py) for available parameters:

Key parameters include:

- `BATCH_SIZE`: Training batch size
- `EPOCHS`: Number of training epochs
- `LEARNING_RATE`: Model learning rate
- `MAX_LENGTH`: Maximum sequence length
- `INPUT_DATASET`: Dataset for pre-training
- `INSTRUCT_DATASET`: Dataset for instruction fine-tuning
- `INPUT_TOKENIZER`: Pre-trained tokenizer to use (skips tokenizer creation)
- `OUTPUT_REPO`: Target repository for saving models
- `CUSTOM_PROCESSOR`: Custom dataset processing function (see below)
- `PRECISION`: `auto` (default), `bf16`, `fp16`, or `fp32`. `auto` uses bf16 on GPUs that support it (Ampere and newer) and falls back to fp16 otherwise, since bf16 avoids fp16's loss-scaling instability.
- `TIE_WORD_EMBEDDINGS`: `true` (default) or `false`. Tying the input/output embeddings meaningfully reduces parameter count for small models (the embedding table alone can be ~40% of total parameters at the default 200M/52k-vocab settings), leaving more of the parameter budget for the transformer body.
- `NUM_KEY_VALUE_HEADS`: Overrides the auto-computed number of key/value heads used for grouped-query attention (GQA). By default this is derived from `NUM_ATTENTION_HEADS` (roughly a 4:1 ratio, adjusted to the nearest valid divisor).
- `MAX_CONSECUTIVE_NAN_STEPS`: Number of consecutive non-finite loss values tolerated before training aborts with an error (default 50). Individual non-finite steps are skipped (not backpropagated) rather than corrupting the model.

### Custom Dataset Processing

The `CUSTOM_PROCESSOR` environment variable allows you to define custom logic for processing your dataset. This is useful when working with datasets in different formats.

The processor should contain the body of a Python function (without the `def` statement) that:
- Takes three parameters: `text`, `tok`, and `isinst`
- Processes the text according to your format
- Stores the result in a variable named `result`

**Example for simple text wrapping:**
```python
result = tok.bos_token + text.strip() + tok.eos_token
```

**Example for JSON-based datasets:**
```python
import json; data = json.loads(text); result = tok.bos_token + data['content'] + tok.eos_token
```

**Example for custom chat format:**
```python
messages = []; lines = text.split('\n'); [messages.append({'role': 'user' if i % 2 == 0 else 'assistant', 'content': line}) for i, line in enumerate(lines) if line.strip()]; result = tok.apply_chat_template(messages, tokenize=False) if isinst else tok.bos_token + text + tok.eos_token
```

## RLHF

Set `REWARD_MODEL` to a scorer on the Hub and the pipeline gains a third phase after instruction fine-tuning. In a Space the handoff is automatic. Anywhere else, run the phase with `RLHF=true`. The result is saved to `OUTPUT_REPO-<size>-rl`.

Each step samples several replies per prompt, scores them, and ranks them against each other:

- **Reward**: clearly better than the other replies to the same prompt.
- **Punish**: clearly worse, or cut off before finishing.
- **Discard**: too close to call. These are skipped, which also saves training time.

Within a reply, rewards and punishments are weighted by token entropy, so they land mostly where the model was unsure. The weights average to 1 over the reply, and the drift penalty still covers every token equally.

Only the order within a prompt matters, so scorers with different score ranges need no tuning. Prompts come from `INST_DS` through the same `CUSTOM_PROCESSOR`, which must call `tok.apply_chat_template`.

| Variable | Default | Meaning |
|---|---|---|
| `REWARD_MODEL` | | Scorer model. Setting it enables the phase. |
| `RLHF` | `false` | Runs the phase. Managed automatically in a Space. |
| `INSTRUCT_REPO` | `OUTPUT_REPO-<size>-it` | Chat model to start from. |
| `REWARD_TEMPLATE` | | Overrides the scorer's input format, using `{prompt}` and `{response}`. |
| `REWARD_LABEL` | | Which label means a good reply, for scorers with several labels. |
| `REWARD_TRUST_REMOTE_CODE` | `false` | Allows scorers that ship their own code. |
| `RL_STEPS` | `300` | Rollout and update rounds. |
| `RL_PROMPTS_PER_STEP` | `8` | Prompts per GPU per step. |
| `RL_ROLLOUTS` | `8` | Replies per prompt. |
| `RL_MAX_NEW_TOKENS` | `256` | Reply length limit. |
| `RL_LEARNING_RATE` | `2e-5` | Upper limit. It is lowered automatically when the model drifts too fast. |
| `RL_TARGET_KL` | `0.1` | How far the model may drift from the instruct model, in nats per token. |

`BATCH_SIZE` sets the training micro-batch and only affects speed and memory.

### Supported scorers

| Scorer | How it is used |
|---|---|
| Reward models with a sequence classification head | Its chat template if it has one, otherwise a prompt and reply pair |
| Classifiers with several labels | Log-odds of the good label |
| Chat or base language models | Asked for a 1 to 9 rating, read from the logits in one pass |
| Custom code with `get_scores` | Called directly, needs `REWARD_TRUST_REMOTE_CODE=true` |

Scorers need `safetensors` weights, because `transformers` refuses to load `.bin` files on this version of PyTorch.

### Safeguards

- The scorer is checked on real data first. A constant, inverted, or headless scorer stops the run, and a scorer that barely reacts to the prompt prints a warning.
- The model is compared with the instruct model on held-out prompts as it trains, and the best snapshot is kept.
- The final snapshot must beat the instruct model on a second set of unseen prompts, otherwise nothing is saved.

These checks trust the scorer. A scorer with bad taste will still produce a model with bad taste.

## Requirements

- a huggingface account
- a huggingface token with write access
- linked payment information with at least ten USD balance
- a prepaid debit card; reference [this post](https://huggingface.co/posts/nroggendorff/896561565033687) to know how to use it without risk of going bankrupt. (optional)

Dependencies are managed through the [requirements script](./installer.sh).

## Usage

Duplicate [nroggendorff/train-llama](https://huggingface.co/spaces/nroggendorff/train-llama) and configure variables and secrets.

[Duplicate Space Hotlink](https://huggingface.co/spaces/nroggendorff/train-llama?duplicate=true)
The first run must use `RESUME=false` and `INST=false`.

## License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.

## Contributing

Contributions are welcome! Please adhere to [CONTRIBUTING](./CONTRIBUTING.md).

## Notes

- The pipeline uses Git LFS for handling large files.
- Models are automatically pushed to Hugging Face Hub when running as a Space.
- When `INPUT_TOKENIZER` is set, tokenizer creation is skipped on the first run, and only the required data is loaded.
- Each run saves a small `training_state.json` alongside the model (recording the global step and whether training fully finished). On the next `RESUME=true` run, this lets the learning-rate schedule continue smoothly instead of re-warming-up from scratch every time the Space restarts.
- The Space variables `RESUME` and `INST` are managed automatically once a run pushes a checkpoint: if a run is stopped early by the timeout, `RESUME` is flipped to `true` so the next restart continues the same phase; once a phase (pretraining or instruction fine-tuning) genuinely finishes all its steps, the pipeline advances on its own (pretraining hands off to instruction fine-tuning with `RESUME` reset to `false`; instruction fine-tuning hands off to RLHF when `REWARD_MODEL` is set; the last phase pauses the Space when done).

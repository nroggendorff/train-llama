# Train LLaMA

A containerized pipeline for training and fine-tuning LLaMA models using DeepSpeed and Hugging Face's TRL library.

## Overview

This project provides a streamlined workflow for training LLaMA models with the following features:

- Configurable model architecture and training parameters
- Support for pre-training, instruction fine-tuning, RLHF against any scorer model, and RLVR on any dataset with verifiers, including agent tasks in a real terminal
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
| `INSTRUCT_REPO` | `OUTPUT_REPO-<size>-it` | Chat model to start from. Managed automatically in a Space. |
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

## RLVR

The last phase reinforces replies that pass a check. By default it trains the model as a terminal agent on [open-thoughts/OpenThoughts-Agent-v1-RL](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-RL). Set `RLVR_DS` to another dataset to train on that, or to `none` to skip the phase.

It runs after RLHF if `REWARD_MODEL` is also set, otherwise straight after instruction fine-tuning. In a Space the handoff is automatic. Anywhere else, run the phase with `RLVR=true`. The result is saved to `OUTPUT_REPO-<size>-rlvr`.

### Dataset

`RLVR_DS` is a dataset on the Hub (`owner/name`, or `owner/name/subset`), or a `.jsonl`, `.json`, `.csv` or `.parquet` file next to the code. Each row needs a `prompt` (text or chat messages) and a `verifier`:

| Verifier | Example | A reply passes when |
|---|---|---|
| The right answer | `42`, `\frac{1}{2}`, `Paris` | its final answer means the same |
| Python tests | `assert add(1, 2) == 3` | its last code block passes them |
| Input and output pairs | `[{"input": "1 2", "output": "3"}]` | its program prints every output |
| A `verify` function | see below | it returns `True`, or a score from 0 to 1 |

```python
def verify(reply, target):
    return reply.strip().endswith(str(target))
```

`verify` gets the reply first, then any other columns it names.

Benchmarks such as GSM8K, MATH, MMLU, ARC, HumanEval and MBPP work without changes, because the usual column names (`question`, `problem`, `answer`, `ground_truth`, `reward_model`, `test_list`, `choices` and so on) are recognized. The log shows which columns were used. Datasets without a checkable column, such as IFEval or Countdown, need a `verifier` column added. Training uses the `train` split if there is one, so a separate `test` split stays untouched. At least 48 usable rows are needed.

### Agent tasks

In an agent task the model works in a terminal where bash commands are its only tool, for reading and editing files as well, until it replies without a command. Then the verifier runs where the model left off. Two formats work.

**Packed tasks**, the format of the default dataset and many other terminal datasets on the Hub. Each row has a `task_binary` column holding a compressed [Harbor](https://github.com/laude-institute/harbor) task folder:

| File | Use |
|---|---|
| `instruction.md` | The prompt. |
| `environment/Dockerfile` | The system, the packages and the working folder. Files it copies become the starting files. |
| `tests/test.sh` | The verifier. It passes if it writes `1` to `/logs/verifier/reward.txt`. The model never sees it. |
| `solution/solve.sh` | Optional. Used to check the verifier, and for the warm-up below. |

Steps in the Dockerfile up to the first `COPY` or `ADD` are run once, and the result is shared by every task with the same steps. Later steps run for each task, without network access. Dockerfiles with several stages aren't supported, and neither are tests that download something.

**Plain rows** with an `environment`, which are easier to write yourself:

```json
{
  "prompt": "In notes.txt, replace every \"copper\" with \"silver\".",
  "environment": {
    "os": "ubuntu:24.04",
    "packages": ["git", "jq", "python3"],
    "python_packages": ["pytest"],
    "files": [{"path": "notes.txt", "content": "copper river\n"}],
    "setup": "git init -q"
  },
  "verifier": "#!/bin/bash\n[ \"$(cat notes.txt)\" = 'silver river' ]",
  "solution": ["```bash\nsed -i 's/copper/silver/g' notes.txt\n```", "Done."],
  "category": "editing"
}
```

| Field | Meaning |
|---|---|
| `os` | Any image from a container registry, such as `debian:12` or `ghcr.io/owner/image:tag`. |
| `packages`, `python_packages` | Installed beforehand with apt or apk, and with pip. |
| `files`, `setup` | The starting state: files to write, then a bash script to run. Both are optional. |
| `workdir` | Working folder, `/workspace` by default. If the image has files there, every attempt gets its own copy. |
| `verifier` | A script that starts with `#!` and passes with exit code 0, Python tests, or the right answer for the final reply. |
| `solution` | Optional: a bash script, or the replies that solve the task. |
| `category` | Optional, helps to pick useful tasks (see [Speed](#speed)). |

Every system is built once per run, before training starts. If one can't be built, its tasks are skipped with a warning.

**What the model sees.** The prompt names the system, the installed packages and the number of commands allowed, which differs from task to task. Every result ends with the exit code and the commands left, like `[exit code 0, 4 commands left]`. The working folder and exported variables carry over between commands. Background programs don't.

Use the same format when you deploy the model, and stop each reply as soon as its code block closes. [agent.py](./agent.py) has the exact text.

**Limits.** Commands have no network access. They run as root in their own copy of the system, but system folders such as `/usr` and `/etc` can't be changed. Each one is stopped after 10 seconds, or if it uses over 2 GB of memory or 200 processes. This works in a normal container without extra privileges. Tools that read `/proc`, such as `ps`, and bash's `<(...)` need Linux 6.12 or newer. As with the other verifiers, it stops accidents rather than attacks.

**Warm-up.** Small chat models usually can't solve any of these tasks, and then there is nothing to reinforce. If the starting model solves less than 10% of the held-out tasks, the phase first trains on the example solutions until it solves about 25%. That warmed-up model becomes the starting point, and it is what gets saved if RL doesn't improve on it.

The default dataset has 728 small tasks on Ubuntu 24.04, such as finding files or joining two tables, each with a solution. About 30% are dropped because their own solution fails their test. Those tests expect files in the order of one particular disk, or need files the dataset doesn't include. These are real requests with strict checks: in a short test, a 135M model still solved only about 1% of them after the warm-up. For useful results, start from a larger chat model with `INSTRUCT_REPO`, or use easier tasks.

### Reading answers

A final answer is read from `Answer: ...`, `\boxed{...}`, `#### ...` or `<answer>...</answer>`, and otherwise from the last number or line. Prompts are used as they are, apart from adding missing answer choices or an example test, so ask for step-by-step work or a certain format there.

### What gets trained

Each step samples several replies per prompt and compares them with each other:

| Reply | Outcome |
|---|---|
| Passes | Reward |
| Fails, is cut off, or runs out of commands | Punish |
| Ends with `Answer: stuck` | Discard, or punish half as much as a wrong answer when most other attempts pass |
| None passed, or all did | Skip the prompt |

**Mistakes the model catches are left out.** If it writes "What if x?" and then "No, that wouldn't work because y", the first sentence earns no reward and the second one does. A catch is recognized by how a sentence opens ("no,", "wait", "actually", "that doesn't work" and similar), in English. Edit `TAKES_BACK` in [rlvr.py](./rlvr.py) for other wordings. For agents the same goes for a command that failed before a later one worked.

Everything else is weighted by token entropy, like in RLHF. The `RL_*` variables above apply here too, except that `RL_MAX_NEW_TOKENS` defaults to `512` to leave room for reasoning. Agent tasks add two:

| Variable | Default | Meaning |
|---|---|---|
| `RL_MAX_COMMANDS` | `10` | Most commands per attempt. Every task gets between half of this and all of it. |
| `RL_EPISODE_TOKENS` | `1024`, or half of `MAX_LENGTH` if that is less | Limit for a whole attempt after the prompt, command output included. `RL_MAX_NEW_TOKENS` still limits each reply. |

**Giving up is allowed.** To offer it, mention `Answer: stuck` in your prompts. For a prompt that can't be solved, make `stuck` the right answer.

### Safeguards

- Tests, programs and `verify` functions run in a separate process with a time limit and a memory limit, and without your token in the environment. That stops accidents, not attacks, so only use datasets you trust.
- Hanging, or exiting before the tests finish, counts as failing.
- Rows are dropped when their verifier passes an empty reply or fails the row's own solution.
- The run stops with an explanation if the starting model solves none of the held-out prompts.
- As in RLHF, the best snapshot has to beat the starting model on a second set of unseen prompts before it is saved.

## Speed

Both RL phases generate with [engine.py](./engine.py), which shares the model with the trainer. It uses PyTorch's own attention, so it doesn't need flash attention or a certain GPU.

- Attempts at the same prompt share one pass over it, and a conversation keeps its cache while a command runs.
- Finished attempts free their place right away, and commands and checks run on the CPU while the GPU works on other attempts.
- Attempts of similar length are trained together, in batches of up to `BATCH_SIZE` x `MAX_LENGTH` tokens, so little of a batch is padding.
- Gradient checkpointing is only used if training wouldn't fit in memory without it.
- A prompt that every attempt solves, or none, teaches nothing. RLVR keeps track of pass rates and picks tasks where attempts are likely to differ.

The progress bar shows `rollout seconds`, `update seconds` and `useful groups`. Sandboxes need CPU cores more than anything else.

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
- The Space variables `RESUME` and `INST` are managed automatically once a run pushes a checkpoint: if a run is stopped early by the timeout, `RESUME` is flipped to `true` so the next restart continues the same phase; once a phase (pretraining or instruction fine-tuning) genuinely finishes all its steps, the pipeline advances on its own (pretraining hands off to instruction fine-tuning with `RESUME` reset to `false`; instruction fine-tuning hands off to RLHF when `REWARD_MODEL` is set, then to RLVR unless `RLVR_DS` is `none`; the last phase pauses the Space when done).

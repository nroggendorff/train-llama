import random

from engine import Episode
from sandbox import SandboxError

INSTRUCTIONS = """You control a terminal running {system}. Installed: {packages}.

Run one command at a time by replying with a bash code block, like this:

```bash
ls
```

You see its output before your next reply. Read and edit files with commands too, for example cat, sed or a heredoc. When the task is done, reply without a code block. If it can't be done, reply with "Answer: stuck". You have {budget} commands.

Task: {task}"""
REPLY, OUTPUT, ENDING = "REPLYPLACEHOLDER", "OUTPUTPLACEHOLDER", "ENDINGPLACEHOLDER"
SHELLS = {"", "bash", "sh", "shell", "console", "terminal"}
SHORTEST_REPLY = 8


def find_block(text):
    lines = text.split("\n")
    start = next(
        (index for index, line in enumerate(lines) if line.count("```") == 1), None
    )
    if start is None or start == len(lines) - 1:
        return None
    body = lines[start + 1 :]
    end = next(
        (index for index, line in enumerate(body) if line.strip() == "```"), None
    )
    return (
        lines[start].split("```")[1].strip().lower(),
        "\n".join(body[:end]),
        end is not None,
    )


def choose_budget(task, most_commands):
    return random.Random(task).randint((most_commands + 1) // 2, most_commands)


def write_prompt(task, environment, budget):
    return INSTRUCTIONS.format(
        system=environment["os"].split("/")[-1].replace(":", " "),
        packages=", ".join(
            dict.fromkeys(
                ["bash", *environment["packages"], *environment["python_packages"]]
            )
        ),
        budget=budget,
        task=task,
    )


class Harness:
    def __init__(self, tokenizer, output_tokens):
        self.tokenizer = tokenizer
        self.output_tokens = output_tokens
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": REPLY},
                {"role": "user", "content": OUTPUT},
                {"role": "assistant", "content": ENDING},
            ],
            tokenize=False,
        )
        self.before_output = self.encode(
            rendered.split(REPLY)[1].split(OUTPUT)[0], split_special_tokens=False
        )
        self.after_output = self.encode(
            rendered.split(OUTPUT)[1].split(ENDING)[0], split_special_tokens=False
        )
        self.fence_ids = {
            index for piece, index in tokenizer.get_vocab().items() if "`" in piece
        }

    def encode(self, text, split_special_tokens=True):
        return self.tokenizer.encode(
            text, add_special_tokens=False, split_special_tokens=split_special_tokens
        )

    def describe(self, output, status, left):
        output = output.strip("\n") or "(no output)"
        tokens = self.encode(output)
        if len(tokens) > self.output_tokens:
            half = self.output_tokens // 2
            output = f"{self.tokenizer.decode(tokens[:half])}\n[...]\n{self.tokenizer.decode(tokens[-half:])}"
        remaining = (
            f"{left} command{'s' * (left != 1)} left"
            if left
            else "no commands left, finish now"
        )
        return f"{output}\n[exit code {status}, {remaining}]"

    def record(self, prompt, turns, ending_ids):
        recording = Recording(prompt)
        ending = next(
            (token for token in self.before_output if token in ending_ids),
            min(ending_ids),
        )
        for turn in turns:
            start = len(recording.tokens)
            if turn["role"] == "assistant":
                recording.tokens += self.encode(turn["content"])
                recording.tokens += [ending] * (find_block(turn["content"]) is None)
                recording.replies.append(slice(start, len(recording.tokens)))
            else:
                recording.tokens += [
                    *self.before_output,
                    *self.encode(turn["content"]),
                    *self.after_output,
                ]
        return recording

    def replay(self, sandbox, replies, budget):
        turns = []
        for reply in replies:
            turns.append({"role": "assistant", "content": reply})
            block = find_block(reply)
            if block:
                budget -= 1
                turns.append(
                    {
                        "role": "user",
                        "content": self.describe(
                            *sandbox.run(block[1]).result(), budget
                        ),
                    }
                )
        return turns


class Recording:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.replies = []


class AgentEpisode(Episode):
    def __init__(self, harness, sandbox, budget, inbox, *arguments):
        self.harness = harness
        self.sandbox = sandbox
        self.left = budget
        self.inbox = inbox
        self.failed = []
        super().__init__(*arguments)

    def text(self, reply):
        return self.harness.tokenizer.decode(
            self.tokens[reply], skip_special_tokens=True
        )

    def closes_reply(self, token):
        if token not in self.harness.fence_ids:
            return False
        block = find_block(self.text(slice(self.reply_start, None)))
        return bool(block and block[2])

    def end_reply(self, token):
        block = find_block(self.text(self.replies[-1]))
        if block is None or not self.left or not (block[2] or token in self.ending_ids):
            self.finish(block is None and token in self.ending_ids)
            return
        self.left -= 1
        language, command, _ = block
        if language in SHELLS:
            self.sandbox.run(command).add_done_callback(
                lambda future: self.inbox.put((self, future))
            )
        else:
            self.show("Only bash code blocks are run.", 1)

    def observe(self, future):
        try:
            self.show(*future.result())
        except SandboxError as error:
            print(f"Sandbox error, counted as a failed attempt: {error}")
            self.finish(False)

    def show(self, output, status):
        self.failed.append(status != 0)
        before = self.harness.before_output
        self.tokens += [
            *before[self.tokens[-1] == before[0] :],
            *self.harness.encode(self.harness.describe(output, status, self.left)),
            *self.harness.after_output,
        ]
        if len(self.tokens) + SHORTEST_REPLY > self.limit:
            del self.tokens[self.replies[-1].stop :]
            self.finish(False)
        else:
            self.start_reply()

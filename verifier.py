import ast
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import math_verify

from harbor import read_packed_task
from sandbox import SandboxError

PROMPT_COLUMNS = (
    "prompt",
    "messages",
    "question",
    "problem",
    "problem_statement",
    "instruction",
    "input",
    "query",
    "text",
)
VERIFIER_COLUMNS = (
    "verifier",
    "verification_info",
    "reward_model",
    "tests",
    "test",
    "test_list",
    "test_cases",
    "ground_truth",
    "final_answer",
    "correct_answer",
    "answer",
    "answerkey",
    "target",
    "label",
    "solution",
)
SOLUTION_COLUMNS = (
    "solution",
    "canonical_solution",
    "gold_standard_solution",
    "code",
)
CHOICE_COLUMNS = ("choices", "options")
CATEGORY_COLUMNS = ("category", "level", "difficulty", "type", "subject", "data_source")
LONGEST_CATEGORY = 60
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

GAVE_UP = "stuck"
LONGEST_ANSWER = 200
TIME_LIMIT = 6
MEMORY_LIMIT = 2 << 30

NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:/\d+)?"
ANSWER_MARKERS = (
    r"<answer>(?P<found>.*?)</answer>",
    r"####[ \t]*(?P<found>[^\n]+)",
    r"\banswer\b[ \t*]*(?:is\b[ \t]*:?|[:=])[ \t*]*(?P<found>[^\n]+)",
)

RUNNER = r"""
import json, os, resource, shutil, socket, subprocess, sys, traceback, types


def disable_side_effects():
    for module, names in (
        (os, "system remove unlink rmdir removedirs rename renames replace truncate kill killpg fork forkpty chmod chown putenv setuid"),
        (shutil, "rmtree move chown"),
        (subprocess, "Popen"),
        (socket, "socket"),
    ):
        for name in names.split():
            setattr(module, name, None)


def run(source, scope, stdin="", may_exit=False):
    for descriptor in (0, 1):
        spare = os.open(os.devnull, os.O_RDWR)
        if spare != descriptor:
            os.dup2(spare, descriptor)
            os.close(spare)
    with open("stdin", "w+") as given, open("stdout", "w+") as printed:
        given.write(stdin)
        given.seek(0)
        os.dup2(given.fileno(), 0)
        os.dup2(printed.fileno(), 1)
        sys.stdin, sys.stdout = open(0, closefd=False), open(1, "w", closefd=False)
        try:
            exec(compile(source, "solution.py", "exec"), scope)
        except SystemExit:
            if not may_exit:
                raise
        sys.stdout.flush()
        printed.seek(0)
        return printed.read()


def words(text):
    return [line.split() for line in text.strip().splitlines()]


def grade(job):
    solution = sys.modules["solution"] = types.ModuleType("solution")
    scope = vars(solution)
    if job["kind"] == "function":
        run(job["source"], scope)
        return min(1.0, max(0.0, float(solution.verify(job["reply"], **job["columns"]) or 0)))

    disable_side_effects()
    if job["kind"] == "tests":
        run(job["setup"], scope)
        run(job["code"], scope)
        written = dict(scope)
        run(job["tests"], scope)
        for name, item in list(scope.items()):
            if name.startswith("test_") and item is not written.get(name):
                item()
        return 1.0

    for case in job["cases"]:
        if case["function"]:
            run(job["code"], scope)
            target = scope.get(case["function"]) or getattr(scope["Solution"](), case["function"])
            result = json.loads(json.dumps(target(*case["input"])))
            passed = case["output"] in (result, [result])
        else:
            printed = run(job["code"], {"__name__": "__main__"}, case["input"], may_exit=True)
            passed = words(printed) == words(case["output"])
        if not passed:
            return 0.0
    return 1.0


def main():
    job = json.loads(sys.stdin.read())
    report = os.fdopen(os.dup(1), "w")
    resource.setrlimit(resource.RLIMIT_AS, (job["memory"], job["memory"]))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 24, 1 << 24))
    score, error = 0.0, None
    try:
        score = grade(job)
    except BaseException:
        error = traceback.format_exc(limit=-1)
    report.write(job["token"] + json.dumps([score, error]))
    report.flush()
    os._exit(0)


main()
"""


class UnreadableDataset(ValueError):
    pass


def find_column(row, candidates):
    names = {name.lower().replace(" ", "_"): name for name in row}
    present = [names[candidate] for candidate in candidates if candidate in names]
    filled = [name for name in present if row[name] not in (None, "", [], {})]
    return next(iter(filled + present), None)


def decode_structure(value):
    if not isinstance(value, str) or value.lstrip()[:1] not in ("{", "["):
        return value
    for reader in (json.loads, ast.literal_eval):
        try:
            decoded = reader(value)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(decoded, dict) or (
            isinstance(decoded, list)
            and decoded
            and (isinstance(decoded[0], dict) or "assert" in str(decoded[0]))
        ):
            return decoded
    return value


def boxed_spans(text):
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for position in range(match.end(), len(text)):
            depth += {"{": 1, "}": -1}.get(text[position], 0)
            if depth == 0:
                yield match.start(), text[match.end() : position]
                break


def marked_answer(text):
    found = [
        *boxed_spans(text),
        *(
            (match.start(), match["found"])
            for marker in ANSWER_MARKERS
            for match in re.finditer(marker, text, re.IGNORECASE | re.DOTALL)
        ),
    ]
    return max(found)[1].strip() if found else None


def simplify(text):
    text = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}", r"\1", str(text))
    text = re.sub(r"\\left|\\right|\\[!,;: ]|\\\(|\\\)|\\\[|\\\]|[$*`\"]", "", text)
    text = re.sub(r"\s+", " ", text).strip().strip(".,;:!?'").strip().casefold()
    return re.sub(r"^(?:the|an?) ", "", text)


def to_number(text):
    text = re.sub(r"\\[dt]?frac\s*\{(-?\d+)\}\s*\{(\d+)\}", r"\1/\2", str(text))
    text = re.sub(r"\\[!,;: ]|\\?[$%]|\s", "", text).rstrip(".")
    if not re.fullmatch(NUMBER, text):
        return None
    numerator, _, denominator = text.replace(",", "").partition("/")
    return float(numerator) / float(denominator or 1) if denominator != "0" else None


def first_number(text):
    match = re.search(
        rf"\\[dt]?frac\s*\{{-?\d+\}}\s*\{{\d+\}}|{NUMBER}", text.split("=")[-1]
    )
    return to_number(match[0]) if match else None


def last_line(text):
    return next((line for line in reversed(text.splitlines()) if line.strip()), "")


def chosen_letter(text, choices, marked):
    letters = LETTERS[: len(choices)]
    opening = r"\W*(?i:(?:option|choice) )?\W*"
    match = re.match(rf"{opening}((?i:[{letters}]))(?:\W*$|[).:*\]])", text) or (
        marked and re.match(rf"{opening}([{letters}])\b", text)
    )
    if match:
        return match[1].upper()
    simple = simplify(text)
    return next(
        (
            letter
            for letter, choice in zip(letters, choices)
            if simplify(choice) == simple
        ),
        None,
    )


def parse_math(text):
    return math_verify.parse("$" + re.sub(r"\^(-?\d+)", r"^{\1}", text) + "$")


def answers_match(reply, answer, choices):
    marked = marked_answer(reply)
    if choices:
        return (
            chosen_letter(marked or last_line(reply), choices, bool(marked)) == answer
        )

    number = to_number(answer)
    if number is not None:
        numbers = re.findall(NUMBER, reply)
        given = (
            first_number(marked)
            if marked is not None
            else to_number(numbers[-1]) if numbers else None
        )
        return given is not None and math.isclose(
            given, number, rel_tol=1e-6, abs_tol=1e-9
        )

    given = marked if marked is not None else last_line(reply)
    if simplify(answer) in (simplify(given), simplify(re.split(r"\.\s", given)[0])):
        return True
    if not re.search(r"[\\^=()\[\]\d]", answer):
        return False
    expected, found = parse_math(answer), parse_math(given)
    return bool(expected and found and math_verify.verify(expected, found))


def extract_code(reply):
    blocks = re.findall(r"```[^\n]*\n(.*?)(?:```|\Z)", reply, re.DOTALL)
    return blocks[-1] if blocks else reply


def read_cases(value):
    function = None
    if isinstance(value, dict):
        function = value.get("fn_name")
        value = value.get("test_cases") or [
            {"input": given, "output": wanted}
            for given, wanted in zip(value["inputs"], value["outputs"])
        ]
    cases = []
    for case in value:
        name, given, wanted = (
            case.get("fn_name") or function,
            case["input"],
            case["output"],
        )
        if name:
            given = (
                [json.loads(line) for line in given.splitlines()]
                if isinstance(given, str)
                else given
            )
            wanted = json.loads(wanted) if isinstance(wanted, str) else wanted
        else:
            given, wanted = [
                "\n".join(map(str, part)) if isinstance(part, list) else str(part)
                for part in (given, wanted)
            ]
        cases.append({"function": name, "input": given, "output": wanted})
    return {"kind": "cases", "cases": cases}


def read_tests(tests, row):
    tests = "\n".join(tests) if isinstance(tests, list) else tests
    if "def check(" in tests and row.get("entry_point"):
        tests += f"\ncheck({row['entry_point']})"
    setup = [row.get("test_setup_code") or "", *(row.get("test_imports") or [])]
    prompt = row.get("prompt")
    if isinstance(prompt, str) and row.get("entry_point"):
        try:
            compile(prompt, "prompt", "exec")
            setup.append(prompt)
        except (SyntaxError, ValueError):
            pass
    return {"kind": "tests", "setup": "\n".join(setup), "tests": tests}


def read_function(source, row):
    definition = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "verify"
    )
    names = [argument.arg for argument in definition.args.args[1:]]
    missing = [
        name
        for name in names[: len(names) - len(definition.args.defaults)]
        if name not in row
    ]
    if missing:
        raise ValueError(f"verify() asks for columns that don't exist: {missing}")
    return {
        "kind": "function",
        "source": source,
        "columns": {name: row[name] for name in names if name in row},
    }


def read_verifier(value, row, choices):
    value = decode_structure(value)
    if isinstance(value, dict):
        if value.get("ground_truth") not in (None, ""):
            return read_verifier(value["ground_truth"], row, choices)
        if "test_cases" in value or {"inputs", "outputs"} <= value.keys():
            return read_cases(value)
        raise ValueError(f"unknown verifier fields {sorted(value)}")
    if isinstance(value, list):
        if len(value) == 1 and isinstance(value[0], str):
            return read_verifier(value[0], row, choices)
        if isinstance(value[0], dict):
            return read_cases(value)
        if "assert" in str(value[0]):
            return read_tests(value, row)
        return {"kind": "answer", "answers": [str(item) for item in value]}
    if isinstance(value, str):
        if re.search(r"^def verify\(", value, re.MULTILINE):
            return read_function(value, row)
        if re.search(r"^\s*(?:assert\b|def (?:check|test_\w+)\()", value, re.MULTILINE):
            return read_tests(value, row)

    if choices:
        if isinstance(value, int) or str(value).isdigit():
            value = LETTERS[int(value)]
        value = chosen_letter(str(value), choices, True)
        if value is None:
            raise ValueError("the right answer is not one of the choices")
        return {"kind": "answer", "answers": [value], "choices": choices}

    answer = marked_answer(str(value)) or str(value).strip()
    if len(answer) > LONGEST_ANSWER:
        raise ValueError("the answer is free-form text, which can't be checked")
    return {"kind": "answer", "answers": [answer]}


def read_environment(value):
    value = decode_structure(value)
    files, packed = value.get("files") or [], value.get("packed")
    return {
        "os": value["os"],
        "packages": list(value.get("packages") or []),
        "python_packages": list(value.get("python_packages") or []),
        "build": value.get("build") or "",
        "workdir": value.get("workdir") or ("" if packed else "/workspace"),
        "files": [
            {"path": file["path"], "content": file["content"]}
            for file in (
                [{"path": path, "content": text} for path, text in files.items()]
                if isinstance(files, dict)
                else files
            )
        ],
        "setup": value.get("setup") or "",
        "packed": packed,
    }


def read_replies(solution):
    if isinstance(solution, str) and solution.strip():
        return [f"```bash\n{solution.strip()}\n```", "Done."]
    return list(solution or [])


def read_category(row):
    return "/".join(
        str(row[name])
        for name in CATEGORY_COLUMNS
        if row.get(name) not in (None, "") and len(str(row[name])) <= LONGEST_CATEGORY
    )


def read_choices(row):
    column = find_column(row, CHOICE_COLUMNS)
    choices = decode_structure(row[column]) if column else []
    if isinstance(choices, dict):
        if not {"text", "label"} <= choices.keys():
            return [], None
        return [str(text) for text in choices["text"]], choices["label"]
    return [str(choice) for choice in choices], None


def read_prompt(value):
    if isinstance(value, str):
        return [{"role": "user", "content": value.strip()}]
    turns = [{"role": turn["role"], "content": turn["content"]} for turn in value]
    while turns and turns[-1]["role"] == "assistant":
        turns.pop()
    return turns


def read_solution(row):
    column = find_column(row, SOLUTION_COLUMNS)
    solution = row[column] if column else None
    if not isinstance(solution, str) or "```" in solution:
        return solution or ""
    entry_point = row.get("entry_point")
    header = (
        row["prompt"] if entry_point and f"def {entry_point}(" not in solution else ""
    )
    return f"```python\n{header}{solution}\n```"


def read_task(row):
    is_packed = bool(row.get("task_binary"))
    if is_packed:
        row = read_packed_task(row["task_binary"])
    prompt_column = find_column(row, PROMPT_COLUMNS)
    verifier_column = find_column(row, VERIFIER_COLUMNS)
    if not prompt_column or not verifier_column:
        raise UnreadableDataset(
            f"Can't find {'a verifier' if prompt_column else 'a prompt'} column in {sorted(row)}. Name them 'prompt' and 'verifier'."
        )
    if row[prompt_column] in (None, "", []) or row[verifier_column] in (None, "", []):
        raise ValueError("empty prompt or verifier")

    turns = read_prompt(row[prompt_column])
    choices, labels = read_choices(row)
    value = row[verifier_column]
    if labels and str(value) in labels:
        value = LETTERS[labels.index(str(value))]
    environment = (
        read_environment(row["environment"]) if row.get("environment") else None
    )
    if environment and isinstance(value, str) and value.startswith("#!"):
        verifier = {"kind": "script", "script": value}
    else:
        verifier = read_verifier(value, row, choices)
    if environment and verifier["kind"] == "tests":
        verifier = {
            "kind": "script",
            "script": f"#!/usr/bin/env python3\nimport sys\n\nsys.path.append({environment['workdir']!r})\n{verifier['setup']}\n{verifier['tests']}",
        }

    if verifier.get("choices") and not all(
        choice in turns[-1]["content"] for choice in choices
    ):
        turns[-1]["content"] += "\n\n" + "\n".join(
            f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices)
        )
    if verifier["kind"] == "tests" and not row.get("entry_point"):
        called = re.search(r"assert\s+(?:\w+\()*?([A-Za-z_]\w*)\(", verifier["tests"])
        if called and called[1] not in turns[-1]["content"]:
            example = next(
                line.strip()
                for line in verifier["tests"].splitlines()
                if "assert" in line and called[1] in line
            )
            turns[-1]["content"] += f"\n\nYour code should pass this test:\n{example}"

    return {
        "turns": turns,
        "solution": (
            read_solution(row) if verifier["kind"] in ("tests", "cases") else ""
        ),
        "verifier": verifier,
        "environment": environment,
        "replies": read_replies(row.get("solution")) if environment else [],
        "category": read_category(row),
        "columns": ("task_binary",) if is_packed else (prompt_column, verifier_column),
    }


def run_isolated(job):
    token = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", RUNNER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=folder,
            env={"PATH": os.defpath, "OMP_NUM_THREADS": "1", "HOME": folder},
            start_new_session=True,
        )
        try:
            output = process.communicate(
                json.dumps(
                    {**job, "token": token, "memory": MEMORY_LIMIT}, default=str
                ).encode(),
                timeout=TIME_LIMIT,
            )[0].decode(errors="ignore")
        except subprocess.TimeoutExpired:
            output = ""
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    _, reported, result = output.rpartition(token)
    return json.loads(result) if reported else [0.0, "stopped early or ran too long"]


class Verifier:
    def __init__(self, workers):
        self.pool = ThreadPoolExecutor(max(1, workers))
        self.last_error = None

    def submit(self, reply, verifier, sandbox=None):
        if verifier["kind"] == "script":
            return sandbox.verify(verifier["script"])
        if verifier["kind"] != "answer":
            return self.pool.submit(
                run_isolated,
                {
                    **verifier,
                    "reply": reply,
                    "code": (
                        "" if verifier["kind"] == "function" else extract_code(reply)
                    ),
                },
            )

    def judge(self, reply, verifier, verdict):
        if verifier["kind"] == "answer":
            score = float(
                any(
                    answers_match(reply, answer, verifier.get("choices"))
                    for answer in verifier["answers"]
                )
            )
        elif verifier["kind"] == "script":
            try:
                output, status = verdict.result()
            except SandboxError as error:
                output, status = str(error), 1
            score = float(status == 0)
            self.last_error = output.strip() or self.last_error
        else:
            score, error = verdict.result()
            self.last_error = error or self.last_error
        gave_up = simplify(marked_answer(reply) or "") == GAVE_UP
        return math.nan if gave_up and score == 0 else score

    def score(self, replies, verifiers):
        return [
            self.judge(reply, verifier, verdict)
            for reply, verifier, verdict in zip(
                replies, verifiers, list(map(self.submit, replies, verifiers))
            )
        ]

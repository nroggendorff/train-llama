import base64
import io
import json
import posixpath
import re
import shlex
import tarfile
from fnmatch import fnmatch
from string import Template

FOLDERS = ("/logs/verifier", "/output")
TESTS = """#!/bin/bash
bash /tests/test.sh
status=$?
[ -f /logs/verifier/reward.txt ] || exit $status
grep -qxE '1(\\.0*)?' /logs/verifier/reward.txt
"""
INSTALL_STEP = re.compile(
    r"\b(apt-get|apt|apk|pip3?)(?:\s+-\S+)*\s+(?:install|add)\s([^&|;]*)"
)


def split_instructions(text):
    lines = iter(text.splitlines())
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        while line.rstrip().endswith("\\"):
            following = next(lines, "")
            if not following.lstrip().startswith("#"):
                line = line.rstrip()[:-1] + following
        for ending in re.findall(r"<<-?\s*[\"']?(\w+)", line):
            for following in lines:
                line += f"\n{following}"
                if following.strip() == ending:
                    break
        name, _, rest = line.strip().partition(" ")
        yield name.upper(), rest.strip()


def split_words(text):
    words = json.loads(text) if text.startswith("[") else shlex.split(text)
    return [word for word in words if not word.startswith("--")]


def find_packages(command):
    found = {"system": [], "python": []}
    for tool, names in INSTALL_STEP.findall(command):
        found["python" if tool.startswith("pip") else "system"] += [
            name
            for name in re.findall(r"(?<!\S)[\"']?([A-Za-z0-9][\w.+-]*)", names)
            if not name.endswith(".txt")
        ]
    return found["system"], found["python"]


def read_dockerfile(text, context):
    system, workdir, shell = "", "", ["/bin/sh", "-c"]
    variables, build, setup, files = {}, [], [], []
    packages, python_packages = [], []

    for name, rest in split_instructions(text):
        steps = setup if files else build
        if name == "FROM":
            if system:
                raise ValueError("Dockerfiles with several stages aren't supported")
            system = Template(split_words(rest)[0]).safe_substitute(variables)
        elif name in ("ENV", "ARG"):
            words = shlex.split(rest)
            if name == "ENV" and "=" not in words[0]:
                words = [f"{words[0]}={' '.join(words[1:])}"]
            for key, _, value in (word.partition("=") for word in words if "=" in word):
                value = Template(value).safe_substitute(variables)
                variables[key] = value
                quoted = re.sub(r'(["`\\])', r"\\\1", value)
                steps.append(f'export {key}="{quoted}"')
        elif name == "WORKDIR":
            workdir = posixpath.join(
                workdir or "/", Template(rest.strip("\"'")).safe_substitute(variables)
            )
            steps.append(f"mkdir -p {shlex.quote(workdir)}; cd {shlex.quote(workdir)}")
        elif name == "SHELL":
            shell = json.loads(rest)
        elif name == "RUN":
            command = re.sub(r"^(?:--\S+\s+)+", "", rest)
            steps.append(
                shlex.join(json.loads(command))
                if command.startswith("[")
                else shlex.join([*shell, command])
            )
            for known, found in zip(
                (packages, python_packages), find_packages(command)
            ):
                known += found
        elif name in ("COPY", "ADD"):
            if "--from=" in rest:
                raise ValueError("Dockerfiles with several stages aren't supported")
            *sources, target = [
                Template(word).safe_substitute(variables) for word in split_words(rest)
            ]
            into_folder = target.endswith("/") or len(sources) > 1
            target = posixpath.normpath(posixpath.join(workdir or "/", target))
            files += [
                copied
                for source in sources
                for copied in copy_files(
                    context, posixpath.normpath(source).lstrip("/"), target, into_folder
                )
            ]
    return {
        "os": system,
        "packages": packages,
        "python_packages": python_packages,
        "build": "\n".join(build),
        "workdir": workdir,
        "setup": "\n".join(setup),
    }, files


def copy_files(context, source, target, into_folder):
    for path, member in context.items():
        if source in (".", "") or path.startswith(f"{source}/"):
            yield member, posixpath.join(target, posixpath.relpath(path, source or "."))
        elif fnmatch(path, source):
            yield member, (
                posixpath.join(target, posixpath.basename(path))
                if into_folder or path != source
                else target
            )


def read_packed_task(packed):
    with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
        members = [member.name for member in archive if member.isfile()]
        base = posixpath.dirname(
            min(
                (
                    name
                    for name in members
                    if posixpath.basename(name) == "instruction.md"
                ),
                key=len,
            )
        )
        paths = {posixpath.relpath(name, base or "."): name for name in members}

        def read(path):
            return (
                archive.extractfile(paths[path]).read().decode(errors="replace")
                if path in paths
                else ""
            )

        instruction, dockerfile, solution, details = map(
            read,
            (
                "instruction.md",
                "environment/Dockerfile",
                "solution/solve.sh",
                "task.toml",
            ),
        )
    if not dockerfile or "tests/test.sh" not in paths:
        raise ValueError("the task has no Dockerfile or no tests/test.sh")

    def inside(folder):
        return {
            path.removeprefix(f"{folder}/"): name
            for path, name in paths.items()
            if path.startswith(f"{folder}/")
        }

    environment, files = read_dockerfile(dockerfile, inside("environment"))
    return {
        "prompt": instruction,
        "environment": {
            **environment,
            "setup": f"mkdir -p {' '.join(FOLDERS)}\n{environment['setup']}",
            "packed": {
                "archive": base64.b64encode(packed).decode(),
                "files": files
                + [
                    (name, f"/setup_files/{path}")
                    for path, name in inside("setup_files").items()
                ],
                "tests": [
                    (name, f"/tests/{path}") for path, name in inside("tests").items()
                ],
            },
        },
        "verifier": TESTS,
        "solution": re.sub(r"^#!.*\n", "", solution),
        "category": "/".join(
            re.findall(
                r'^\s*(?:category|difficulty)\s*=\s*"([^"]*)"', details, re.MULTILINE
            )
        ),
    }

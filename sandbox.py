import atexit
import base64
import ctypes
import errno
import hashlib
import io
import itertools
import json
import os
import platform
import re
import secrets
import select
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import lru_cache
from urllib.request import getproxies

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environments")
IMAGES, SANDBOXES = os.path.join(FOLDER, "images"), os.path.join(FOLDER, "sandboxes")
PROOT = shutil.which("proot") or "proot"
WORKERS = 4 * (os.cpu_count() or 1) + 8

COMMAND_SECONDS = 10
MEMORY_BYTES = 2 << 30
FILE_BYTES = 64 << 20
MOST_PROCESSES = 200
MOST_CHARACTERS = 16000
MOST_TEMPLATES = 256
TIMED_OUT = 124

DEVICES = ("null", "zero", "full", "random", "urandom")
SHARED = ("bin", "boot", "etc", "lib", "lib32", "lib64", "libx32", "opt", "sbin")
SHARED += ("usr", "var")
TRANSPORTS = re.compile(
    r"(?:docker://|docker-archive:|docker-daemon:|oci:|oci-archive:|dir:)"
)
SHELL = ["/bin/bash", "--noprofile", "--norc", "-c"]
LIMITS = f"ulimit -c 0 -f {FILE_BYTES // 1024} -t {COMMAND_SECONDS} -d {MEMORY_BYTES // 1024}"
SESSION = f"""{LIMITS}
[ -f /tmp/.session ] && . /tmp/.session
trap '{{ export -p; printf "cd %q\\n" "$PWD"; }} > /tmp/.session' EXIT
eval "$1"
"""
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
VARIABLES = {
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "TERM": "dumb",
    "PAGER": "cat",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OMP_NUM_THREADS": "1",
    "GIT_AUTHOR_NAME": "agent",
    "GIT_AUTHOR_EMAIL": "agent@localhost",
    "GIT_COMMITTER_NAME": "agent",
    "GIT_COMMITTER_EMAIL": "agent@localhost",
}
APT_SETTINGS, APT_AS_ROOT = "etc/apt/apt.conf.d", 'APT::Sandbox::User "root";'
RECORDED, UNRECORDED = "/tmp/.variables", {"PWD", "OLDPWD", "SHLVL", "_"}
INSTALL = """set -e
command -v bash > /dev/null || PACKAGES="bash $PACKAGES"
if command -v apt-get > /dev/null; then pip=python3-pip; else pip=py3-pip; fi
[ -z "$PYTHON_PACKAGES" ] || command -v pip3 > /dev/null || PACKAGES="$pip $PACKAGES"
if [ -n "$PACKAGES" ] && command -v apt-get > /dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends $PACKAGES
    rm -rf /var/lib/apt/lists/* /var/cache/apt/*
elif [ -n "$PACKAGES" ]; then
    apk add --no-cache $PACKAGES
fi
[ -z "$PYTHON_PACKAGES" ] || pip3 install -q --no-cache-dir $PYTHON_PACKAGES
"""
RECORD = f"env -0 > {RECORDED}"

NO_NEW_PRIVILEGES, SET_SECCOMP, SECCOMP_FILTER = 38, 22, 2
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
READ_ACCESS = 0b1101
WRITE_ACCESS_BY_VERSION = {1: 0b1111111110010, 2: 1 << 13, 3: 1 << 14}
SIGNAL_SCOPE_VERSION, SIGNAL_SCOPE = 6, 2

LOAD, JUMP_IF_EQUAL, RETURN = 0x20, 0x15, 0x06
ALLOW, REFUSE = 0x7FFF0000, 0x00050000 | errno.EACCES
CALL_NUMBER, ARCHITECTURE, FIRST_ARGUMENT = 0, 4, 16
ARCHITECTURES = {
    "x86_64": (0xC000003E, {"socket": 41, "kill": 62}),
    "aarch64": (0xC00000B7, {"socket": 198, "kill": 129}),
}
IO_URING_SETUP, EVERY_PROCESS = 425, 0xFFFFFFFF


class SandboxError(Exception):
    pass


def image_folder(environment):
    return os.path.join(
        IMAGES,
        hashlib.sha256(
            json.dumps(
                [
                    environment["os"],
                    sorted(environment["packages"]),
                    sorted(environment["python_packages"]),
                    environment["build"],
                ]
            ).encode()
        ).hexdigest()[:16],
    )


@lru_cache
def image_settings(image):
    return json.load(open(f"{image}.json"))


def find_workdir(environment):
    return (
        environment["workdir"] or image_settings(image_folder(environment))["workdir"]
    )


def top_folder(path):
    return path.strip("/").split("/")[0]


def mounts(environment, folder):
    image, workdir = image_folder(environment), find_workdir(environment)
    return [
        (f"{image}/{name}", f"/{name}") for name in image_settings(image)["shared"]
    ] + [(f"{folder}/work", workdir)] * (top_folder(workdir) in SHARED)


def host_path(environment, folder, path):
    workdir = find_workdir(environment)
    path = os.path.normpath(os.path.join(workdir, path))
    if top_folder(path) not in SHARED:
        return f"{folder}/root{path}"
    if f"{path}/".startswith(f"{workdir}/"):
        return f"{folder}/work{path[len(workdir):]}"
    raise ValueError(f"{path} is in a system folder, which tasks can't change")


def enter(root, workdir, mounted, *options):
    return [
        PROOT,
        "--kill-on-exit",
        "-0",
        "-v",
        "-1",
        *options,
        "-r",
        root,
        *[part for name in DEVICES for part in ("-b", f"/dev/{name}")],
        *[part for source, target in mounted for part in ("-b", f"{source}:{target}")],
        "-w",
        workdir,
    ]


def run_step(command, action, **options):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
        **options,
    )
    if result.returncode:
        raise RuntimeError(f"Could not {action}: {result.stdout.strip()[-800:]}")


def build_image(environment):
    target = image_folder(environment)
    if os.path.isdir(target):
        return target
    for tool in ("skopeo", "umoci", PROOT):
        if not shutil.which(tool):
            raise RuntimeError(
                f"{os.path.basename(tool)} is needed to build sandboxes. Use the Dockerfile, or install skopeo, umoci and proot."
            )

    source = environment["os"]
    os.makedirs(IMAGES, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=IMAGES, ignore_cleanup_errors=True) as folder:
        run_step(
            [
                "skopeo",
                "--insecure-policy",
                "copy",
                source if TRANSPORTS.match(source) else f"docker://{source}",
                f"oci:{folder}/layers:latest",
            ],
            f"download {source}",
        )
        run_step(
            [
                "umoci",
                "unpack",
                "--rootless",
                "--image",
                f"{folder}/layers:latest",
                f"{folder}/bundle",
            ],
            f"unpack {source}",
        )
        root = f"{folder}/bundle/rootfs"
        settings = json.load(open(f"{folder}/bundle/config.json"))["process"]
        for name in ("workspace", "tmp", "root", "proc", "dev"):
            os.makedirs(f"{root}/{name}", exist_ok=True)
        uses_apt = os.path.isdir(f"{root}/{APT_SETTINGS}")
        if uses_apt:
            open(f"{root}/{APT_SETTINGS}/99root", "w").write(APT_AS_ROOT)
        helpers = {
            "HOME": "/root",
            "PROOT_TMP_DIR": folder,
            "PIP_BREAK_SYSTEM_PACKAGES": "1",
            "PIP_ROOT_USER_ACTION": "ignore",
            "PACKAGES": "",
            "PYTHON_PACKAGES": "",
            **{f"{scheme}_proxy": address for scheme, address in getproxies().items()},
        }
        if not environment["build"]:
            helpers["PACKAGES"] = " ".join(environment["packages"])
            helpers["PYTHON_PACKAGES"] = " ".join(environment["python_packages"])
        run_step(
            [
                *enter(
                    root,
                    "/",
                    [
                        (path, path)
                        for path in ("/proc", "/etc/resolv.conf", "/etc/hosts")
                        if os.path.exists(path)
                    ],
                ),
                "/bin/sh",
                "-ec",
                f"{environment['build']}\n{INSTALL}\n{RECORD}",
            ],
            f"install {environment['packages'] + environment['python_packages']} on {source}",
            env={
                "PATH": PATH,
                **dict(line.split("=", 1) for line in settings["env"]),
                **helpers,
            },
        )
        variables = dict(
            line.split("=", 1)
            for line in open(root + RECORDED).read().split("\0")
            if "=" in line
        )
        os.remove(root + RECORDED)
        if uses_apt:
            os.remove(f"{root}/{APT_SETTINGS}/99root")
        for name, number in (
            ("fd", ""),
            ("stdin", "/0"),
            ("stdout", "/1"),
            ("stderr", "/2"),
        ):
            if not os.path.lexists(f"{root}/dev/{name}"):
                os.symlink(f"/proc/self/fd{number}", f"{root}/dev/{name}")
        for parent, _, names in os.walk(root, topdown=False):
            for path in [*(os.path.join(parent, name) for name in names), parent]:
                if not os.path.islink(path):
                    os.chmod(path, os.stat(path).st_mode & ~0o222 | 0o400)
        json.dump(
            {
                "workdir": settings["cwd"],
                "variables": {
                    name: value
                    for name, value in variables.items()
                    if name not in UNRECORDED and name not in helpers
                },
                "shared": [
                    name
                    for name in SHARED
                    if os.path.isdir(f"{root}/{name}")
                    and not os.path.islink(f"{root}/{name}")
                ],
            },
            open(f"{target}.json", "w"),
        )
        os.chmod(root, 0o755)
        os.rename(root, target)
        os.chmod(target, 0o555)
    return target


def landlock_version(library):
    return max(0, library.syscall(CREATE_RULESET, None, 0, 1))


def restrict_files(library, version, readable, writable):
    written = sum(
        access
        for minimum, access in WRITE_ACCESS_BY_VERSION.items()
        if version >= minimum
    )
    attributes = struct.pack("=QQQ", READ_ACCESS | written, 0, SIGNAL_SCOPE)[
        : 24 if version >= SIGNAL_SCOPE_VERSION else 16 if version >= 4 else 8
    ]
    rules = library.syscall(CREATE_RULESET, attributes, len(attributes), 0)
    for paths, access in ((readable, READ_ACCESS), (writable, READ_ACCESS | written)):
        for path in paths:
            if os.path.exists(path):
                folder = os.open(path, os.O_PATH)
                library.syscall(
                    ADD_RULE,
                    rules,
                    1,
                    struct.pack(
                        "=Qi",
                        access if os.path.isdir(path) else access & 0b100000000000111,
                        folder,
                    ),
                    0,
                )
                os.close(folder)
    if library.syscall(RESTRICT_SELF, rules, 0):
        raise OSError(ctypes.get_errno(), "could not restrict file access")
    os.close(rules)


def restrict_calls(library):
    architecture, calls = ARCHITECTURES[platform.machine()]
    program = [
        (LOAD, 0, 0, ARCHITECTURE),
        (JUMP_IF_EQUAL, 0, 9, architecture),
        (LOAD, 0, 0, CALL_NUMBER),
        (JUMP_IF_EQUAL, 7, 0, IO_URING_SETUP),
        (JUMP_IF_EQUAL, 0, 2, calls["socket"]),
        (LOAD, 0, 0, FIRST_ARGUMENT),
        (JUMP_IF_EQUAL, 3, 4, 1),
        (JUMP_IF_EQUAL, 0, 2, calls["kill"]),
        (LOAD, 0, 0, FIRST_ARGUMENT),
        (JUMP_IF_EQUAL, 1, 0, EVERY_PROCESS),
        (RETURN, 0, 0, ALLOW),
        (RETURN, 0, 0, REFUSE),
    ]
    code = ctypes.create_string_buffer(
        b"".join(struct.pack("=HBBI", *line) for line in program)
    )
    if library.prctl(
        SET_SECCOMP,
        SECCOMP_FILTER,
        struct.pack("HxxxxxxP", len(program), ctypes.addressof(code)),
        0,
        0,
    ):
        raise OSError(ctypes.get_errno(), "could not restrict system calls")


def confine(folder):
    library = ctypes.CDLL(None, use_errno=True)
    library.prctl(NO_NEW_PRIVILEGES, 1, 0, 0, 0)
    version = landlock_version(library)
    if version:
        restrict_files(
            library,
            version,
            [IMAGES, PROOT, "/proc", "/usr", "/lib", "/lib64", "/bin", sys.base_prefix],
            [folder, *(f"/dev/{name}" for name in DEVICES)],
        )
    elif os.geteuid() == 0:
        raise RuntimeError(
            "Sandboxes can't be locked down as root on this kernel. Run as a normal user, or use Linux 5.13 or newer."
        )
    restrict_calls(library)
    return version >= SIGNAL_SCOPE_VERSION


def session_usage(session):
    usage = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                fields = open(f"/proc/{name}/stat").read().rpartition(")")[2].split()
            except OSError:
                continue
            if fields[3] == str(session):
                usage.append((int(name), int(fields[21]) * os.sysconf("SC_PAGE_SIZE")))
    return usage


def stop(process):
    process.send_signal(signal.SIGQUIT)
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    for number, _ in session_usage(process.pid):
        try:
            os.kill(number, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()
    return TIMED_OUT


def unpack(packed, part, environment, folder):
    with tarfile.open(
        fileobj=io.BytesIO(base64.b64decode(packed["archive"]))
    ) as archive:
        for name, path in packed[part]:
            member, path = archive.getmember(name), host_path(environment, folder, path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as target:
                shutil.copyfileobj(archive.extractfile(member), target)
            os.chmod(path, member.mode & 0o777 | 0o600)
            os.utime(path, (member.mtime, member.mtime))


def supervise(process):
    deadline = time.monotonic() + COMMAND_SECONDS
    handle = os.pidfd_open(process.pid)
    try:
        while not select.select([handle], [], [], 0.5)[0]:
            usage = session_usage(process.pid)
            if (
                time.monotonic() > deadline
                or len(usage) > MOST_PROCESSES
                or sum(size for _, size in usage) > MEMORY_BYTES
            ):
                return stop(process)
    finally:
        os.close(handle)
    return process.wait()


class Server:
    def __init__(self, folder, shows_processes):
        self.folder = folder
        self.options = ["-b", "/proc"] if shows_processes else []
        self.pool = ThreadPoolExecutor(WORKERS)
        self.sandboxes, self.templates, self.latest = {}, {}, {}
        self.printing = threading.Lock()

    def execute(self, folder, environment, command):
        with tempfile.TemporaryFile(dir=folder) as printed:
            process = subprocess.Popen(
                [
                    *enter(
                        f"{folder}/root",
                        find_workdir(environment),
                        mounts(environment, folder),
                        *self.options,
                    ),
                    *command,
                ],
                stdin=subprocess.DEVNULL,
                stdout=printed,
                stderr=subprocess.STDOUT,
                env={
                    **image_settings(image_folder(environment))["variables"],
                    **VARIABLES,
                    "PROOT_TMP_DIR": folder,
                },
                start_new_session=True,
            )
            status = supervise(process)
            size = printed.seek(0, os.SEEK_END)
            printed.seek(0)
            output = printed.read(MOST_CHARACTERS // 2)
            if size > MOST_CHARACTERS:
                printed.seek(-MOST_CHARACTERS // 2, os.SEEK_END)
                output += b"\n[...]\n"
            output = (output + printed.read()).decode(errors="replace")
            if status == TIMED_OUT:
                output += f"\nstopped after {COMMAND_SECONDS} seconds or too many processes or too much memory"
            return output, status

    def prepare(self, environment):
        folder = tempfile.mkdtemp(dir=self.folder)
        image, workdir = image_folder(environment), find_workdir(environment)
        shared = image_settings(image)["shared"]
        shutil.copytree(
            image,
            f"{folder}/root",
            symlinks=True,
            ignore=lambda parent, _: shared if parent == image else (),
        )
        if top_folder(workdir) in SHARED and os.path.isdir(image + workdir):
            shutil.copytree(image + workdir, f"{folder}/work", symlinks=True)
        for parent, _, names in os.walk(folder):
            for path in [parent, *(os.path.join(parent, name) for name in names)]:
                if not os.path.islink(path):
                    os.chmod(path, os.stat(path).st_mode | 0o200)
        for name in shared:
            os.mkdir(f"{folder}/root/{name}")
        os.makedirs(host_path(environment, folder, workdir), exist_ok=True)
        if environment["packed"]:
            unpack(environment["packed"], "files", environment, folder)
        for file in environment["files"]:
            path = host_path(environment, folder, file["path"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as target:
                target.write(file["content"])
        if environment["setup"]:
            output, status = self.execute(
                folder, environment, [*SHELL, f"{LIMITS}\n{environment['setup']}"]
            )
            if status:
                raise RuntimeError(f"setup ended with exit code {status}: {output}")
        return folder

    def create(self, template):
        folder = tempfile.mkdtemp(dir=self.folder)
        shutil.copytree(template.result(), folder, symlinks=True, dirs_exist_ok=True)
        return folder

    def discard(self, template, *copies):
        wait(copies)
        shutil.rmtree(template.result())

    def run(self, name, command):
        sandbox, environment = self.sandboxes[name]
        return self.execute(
            sandbox.result(),
            environment,
            [*SHELL, SESSION, "bash", command.replace("\0", "")],
        )

    def verify(self, name, script):
        sandbox, environment = self.sandboxes[name]
        token = secrets.token_hex(8)
        is_python = "python" in script.split("\n", 1)[0]
        folder = sandbox.result()
        if environment["packed"]:
            for name in ("tests", "logs/verifier"):
                shutil.rmtree(f"{folder}/root/{name}", ignore_errors=True)
            os.makedirs(f"{folder}/root/logs/verifier")
            unpack(environment["packed"], "tests", environment, folder)
        path = f"{folder}/root/tmp/.verify"
        if os.path.lexists(path):
            os.remove(path)
        with open(path, "w") as file:
            file.write(script + f"\nprint({token!r})\n" * is_python)
        os.chmod(path, 0o700)
        output, status = self.execute(
            folder, environment, [*SHELL, f"{LIMITS}\nexec /tmp/.verify"]
        )
        if is_python and not status and token not in output:
            return f"{output}\nstopped before the end", 1
        return output.replace(token, ""), status

    def close(self, name):
        self.latest.pop(name, self.sandboxes[name][0]).result()
        shutil.rmtree(self.sandboxes.pop(name)[0].result(), ignore_errors=True)
        return "", 0

    def open(self, name, environment):
        key = json.dumps(environment)
        if key not in self.templates:
            self.templates[key] = [self.pool.submit(self.prepare, environment)]
            if len(self.templates) > MOST_TEMPLATES:
                self.pool.submit(
                    self.discard, *self.templates.pop(next(iter(self.templates)))
                )
        sandbox = self.pool.submit(self.create, self.templates[key][0])
        self.templates[key].append(sandbox)
        self.sandboxes[name] = sandbox, environment

    def answer(self, number, action, *arguments):
        try:
            reply = [number, *getattr(self, action)(*arguments)]
        except Exception as error:
            reply = [number, f"{type(error).__name__}: {error}", None]
        with self.printing:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()

    def serve(self):
        for line in sys.stdin:
            number, action, name, *arguments = json.loads(line)
            if action == "open":
                self.open(name, *arguments)
                continue
            future = self.pool.submit(self.answer, number, action, name, *arguments)
            if action != "close":
                self.latest[name] = future


class SandboxPool:
    def __init__(self):
        os.makedirs(SANDBOXES, exist_ok=True)
        self.folder = tempfile.mkdtemp(dir=SANDBOXES)
        self.numbers = itertools.count()
        self.pending = {}
        self.server = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={"PATH": os.defpath},
            cwd=self.folder,
            text=True,
        )
        self.server.stdin.write(json.dumps([self.folder, PROOT]) + "\n")
        self.server.stdin.flush()
        threading.Thread(target=self._read, daemon=True).start()
        atexit.register(self.shut_down)

    def _read(self):
        for line in self.server.stdout:
            number, output, status = json.loads(line)
            future = self.pending.pop(number)
            if status is None:
                future.set_exception(SandboxError(output))
            else:
                future.set_result((output, status))
        for future in list(self.pending.values()):
            future.set_exception(RuntimeError("The sandbox process stopped."))

    def _send(self, action, *arguments):
        number, future = next(self.numbers), Future()
        if action != "open":
            self.pending[number] = future
        self.server.stdin.write(json.dumps([number, action, *arguments]) + "\n")
        self.server.stdin.flush()
        return future

    def open(self, environment):
        name = str(next(self.numbers))
        self._send("open", name, environment)
        return Sandbox(self, name)

    def shut_down(self):
        self.server.stdin.close()
        self.server.wait()
        shutil.rmtree(self.folder, ignore_errors=True)


class Sandbox:
    def __init__(self, pool, name):
        self.pool, self.name = pool, name

    def run(self, command):
        return self.pool._send("run", self.name, command)

    def verify(self, script):
        return self.pool._send("verify", self.name, script)

    def close(self):
        return self.pool._send("close", self.name)


if __name__ == "__main__":
    os.nice(5)
    folder, PROOT = json.loads(sys.stdin.readline())
    Server(folder, confine(folder)).serve()

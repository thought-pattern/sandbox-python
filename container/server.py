"""Authenticated, bounded gRPC tool server for the Python sandbox.

The component owns gRPC tools and a separate observation-only HTTP listener.
Accepted tool functions drain even when their caller disconnects.
"""

from argparse import ArgumentParser as argparse_ArgumentParser
from codecs import getincrementaldecoder as codecs_getincrementaldecoder
from contextvars import ContextVar
from ctypes import CDLL as ctypes_CDLL, get_errno as ctypes_get_errno
from functools import partial as functools_partial
from hashlib import sha256 as hashlib_sha256
from hmac import compare_digest as hmac_compare_digest
from inspect import Parameter as inspect_Parameter, signature as inspect_signature
from logging import (
    CRITICAL as logging_CRITICAL,
    DEBUG as logging_DEBUG,
    ERROR as logging_ERROR,
    INFO as logging_INFO,
    WARNING as logging_WARNING,
    Formatter as logging_Formatter,
    StreamHandler as logging_StreamHandler,
    basicConfig as logging_basicConfig,
    getLogger as logging_getLogger,
)
from math import isfinite as math_isfinite
from os import (
    O_CLOEXEC,
    O_DIRECTORY,
    O_NOFOLLOW,
    O_NONBLOCK,
    O_RDONLY,
    ST_RDONLY,
    chmod as os_chmod,
    close as os_close,
    environ as os_environ,
    fdopen as os_fdopen,
    fsencode as os_fsencode,
    fstat as os_fstat,
    fsync as os_fsync,
    lstat as os_lstat,
    open as os_open,
    scandir as os_scandir,
    stat as os_stat,
    statvfs as os_statvfs,
)
from pathlib import Path
from re import compile as re_compile, fullmatch as re_fullmatch, sub as re_sub
from shutil import (
    copyfileobj as shutil_copyfileobj,
    disk_usage as shutil_disk_usage,
    move as shutil_move,
    rmtree as shutil_rmtree,
    which as shutil_which,
)
from stat import S_IMODE, S_ISLNK, S_ISREG
from subprocess import (
    Popen as subprocess_Popen,
    TimeoutExpired as subprocess_TimeoutExpired,
)
from sys import argv as sys_argv, executable as sys_executable, version as sys_version
from tempfile import (
    NamedTemporaryFile as tempfile_NamedTemporaryFile,
    TemporaryFile as tempfile_TemporaryFile,
    mkstemp as tempfile_mkstemp,
)
from threading import (
    TIMEOUT_MAX as threading_TIMEOUT_MAX,
    RLock as threading_RLock,
    Thread as threading_Thread,
)
from time import monotonic as time_monotonic, time_ns as time_time_ns
from unicodedata import normalize as unicodedata_normalize
from uuid import UUID, uuid4

from call_admission import CallThreads, ToolTurns
from envelope import (
    PAYLOAD_LIMIT_BYTES,
    PROTOBUF_MESSAGE_LIMIT_BYTES,
    READ_PART_LIMIT_BYTES,
    decode_envelope,
    encode_envelope,
)
from first_process import FirstProcess, hold_signals, program_command
from git_tools import compute_sandbox_working_tree_digest, revalidate_git_metadata, uncommitted_and_untracked_diff
from grpc import StatusCode, server as grpc_server
from health import HealthHTTPServer, WorkspaceHealth
from part_write import PART_WRITE_FOLDERS, PartWriteRefusal, remove_unfinished_writes, write_part
from process_output import (
    RUN_OUTPUT_FOLDERS,
    RUN_OUTPUT_STREAMS,
    decode_path_text,
    encode_path_bytes,
    keep_output,
    log_commits,
    nfkc_stream_line,
    output_detail,
    output_lines,
    package_list_entries,
    remove_unowned_run_outputs,
    scoped_ripgrep_matches,
    search_matches,
    text_lines,
)
from tool_process import INVOCATION_MARKER_VARIABLE, STALL_CHECKS, invocation_activity, terminate_process_group
from workspace_pb2 import WorkspaceEnvelope
from workspace_pb2_grpc import WorkspaceServiceServicer, add_WorkspaceServiceServicer_to_server

DEFAULT_ARGUMENT_DICT = {}

PROTOCOL_NAME = "tapestry.workspace.grpc"
DEFAULT_WORKSPACE = Path("/workspace")
DEFAULT_PORT = 8080
DEFAULT_HEALTH_PORT = 8081
DEFAULT_MAX_CONCURRENT_REQUESTS = 4
# The interval at which the watchdog checks a running tool process's CPU time and output size; it ends the process at
# STALL_CHECKS checks in a row in which neither moved.
DEFAULT_PROCESS_WATCHDOG_SECONDS = 120
# How often a running tool process is looked at for its exit between the watchdog's checks.
WATCHDOG_POLL_SECONDS = 1.0
# The interval at which the health listener checks a client's read for bytes; it ends the read at STALL_CHECKS checks in
# a row in which no byte arrived.
DEFAULT_REQUEST_READ_WATCHDOG_SECONDS = 10.0
# The depth a listing has when its caller names none: the whole tree.
WHOLE_TREE_DEPTH = -1
# The bearer key file holds one line of at least this many characters, within this byte bound.
MIN_AUTH_TOKEN_LENGTH = 32
MAX_AUTH_TOKEN_FILE_BYTES = 4096
# The prctl option that sets whether a process is dumpable (linux/prctl.h).
PR_SET_DUMPABLE = 4

WORKSPACE = DEFAULT_WORKSPACE
# Outside a request the context is the shared empty mapping; each request sets its own resolved mapping.
WORKING_CONTEXT = ContextVar("tapestry.workspace.working_context", default=DEFAULT_ARGUMENT_DICT)
EGRESS_POLICY = "direct"
EGRESS_ENFORCEMENT = "container"
# The container image the manager started this server from, shown on the health page; empty when not supplied.
IMAGE = ""
# Routes answered without the Workspace key: the health page, its assets and the health API.
PUBLIC_PATHS = {"/", "/health.js", "/health-common.js", "/health.css", "/api/health", "/metrics", "/health/live", "/health/ready"}
PROCESS_WATCHDOG_SECONDS = DEFAULT_PROCESS_WATCHDOG_SECONDS
# The Workspace's own Git configuration, beside this file and read-only with it: the identity of a commit whose
# repository names none. No system or host configuration reaches a Git tool.
GIT_CONFIG_FILE = Path(__file__).resolve().parent / "gitconfig"
GIT_ENV = {
    **os_environ,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": str(GIT_CONFIG_FILE),
    "GIT_TERMINAL_PROMPT": "0",
    "GCM_INTERACTIVE": "never",
}
TOOLS = {}
FILE_LOCK = threading_RLock()
# What a folder reading took of each file, by root Task and path, so a file that has not changed is not read again: the
# file's identity, links and size, its size, its SHA-256 and when it was read. A reading is reused only when the file's
# last change was at least DIGEST_SETTLE_NS before that read began, so a write inside the clock's granularity is never
# taken for an unchanged file. Roots are kept in the order they were last read, at most DIGEST_ROOTS of them.
FILE_DIGESTS = {}
DIGEST_SETTLE_NS = 2_000_000_000
DIGEST_ROOTS = 8
# The server's signals and orphans as its container's first process, and the tool leaders it holds from the reaper.
FIRST_PROCESS = FirstProcess()
# The container's cgroup v2 memory limit and use, read before a whole-file read.
CGROUP_MEMORY_MAX = "/sys/fs/cgroup/memory.max"
CGROUP_MEMORY_CURRENT = "/sys/fs/cgroup/memory.current"
# The copies of a file a whole read holds at once: its bytes, its decoded text, its MessagePack payload, its protobuf
# message and gRPC's send buffer.
WHOLE_READ_COPIES = 5
# A request's identity: it names the request's reply and, for a run, the run's kept output; 240 bytes accommodates
# both 40-character SHA-1 and 64-character SHA-256 commit IDs while leaving headroom under the 255-byte filename limit.
REQUEST_ID_PATTERN = r"[A-Za-z0-9._:-]{1,240}"
# The folder that holds a folder per root Task, the Task folder its Tasks work in.
TASK_FOLDERS = ".tapestry-work"
# The folder beside the Task folders that holds staged and displaced clone trees on the same mount.
CLONE_STAGE_FOLDERS = ".tapestry-clones"
# The bytes read at a time when a file or a finished output is copied or checked on disk.
COPY_BLOCK_BYTES = 1024 * 1024
LOGGER = logging_getLogger("tapestry.workspace.server")


class ToolError(RuntimeError):
    """An expected tool/API failure with a stable machine-readable code."""

    def __init__(self, message, *, code="tool_error", status=422, details=DEFAULT_ARGUMENT_DICT):
        super().__init__(message)
        self.code = code
        self.status = status
        # Fields the error names beside its code and message, such as the bytes a write in parts holds.
        self.details = dict(details)


def tool(fn):
    """Register a function as a callable tool surfaced in the manifest."""
    TOOLS[fn.__name__] = fn
    return fn


def current_workspace() -> Path:
    """Use this request's directory without changing the process-wide cwd."""
    context = WORKING_CONTEXT.get()
    directory = context.get("directory", WORKSPACE)
    return directory


def request_working_context(root_task_id: str) -> dict:
    """Resolve the folder of the root Task that sent this request inside the writable mount."""
    if not root_task_id:
        raise ToolError(
            "Every tool call names its root Task",
            code="invalid_working_context",
            status=400,
        )
    try:
        identity = UUID(root_task_id)
    except ValueError as err:
        raise ToolError(
            "Working context requires a canonical native root Task",
            code="invalid_working_context",
            status=400,
        ) from err
    if identity.version != 7 or str(identity) != root_task_id:
        raise ToolError(
            "Working context requires a canonical native root Task",
            code="invalid_working_context",
            status=400,
        )
    parent = WORKSPACE / TASK_FOLDERS
    directory = parent / root_task_id
    with FILE_LOCK:
        parent.mkdir(exist_ok=True)
        if parent.resolve() != parent or directory.is_symlink():
            raise ToolError(
                "Working context cannot redirect outside its assigned directory",
                code="path_escape",
                status=400,
            )
        directory.mkdir(exist_ok=True)
        if directory.resolve() != directory:
            raise ToolError(
                "Working context cannot redirect outside its assigned directory",
                code="path_escape",
                status=400,
            )
    return {"root_task_id": root_task_id, "directory": directory}


def wire_working_context(context: dict) -> dict:
    """Return the request's root Task folder as the reply names it, without the host directory."""
    root_task_id = context.get("root_task_id", "")
    wire = {"rootTaskId": root_task_id} if root_task_id else {}
    return wire


def file_change_identity(path: Path, workspace: Path) -> dict:
    """Identify a file and the links resolving its name without treating reads as changes."""
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(workspace):
        raise ToolError("Input metadata cannot leave its Task folder", code="path_escape", status=400)
    metadata = resolved.stat()
    if not S_ISREG(metadata.st_mode):
        raise ToolError("Input metadata requires a regular file", code="not_file", status=400)
    links = []
    cursor = workspace
    for part in path.relative_to(workspace).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            link = cursor.lstat()
            links.append(
                {
                    "path": str(cursor.relative_to(workspace)),
                    "target": str(cursor.readlink()),
                    "device": link.st_dev,
                    "inode": link.st_ino,
                    "mtime_ns": link.st_mtime_ns,
                    "ctime_ns": link.st_ctime_ns,
                }
            )
    return {
        "device": metadata.st_dev,
        "inode": metadata.st_ino,
        "mode": metadata.st_mode,
        "mtime_ns": metadata.st_mtime_ns,
        "ctime_ns": metadata.st_ctime_ns,
        "links": links,
    }


def nearest_existing_directory(candidate: Path, workspace: Path) -> Path:
    """Return the deepest existing directory along `candidate`'s parents within `workspace`."""
    current = candidate.parent
    while current != workspace and not current.exists():
        current = current.parent
    return current


def link_outside_catalog(candidate: Path, workspace: Path, ancestors: tuple) -> bool:
    """Whether a symbolic link names nothing the folder's catalogue can hold.

    A link that does not resolve, resolves outside the Task folder, or resolves to a directory the walk is already inside
    is not a file of the folder: its target is read, if at all, where it lives. A walk passes over it, since refusing it
    would refuse every reading of the folder for as long as the link stays (an installed environment's interpreter link
    does this), while a path a caller names that leaves the folder is still refused."""
    try:
        target = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        return True
    return not target.is_relative_to(workspace) or target in ancestors


def identity_stamp(identity: dict, size: int) -> tuple:
    """One state of a file as a small comparable value: its identity, the links that resolve its name, and its size."""
    links = tuple(tuple(sorted(link.items())) for link in identity.get("links", []))
    stamp = (
        identity.get("device"),
        identity.get("inode"),
        identity.get("mode"),
        identity.get("mtime_ns"),
        identity.get("ctime_ns"),
        size,
        links,
    )
    return stamp


def catalog_digest(candidate: Path, identity: dict, held: tuple) -> tuple:
    """A file's (stamp, size, SHA-256, read time): the reading `held` when the file is in the state it was read in and had
    last changed DIGEST_SETTLE_NS before that read began, else a read of the file now."""
    stamp = identity_stamp(identity, candidate.stat().st_size)
    settled = max(identity.get("mtime_ns", 0), identity.get("ctime_ns", 0)) + DIGEST_SETTLE_NS
    if held and held[0] == stamp and held[3] >= settled:
        return held
    read_at = time_time_ns()
    digest = hashlib_sha256()
    size = 0
    with candidate.open("rb") as stream:
        opened = os_fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != (identity.get("device"), identity.get("inode")):
            raise ToolError("Input file changed while opening", code="input_catalog_changed", status=409)
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return (stamp, size, digest.digest(), read_at)


def remember_digests(root_task_id: str, seen: dict, whole: bool) -> None:
    """Keep what a finished folder reading took: all of the root's files for a whole-folder reading, which replaces the
    root's memory, or the named files added to it."""
    remembered = FILE_DIGESTS.pop(root_task_id, {}) if not whole else {}
    remembered.update(seen)
    FILE_DIGESTS[root_task_id] = remembered
    while len(FILE_DIGESTS) > DIGEST_ROOTS:
        FILE_DIGESTS.pop(next(iter(FILE_DIGESTS)))


def root_file_catalog(root_task_id: str, paths: list) -> dict:
    """Observe complete original-input metadata, or selected current files, without retaining content.

    The caller holds FILE_LOCK. A file already read in the state it is in now is not read again (`catalog_digest`)."""
    workspace = request_working_context(root_task_id).get("directory")
    if not isinstance(workspace, Path):
        raise ValueError("Root catalogue has no Task directory")
    files, missing, directories = [], [], {}
    candidates = []
    if paths:
        for relative in paths:
            candidate = workspace / relative
            if not candidate.resolve().is_relative_to(workspace):
                raise ToolError("Input metadata cannot leave its Task folder", code="path_escape", status=400)
            ancestor = nearest_existing_directory(candidate, workspace).resolve(strict=True)
            if not ancestor.is_relative_to(workspace):
                raise ToolError("Input metadata cannot leave its Task folder", code="path_escape", status=400)
            if ancestor not in directories:
                metadata = ancestor.stat()
                directories[ancestor] = (metadata.st_dev, metadata.st_ino, metadata.st_mtime_ns, metadata.st_ctime_ns)
            if not candidate.exists():
                missing.append(relative)
            else:
                candidates.append(candidate)
    else:
        pending: list = [(workspace, ())]
        while pending:
            directory, ancestors = pending.pop()
            resolved = directory.resolve(strict=True)
            if not resolved.is_relative_to(workspace) or resolved in ancestors:
                raise ToolError("Input catalogue has an escaping or cyclic directory", code="input_catalog_invalid", status=422)
            metadata = directory.stat()
            directories[directory] = (metadata.st_dev, metadata.st_ino, metadata.st_mtime_ns, metadata.st_ctime_ns)
            with os_scandir(directory) as entries:
                children = sorted((Path(entry.path) for entry in entries), key=lambda entry: entry.name)
            for candidate in children:
                if candidate.is_symlink() and link_outside_catalog(candidate, workspace, ancestors + (resolved,)):
                    continue
                if candidate.is_dir():
                    pending.append((candidate, ancestors + (resolved,)))
                elif candidate.is_file():
                    candidates.append(candidate)
                else:
                    raise ToolError(
                        "Input catalogue contains an unreadable file or special entry", code="input_catalog_invalid", status=422
                    )
    held, seen = FILE_DIGESTS.get(root_task_id, {}), {}
    for candidate in sorted(candidates, key=lambda item: str(item.relative_to(workspace))):
        identity = file_change_identity(candidate, workspace)
        relative = str(candidate.relative_to(workspace))
        remembered = held.get(relative, ())
        reading = catalog_digest(candidate, identity, remembered)
        size = reading[1]
        # A file read now is rechecked at once; one taken from memory was not read, and the recheck after the last read covers it.
        if reading is not remembered and (
            identity != file_change_identity(candidate, workspace) or candidate.stat().st_size != size
        ):
            raise ToolError("Input file changed during its metadata read", code="input_catalog_changed", status=409)
        seen[relative] = reading
        files.append({"path": relative, "bytes": size, "sha256": reading[2].hex(), "identity": identity})
    # Recheck every observed identity and missing path after the last hash, so a changing tree never establishes authority.
    for entry in files:
        if entry.get("identity") != file_change_identity(workspace / entry.get("path", ""), workspace):
            raise ToolError("Input file changed during catalogue capture", code="input_catalog_changed", status=409)
    for relative in missing:
        missing_candidate = workspace / relative
        if missing_candidate.exists():
            raise ToolError("Input file changed during catalogue capture", code="input_catalog_changed", status=409)
    for directory, identity in directories.items():
        metadata = directory.stat()
        if identity != (metadata.st_dev, metadata.st_ino, metadata.st_mtime_ns, metadata.st_ctime_ns):
            raise ToolError("Input directory changed during catalogue capture", code="input_catalog_changed", status=409)
    remember_digests(root_task_id, seen, not paths)
    return {"root_task_id": root_task_id, "files": files, "missing": sorted(missing)}


def resolve_path(path):
    """Resolve a path within the workspace, rejecting anything outside it."""
    workspace = current_workspace()
    decoded = decode_path_text(str(path))
    target = (workspace / decoded).resolve()
    if not target.is_relative_to(workspace):
        raise ToolError("Path must be within workspace", code="path_escape", status=400)
    return target


def resolve_entry_path(path):
    """Resolve a workspace entry's parent without following a symbolic link at the final component."""
    workspace = current_workspace()
    raw_text = decode_path_text(str(path))
    if raw_text.endswith("/"):
        raise IsADirectoryError("Directory cannot be deleted as a file")
    raw_path = Path(raw_text)
    if raw_path.is_absolute():
        raise ToolError("Path must be within workspace", code="path_escape", status=400)
    parts = raw_path.parts
    if not parts or parts[-1] in (".", ".."):
        resolved = (workspace / raw_path).resolve()
        if not resolved.is_relative_to(workspace):
            raise ToolError("Path must be within workspace", code="path_escape", status=400)
        raise IsADirectoryError("Directory cannot be deleted as a file")
    parent = (workspace / Path(*parts[:-1])).resolve()
    if not parent.is_relative_to(workspace):
        raise ToolError("Path must be within workspace", code="path_escape", status=400)
    target = parent / parts[-1]
    return target


def atomic_write(target, write) -> None:
    """Replace a file atomically once `write(handle)` has written all its new bytes to a temporary file beside it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile_mkstemp(prefix=".tapestry-write-", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os_fdopen(descriptor, "wb") as handle:
            write(handle)
            handle.flush()
            os_fsync(handle.fileno())
        try:
            existing = os_lstat(target)
        except FileNotFoundError:
            existing = False
        if existing is not False and S_ISREG(existing.st_mode):
            os_chmod(temporary, S_IMODE(existing.st_mode))
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def cleanup_process(process, marker: str, terminated: bool, reaped: bool) -> None:
    """Terminate and reap a tool invocation on unexpected supervision failure before releasing its leader."""
    if not terminated:
        try:
            terminate_process_group(process, marker)
        except Exception:
            LOGGER.exception("failed to terminate tool invocation %s during supervision cleanup", process.pid)
            try:
                process.kill()
            except OSError:
                LOGGER.exception("failed to kill tool invocation leader %s during supervision cleanup", process.pid)
    if not reaped:
        try:
            process.wait()
        except OSError:
            LOGGER.exception("failed to reap tool invocation %s during supervision cleanup", process.pid)


def internal_run_process(
    command,
    *,
    shell=False,
    cwd="",
    environment=DEFAULT_ARGUMENT_DICT,
    inherited_descriptors: tuple = (),
    stdout_parser=None,
    stdout_stream_parser=None,
    parsed_exit_codes: tuple = (0,),
    capture_output: bool = True,
):
    """Run one process until it ends or stalls and return a structured camelCase result with its output.

    The output goes to anonymous files on disk while the process runs, so a large output costs disk space, not memory.
    Each output in the result is its text when one of the caller's read parts holds it, else the reference of the
    output kept for the caller (`run_output`), so no output is held whole. With `stdout_parser`, a run that ended with
    one of `parsed_exit_codes` has its stdout read from disk a line at a time by the parser (`output_lines`), and the
    parser's value is the result's stdout; with `stdout_stream_parser`, the parser receives the binary output stream
    directly for bounded chunked decoding; any other run's stdout is answered as an output is.
    A watchdog ends a process that has stopped making progress: every PROCESS_WATCHDOG_SECONDS it reads the invocation's
    CPU time and output sizes, a check that sees either move resets the count, and at STALL_CHECKS checks in a row in
    which neither moved the invocation is ended and the result is `stalled`. A process that keeps working runs
    to its end. When the direct child exits, its process group is ended: a background descendant still
    holding the output open cannot keep a finished tool running.
    The program starts with the signals the server holds unblocked (`program_command`), and its leader is held from the
    server's orphan reaper until this wait has its exit status (`FIRST_PROCESS`).
    """
    if environment is DEFAULT_ARGUMENT_DICT:
        environment = DEFAULT_ARGUMENT_DICT.copy()
    started = time_monotonic()
    marker = uuid4().hex
    working_directory = cwd or current_workspace()
    process_environment = {
        # An import writes no bytecode file, so reading a module never changes the folder it was read from.
        "PYTHONDONTWRITEBYTECODE": "1",
        **(environment or os_environ),
        INVOCATION_MARKER_VARIABLE: marker,
    }
    with tempfile_TemporaryFile() as stdout_file, tempfile_TemporaryFile() as stderr_file:
        process = FIRST_PROCESS.start(
            functools_partial(
                subprocess_Popen,
                # The run-command tool executes the caller's shell command line inside the sandbox by design.
                program_command(command, shell, process_environment, working_directory),
                cwd=working_directory,
                env=process_environment,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
                pass_fds=inherited_descriptors,
            )
        )
        outputs = (stdout_file, stderr_file)
        terminated = False
        reaped = False
        try:
            activity = invocation_activity(process, marker, outputs)
            next_check = time_monotonic() + PROCESS_WATCHDOG_SECONDS
            without_progress = 0
            while without_progress < STALL_CHECKS and process.poll() is None:
                try:
                    process.wait(timeout=min(WATCHDOG_POLL_SECONDS, PROCESS_WATCHDOG_SECONDS))
                except subprocess_TimeoutExpired:
                    if time_monotonic() < next_check:
                        continue
                    next_check = time_monotonic() + PROCESS_WATCHDOG_SECONDS
                    observed = invocation_activity(process, marker, outputs)
                    without_progress = 0 if observed != activity else without_progress + 1
                    activity = observed
            stalled = without_progress >= STALL_CHECKS
            if stalled:
                LOGGER.warning(
                    "tool invocation %s ended by the watchdog: no CPU time or output at %d checks in a row, %s s apart",
                    process.pid,
                    STALL_CHECKS,
                    PROCESS_WATCHDOG_SECONDS,
                )
            terminate_process_group(process, marker)
            terminated = True
            return_code = process.wait()
            reaped = True
        finally:
            try:
                cleanup_process(process, marker, terminated, reaped)
            finally:
                FIRST_PROCESS.release(process)
        if stalled:
            return_code = -1
        texts = {}
        for stream, output in zip(RUN_OUTPUT_STREAMS, outputs):
            output.seek(0)
            if not capture_output:
                texts[stream] = output.read(PAYLOAD_LIMIT_BYTES).decode("utf-8", errors="replace")
            elif stream == "stdout" and not stalled and return_code in parsed_exit_codes:
                if stdout_stream_parser is not None:
                    texts[stream] = stdout_stream_parser(output)
                elif stdout_parser is not None:
                    texts[stream] = stdout_parser(output_lines(output))
                else:
                    texts[stream] = run_output(output, stream, return_code)
            else:
                texts[stream] = run_output(output, stream, return_code)
        computed_return_value = {
            "ok": return_code == 0,
            "stdout": texts.get("stdout", ""),
            "stderr": texts.get("stderr", ""),
            "exitCode": return_code,
            "stalled": stalled,
            "durationMs": round((time_monotonic() - started) * 1000, 3),
        }
    return computed_return_value


def run_output_folder(root_task_id: str) -> Path:
    """The folder that keeps the large run outputs of one root Task, beside the Task folders; the root Task is the
    request's own, already held to a canonical UUIDv7 (`request_working_context`)."""
    folder = WORKSPACE / RUN_OUTPUT_FOLDERS / root_task_id
    return folder


def run_output(output, stream: str, exit_code: int):
    """One finished output of a run as its reply carries it: its text when one of the caller's read parts holds it,
    else its reference, `{"text_by_reference": {"sha256", "utf8_bytes"}}`, the shape a stage result names a large text
    by (tapestry/evidence/result_text.py).

    A larger output is kept as UTF-8, invalid bytes replaced as a carried text replaces them, under the run's request
    and stream in its root Task's output folder, for the caller to read a part at a time (`run_output_read`) and hold to
    the reference. It is copied and measured a block at a time, so the Workspace never holds it whole, and replaces a
    kept output of the same request only once it is whole. A tool that runs several processes names at most one run's
    output of each stream in its reply, the one whose kept output is current.

    An output is answered only within a tool request; outside one nobody reads it. Naming a read part is how a caller
    says it reads by reference; a caller that named none reads text only, so an output larger than the shared part is
    refused it as 413/`response_too_large`, which says the process ran and how it ended, since its effects stand.
    """
    context = WORKING_CONTEXT.get()
    part = context.get("read_part_bytes", 0)
    if type(part) is not int or part < 1:
        raise RuntimeError("A process output is answered only within a tool request, which names its read part")
    size = os_fstat(output.fileno()).st_size
    if size <= part:
        text = output.read().decode("utf-8", errors="replace")
        # A replaced byte takes three bytes in UTF-8, so a text decoded from a part can still be larger than one.
        if len(text) * 4 <= part or len(text.encode("utf-8")) <= part:
            return text
        output.seek(0)
    if not context.get("reads_references", False):
        raise ToolError(
            f"The process ran and ended with exit code {exit_code}, and its {stream} of {size} bytes is larger than one "
            "read part; this call names no read part to read it in",
            code="response_too_large",
            status=413,
        )
    folder = run_output_folder(context.get("root_task_id", ""))
    with FILE_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        if folder.resolve() != folder:
            raise ToolError("A run's kept output cannot leave its folder", code="path_escape", status=400)
    reference = keep_output(output, folder / f"{context.get('request_id', '')}.{stream}", COPY_BLOCK_BYTES)
    return reference


def run_git(arguments, stdout_parser=None):
    """Run Git without allowing an interactive credential prompt."""
    command = ["git", *arguments]
    result = internal_run_process(command, environment=GIT_ENV, stdout_parser=stdout_parser)
    return result


def require_process_success(result, operation):
    if result.get("ok", False):
        return result
    code = "stalled" if result.get("stalled", False) else "process_failed"
    detail = output_detail(result.get("stderr", "")) or output_detail(result.get("stdout", ""))
    raise ToolError(
        f"{operation} failed with exit code {result.get('exitCode', -1)}" + (f": {detail}" if detail else ""),
        code=code,
    )


def require_network(operation):
    if EGRESS_POLICY == "deny":
        raise ToolError(
            f"{operation} requires networking, but this sandbox explicitly denies egress",
            code="egress_denied",
            status=403,
        )
    return False


@tool
def file_read(path: str, offset: int = -1, length: int = 0):
    """Read the whole UTF-8 contents of a file."""
    target = resolve_path(path)
    if offset == -1 and length == 0:
        with FILE_LOCK:
            content = workspace_file_text(target)
        return content
    require_part_bounds(offset, length)
    with FILE_LOCK:
        part = workspace_file_part(target, offset, length, current_workspace())
    return part


@tool
def run_output_read(run_request_id: str, stream: str, offset: int, length: int):
    """Read one part of a process's stdout or stderr that a tool's reply, or its error, named as kept under the request
    `run_request_id`: up to `length` UTF-8 bytes from `offset`, with the kept output's size and identity, as a part read
    of a file answers."""
    if type(run_request_id) is not str or not re_fullmatch(REQUEST_ID_PATTERN, run_request_id) or stream not in RUN_OUTPUT_STREAMS:
        raise ToolError("A run output read names a run's request and its stdout or stderr", code="bad_arguments", status=400)
    require_part_bounds(offset, length)
    folder = run_output_folder(WORKING_CONTEXT.get().get("root_task_id", ""))
    part = workspace_file_part(folder / f"{run_request_id}.{stream}", offset, length, WORKSPACE)
    return part


def require_part_bounds(offset: object, length: object) -> None:
    """Refuse a part read whose offset or length is not one answer's."""
    if type(offset) is not int or type(length) is not int or offset < 0 or not 0 < length <= PAYLOAD_LIMIT_BYTES:
        raise ToolError("A part read needs an offset of 0 or more and a length within one answer", code="bad_arguments", status=400)


def workspace_regular_file(root: Path, target: Path) -> tuple:
    """The regular file `target` beneath `root`, opened by descriptor, and its state; anything else is `not_file`."""
    try:
        opened_file = scoped_repository_file(root, target)
    except ToolError as err:
        if err.code == "bad_arguments":
            raise ToolError("Expected a regular file", code="not_file", status=400) from err
        raise
    return opened_file


def workspace_file_part(target, offset: int, length: int, root: Path) -> dict:
    """Read up to `length` raw bytes of a regular file beneath `root` from `offset`, with the file's size and identity as
    opened, so a reader assembles a file of any size in parts and knows when the file changed between them."""
    opened, state = workspace_regular_file(root, target)
    with opened:
        actual_bytes = min(length, max(0, state.st_size - offset))
        if not whole_read_fits(actual_bytes):
            raise ToolError("A part this long is larger than the Workspace's memory can answer", code="file_too_large", status=413)
        opened.seek(offset)
        data = opened.read(min(length, actual_bytes + 1))
        after = os_fstat(opened.fileno())
    if len(data) > actual_bytes or (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ) != (
        state.st_dev,
        state.st_ino,
        state.st_size,
        state.st_mtime_ns,
        state.st_ctime_ns,
    ):
        raise ToolError("File changed while it was read", code="file_changed", status=409)
    part = {
        "data": data,
        "offset": offset,
        "size": after.st_size,
        "identity": {
            "device": after.st_dev,
            "inode": after.st_ino,
            "modified_ns": after.st_mtime_ns,
            "changed_ns": after.st_ctime_ns,
        },
    }
    return part


def whole_read_fits(size: int) -> bool:
    """Whether a whole read of `size` bytes fits the memory this container has left: the read holds the file's bytes, its
    decoded text, its MessagePack payload, its protobuf message and gRPC's send buffer at once. Without a cgroup memory
    limit to read, the read is attempted."""
    try:
        limit = Path(CGROUP_MEMORY_MAX).read_text(encoding="ascii").strip()
        used = int(Path(CGROUP_MEMORY_CURRENT).read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return True
    if not limit.isdigit():
        return True
    fits = size * WHOLE_READ_COPIES <= int(limit) - used
    return fits


def workspace_file_text(target) -> str:
    """Read whole regular-file bytes through the canonical descriptor owner."""
    opened, state = workspace_regular_file(current_workspace(), target)
    with opened:
        if not whole_read_fits(state.st_size):
            raise ToolError(
                "File is larger than the Workspace's memory can answer whole; read it in parts",
                code="file_too_large",
                status=413,
            )
        source = whole_file_bytes(opened, state)
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ToolError("File is not UTF-8", code="invalid_source_encoding", status=422) from err
    return text


@tool
def file_read_scoped(repository_root: str, path: str, offset: int = -1, length: int = 0):
    """Read exact UTF-8 bytes beneath one resolved repository root with provenance; with `offset` and `length`, one part
    of the file's raw bytes, as `file_read` answers a part, with the same provenance."""
    if type(repository_root) is not str or not repository_root or type(path) is not str or not path:
        raise ToolError(
            "Scoped read requires repository root and relative path",
            code="bad_arguments",
            status=400,
        )
    parts = path.split("/")
    if Path(path).is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise ToolError(
            "Scoped read path must be canonical and relative",
            code="bad_arguments",
            status=400,
        )
    root = resolve_path(repository_root)
    decoded_relative = decode_path_text(path)
    target = (root / decoded_relative).resolve()
    if not root.is_dir() or not target.is_relative_to(root):
        raise ToolError("Scoped read escaped its repository root", code="path_escape", status=400)
    relative_wire = encode_path_bytes(os_fsencode(target.relative_to(root)))
    resolved_wire = encode_path_bytes(os_fsencode(target))
    provenance = {"repository_root": str(root), "resolved_path": resolved_wire, "relative_path": relative_wire}
    if offset != -1 or length != 0:
        require_part_bounds(offset, length)
        with FILE_LOCK:
            part = workspace_file_part(target, offset, length, root)
        return {**provenance, **part}
    with FILE_LOCK:
        source = scoped_repository_bytes(root, target)
    try:
        content = source.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ToolError("Scoped source is not UTF-8", code="invalid_source_encoding", status=422) from err
    scoped_read = {
        **provenance,
        "content": content,
        "content_sha256": hashlib_sha256(source).hexdigest(),
        "byte_count": len(source),
    }
    return scoped_read


def whole_file_bytes(opened, state) -> bytes:
    """The whole of an opened regular file; the one refusal for size is a file that cannot be one Workspace answer,
    protobuf's largest message."""
    if state.st_size > PAYLOAD_LIMIT_BYTES:
        raise ToolError("File cannot be one Workspace answer", code="file_too_large", status=413)
    source = opened.read(PAYLOAD_LIMIT_BYTES + 1)
    if len(source) > PAYLOAD_LIMIT_BYTES:
        raise ToolError("File grew beyond one Workspace answer while it was read", code="file_too_large", status=413)
    after = os_fstat(opened.fileno())
    if len(source) != state.st_size or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
        state.st_dev,
        state.st_ino,
        state.st_size,
        state.st_mtime_ns,
        state.st_ctime_ns,
    ):
        raise ToolError("File changed while it was read", code="file_changed", status=409)
    return source


def scoped_repository_bytes(root: Path, target: Path) -> bytes:
    """The whole of a file beneath `root`, opened by descriptor (`scoped_repository_file`); a file larger than the
    Workspace's memory can answer whole is refused, naming the part form that reads it."""
    opened, state = scoped_repository_file(root, target)
    with opened:
        if not whole_read_fits(state.st_size):
            raise ToolError(
                "File is larger than the Workspace's memory can answer whole; read it in parts with offset and length",
                code="file_too_large",
                status=413,
            )
        source = whole_file_bytes(opened, state)
    return source


def scoped_repository_file(root: Path, target: Path) -> tuple:
    """Open canonical path components by descriptor so later symlink swaps cannot escape; return the opened regular file
    and its state, for the caller to read and close."""
    directory = os_open("/", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
    try:
        relative = target.relative_to(root)
        if not relative.name:
            raise ToolError("Scoped source is not a regular file", code="bad_arguments", status=400)
        for component in (*root.parts[1:], *relative.parts[:-1]):
            try:
                child = os_open(
                    component,
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                    dir_fd=directory,
                )
            # A missing folder is not_found and a file where a folder belongs is not_directory, as for any path; only a
            # component that became a symlink, an escape, is path_escape.
            except (FileNotFoundError, PermissionError):
                raise
            except NotADirectoryError as err:
                # O_NOFOLLOW with O_DIRECTORY reports a symlink as not a directory too, so its own type decides.
                if not S_ISLNK(os_stat(component, dir_fd=directory, follow_symlinks=False).st_mode):
                    raise
                raise ToolError(
                    "Scoped repository directory changed or is unavailable",
                    code="path_escape",
                    status=400,
                ) from err
            except OSError as err:
                raise ToolError(
                    "Scoped repository directory changed or is unavailable",
                    code="path_escape",
                    status=400,
                ) from err
            os_close(directory)
            directory = child
        try:
            descriptor = os_open(
                relative.name,
                O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC,
                dir_fd=directory,
            )
        except (FileNotFoundError, PermissionError):
            raise
        except OSError as err:
            raise ToolError(
                "Scoped repository file changed or is unavailable",
                code="path_escape",
                status=400,
            ) from err
        opened = os_fdopen(descriptor, "rb")
        state = os_fstat(opened.fileno())
        if not S_ISREG(state.st_mode):
            opened.close()
            raise ToolError(
                "Scoped source is not a regular file",
                code="bad_arguments",
                status=400,
            )
        return opened, state
    finally:
        os_close(directory)


@tool
def file_write(path: str, content: str):
    """Atomically write UTF-8 content to a file."""
    if not isinstance(content, str):
        raise ToolError("content must be a string", code="bad_arguments", status=400)
    target = resolve_path(path)
    encoded = content.encode("utf-8")
    with FILE_LOCK:
        atomic_write(target, functools_partial(write_bytes, encoded))
    computed_return_value = {
        "path": str(target.relative_to(current_workspace())),
        "bytesWritten": len(encoded),
    }
    return computed_return_value


@tool
def file_patch(path: str, patches: list):
    """Atomically apply ordered find/replace patches to a UTF-8 file: each replaces the first occurrence of its `old`
    text in the file as the patches before it left it. The file is checked and patched a block at a time on disk, one
    pass per patch, so a file of any size is patched without the Workspace holding it whole."""
    target = resolve_path(path)
    if not isinstance(patches, list):
        raise ToolError("patches must be a list", code="bad_arguments", status=400)
    replacements = [patch_replacement(patch) for patch in patches]
    with FILE_LOCK:
        current = workspace_regular_file(current_workspace(), target)[0]
        try:
            require_utf8(current)
            for number, (old, new) in enumerate(replacements, start=1):
                patched = tempfile_TemporaryFile(dir=target.parent)
                found = replace_first(current, patched, old, new)
                current.close()
                current = patched
                if not found:
                    raise ToolError(
                        f"Not found: the old text of patch {number} of {len(replacements)}, {len(old)} bytes, is not in "
                        "the file as the patches before it left it",
                        code="patch_target_missing",
                    )
                current.seek(0)
            atomic_write(target, functools_partial(shutil_copyfileobj, current, length=COPY_BLOCK_BYTES))
        finally:
            current.close()
    computed_return_value = {
        "path": str(target.relative_to(current_workspace())),
        "patchesApplied": len(patches),
    }
    return computed_return_value


@tool
def file_write_part(path: str, offset: int, data: bytes, size: int, sha256: str):
    """Write one part of a file of any content and size: `data`, raw bytes as a part read's `data` carries them, at
    `offset` of the file of `size` bytes whose SHA-256 is `sha256`. A part at offset 0 begins the write, and each later
    part starts where the bytes received end. The file appears whole under `path`, replacing any file there, when its
    last part is in and its bytes have that size and SHA-256; until then nothing of it is under `path` (`part_write`)."""
    target = resolve_path(path)
    folder = WORKSPACE / PART_WRITE_FOLDERS / WORKING_CONTEXT.get().get("root_task_id", "")
    relative = str(target.relative_to(current_workspace()))
    with FILE_LOCK:
        try:
            written = write_part(folder, target, relative, offset, data, size, sha256)
        except PartWriteRefusal as err:
            raise ToolError(str(err), code=err.code, status=err.status, details=err.details) from err
    return written


def patch_replacement(patch) -> tuple:
    """A patch's `old` and `new` texts as UTF-8 bytes; `old` is not empty."""
    if not isinstance(patch, dict) or "old" not in patch or "new" not in patch:
        raise ToolError("each patch requires old and new strings", code="bad_arguments", status=400)
    old, new = patch.get("old", ""), patch.get("new", "")
    if not isinstance(old, str) or not isinstance(new, str) or not old:
        raise ToolError("patch old/new values must be strings and old must not be empty", code="bad_arguments", status=400)
    return old.encode("utf-8"), new.encode("utf-8")


def require_utf8(opened) -> None:
    """Refuse a file that is not UTF-8, decoding it a block at a time, and return to its start."""
    decoder = codecs_getincrementaldecoder("utf-8")()
    try:
        while block := opened.read(COPY_BLOCK_BYTES):
            decoder.decode(block)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as err:
        raise ToolError("File is not UTF-8", code="invalid_source_encoding", status=422) from err
    opened.seek(0)


def replace_first(source, destination, old: bytes, new: bytes) -> bool:
    """Copy `source` to `destination` a block at a time with the first occurrence of `old` replaced by `new`; whether it
    occurred. Only the last `len(old) - 1` bytes of what was read can begin a match not yet seen, so only they are held
    back. In UTF-8 a whole character's bytes never match inside another character's, so a byte match is a text match."""
    window, found = b"", False
    while block := source.read(COPY_BLOCK_BYTES):
        if found:
            destination.write(block)
            continue
        window += block
        position = window.find(old)
        if position >= 0:
            destination.write(window[:position] + new + window[position + len(old) :])
            window, found = b"", True
            continue
        settled = len(window) - (len(old) - 1)
        if settled > 0:
            destination.write(window[:settled])
            window = window[settled:]
    destination.write(window)
    return found


def write_bytes(data: bytes, handle) -> None:
    handle.write(data)


@tool
def file_delete(path: str):
    """Delete one file or symbolic link from the workspace without following a final symbolic link."""
    target = resolve_entry_path(path)
    with FILE_LOCK:
        target.unlink(missing_ok=False)
    computed_return_value = {
        "path": str(target.relative_to(current_workspace())),
        "deleted": True,
    }
    return computed_return_value


@tool
def file_list(path: str = ".", depth: int = WHOLE_TREE_DEPTH, max_results: int = 0):
    """List the inspected root, files and directories with explicit recursive coverage.

    The listing has no entry or depth limit of its own. An omitted depth lists the whole tree, and its scan reports the
    levels it descended; a given depth stops there, and depth 0 lists nothing. It stops early only at the caller's
    positive `max_results`. Zero `max_results` returns every entry.
    """
    target = resolve_path(path)
    workspace = current_workspace()
    if not target.exists():
        raise ToolError(
            f"No such directory: {path!r} is resolved relative to the working directory, and '.' lists the working "
            "directory itself",
            code="not_found",
            status=404,
        )
    if not target.is_dir():
        raise ToolError("Path is not a directory", code="not_directory", status=400)
    whole_tree = int(depth) < 0
    depth = max(0, int(depth))
    max_results = max(0, int(max_results))
    started = time_monotonic()
    files = []
    directories = []
    links = []
    other = []
    depth_limited = not whole_tree and depth == 0
    pending = [(target, 0)] if whole_tree or depth else []
    deepest = 0
    visited_entries = 0
    visited_directories = 0
    stop_reason = "complete"
    root = {
        "path": str(target.relative_to(workspace)),
        "kind": "directory",
        "children": [],
    }
    tree_nodes = {root.get("path", ""): root}
    while pending:
        directory, directory_depth = pending.pop()
        with os_scandir(directory) as iterator:
            entries = list(iterator)
        visited_directories += 1
        visited_entries += len(entries)
        deepest = max(deepest, directory_depth + 1)
        children = []
        parent_node = tree_nodes.get(str(directory.relative_to(workspace)), {})
        # A directory is queued only after its own node is recorded, so a missing parent is a broken listing.
        if not parent_node:
            raise RuntimeError("workspace listing lost the node of a queued directory")
        for entry in sorted(entries, key=lambda item: item.name):
            if max_results and len(files) + len(directories) + len(links) + len(other) >= max_results:
                stop_reason = "result_limit"
                break
            candidate = Path(entry.path)
            relative_path = str(candidate.relative_to(workspace))
            if entry.is_symlink():
                links.append(relative_path)
                kind = "link"
            elif entry.is_file(follow_symlinks=False):
                files.append(relative_path)
                kind = "file"
            elif entry.is_dir(follow_symlinks=False):
                directories.append(relative_path)
                kind = "directory"
                if whole_tree or directory_depth + 1 < depth:
                    children.append((candidate, directory_depth + 1))
                else:
                    depth_limited = True
            else:
                other.append(relative_path)
                kind = "other"
            node: dict = {"path": relative_path, "kind": kind}
            if kind == "directory":
                node["children"] = []
                tree_nodes[relative_path] = node
            parent_node.get("children", []).append(node)
        if stop_reason != "complete":
            break
        pending.extend(reversed(children))
    computed_return_value = {
        "workspaceRoot": str(workspace),
        "root": root,
        "files": sorted(files),
        "directories": sorted(directories),
        "links": sorted(links),
        "other": sorted(other),
        "scan": {
            "depth": deepest if whole_tree else depth,
            "depthLimited": depth_limited,
            "complete": stop_reason == "complete" and not depth_limited,
        },
        "truncated": stop_reason != "complete",
        "visitedEntries": visited_entries,
        "visitedDirectories": visited_directories,
        "durationMs": round((time_monotonic() - started) * 1000, 3),
        "stopReason": stop_reason,
    }
    return computed_return_value


@tool
def file_search(pattern: str, path: str = ".", max_results: int = 0):
    """Search text files with ripgrep, including hidden and ignored files (excluding `.git` metadata directories unless
    searched directly), and return structured matches: every match, or the caller's positive `max_results`."""
    target = resolve_path(path)
    max_results = max(0, int(max_results))
    parser_limit = max_results + 1 if max_results else 0
    command = ["rg", "--json", "--hidden", "--no-ignore"]
    if ".git" not in target.relative_to(current_workspace()).parts:
        command.extend(["--glob", "!**/.git/**"])
    command.extend(["-e", pattern, "--", str(target)])
    result = internal_run_process(
        command,
        stdout_parser=functools_partial(search_matches, max_results=parser_limit, base=current_workspace()),
        parsed_exit_codes=(0, 1),
    )
    if result.get("exitCode", ()) not in (0, 1):
        require_process_success(result, "file search")
    matches = result.get("stdout", [])
    truncated = bool(max_results) and len(matches) > max_results
    if truncated:
        matches = matches[:max_results]
    computed_return_value = {
        "matches": matches,
        "truncated": truncated,
    }
    return computed_return_value


@tool
def file_search_scoped(repository_root: str, symbol: str, max_results: int = 0):
    """Return every distinct Python-source path that names the symbol, or the caller's positive `max_results` of them."""
    if type(repository_root) is not str or not repository_root or type(symbol) is not str:
        raise ToolError("Scoped Python search requires repository root and symbol", code="bad_arguments", status=400)
    if not symbol.isidentifier():
        raise ToolError("Scoped Python search symbol is invalid", code="bad_arguments", status=400)
    if type(max_results) is not int or max_results < 0:
        raise ToolError("Scoped Python search limit is invalid", code="bad_arguments", status=400)
    root = resolve_path(repository_root)
    if not root.is_dir():
        raise ToolError("Scoped Python repository root is missing", code="path_missing", status=404)
    canonical_symbol = unicodedata_normalize("NFKC", symbol)
    base_rg = ["rg", "--json", "--max-count", "1", "--hidden", "--no-ignore", "--glob", "*.py", "--glob", "!**/.git/**"]
    parser = functools_partial(scoped_matches, root=root)
    result = internal_run_process(
        [*base_rg, "--fixed-strings", "-e", canonical_symbol, "--", str(root)], stdout_parser=parser, parsed_exit_codes=(0, 1)
    )
    if result.get("exitCode", -1) not in (0, 1):
        require_process_success(result, "scoped Python search")
    matches_by_path = {entry.get("relative_path", ""): entry for entry in result.get("stdout", [])}
    non_ascii = internal_run_process(
        [*base_rg, "-e", r"[^\x00-\x7F]", "--", str(root)], stdout_parser=parser, parsed_exit_codes=(0, 1)
    )
    if non_ascii.get("exitCode", -1) not in (0, 1):
        require_process_success(non_ascii, "scoped Python search")
    for candidate in non_ascii.get("stdout", []):
        relative = candidate.get("relative_path", "")
        if not relative or relative in matches_by_path:
            continue
        target = (root / decode_path_text(relative)).resolve()
        if not target.is_relative_to(root):
            raise ToolError("Scoped Python search escaped its repository root", code="path_escape", status=400)
        try:
            opened, state = scoped_repository_file(root, target)
        except (FileNotFoundError, PermissionError, NotADirectoryError):
            continue
        del state
        with opened:
            matched_line = nfkc_stream_line(opened, canonical_symbol)
        if matched_line > 0:
            matches_by_path[relative] = {"relative_path": relative, "line": matched_line}
    matches = [matches_by_path.get(path, {}) for path in sorted(matches_by_path)]
    truncated = bool(max_results) and len(matches) > max_results
    if truncated:
        matches = matches[:max_results]
    search = {"repository_root": str(root), "symbol": symbol, "matches": matches, "truncated": truncated}
    return search


def scoped_matches(lines, root: Path) -> list:
    """Each distinct Python-source path beneath `root` that ripgrep's JSON lines name, sorted by path."""
    try:
        matches = scoped_ripgrep_matches(lines, root)
    except ValueError as err:
        raise ToolError("Scoped Python search escaped its repository root", code="path_escape", status=400) from err
    return matches


PACKAGE_PATTERN = re_compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*([=<>!~\[\]][a-zA-Z0-9._,<>=!~\[\]]*)?$")


@tool
def pip_install(packages: list):
    """Install packages directly when networking is enabled."""
    require_network("pip_install")
    if not isinstance(packages, list) or not packages:
        raise ToolError("packages must be a non-empty list", code="bad_arguments", status=400)
    for package in packages:
        if not isinstance(package, str) or not PACKAGE_PATTERN.fullmatch(package):
            raise ToolError(f"Invalid package: {package}", code="bad_arguments", status=400)
    command = ["pip", "install", "--no-cache-dir", "--", *packages]
    result = internal_run_process(command)
    computed_return_value = require_process_success(
        result,
        "pip install",
    )
    return computed_return_value


@tool
def pip_uninstall(packages: list):
    """Uninstall packages that pip_install added at runtime."""
    if not isinstance(packages, list) or not packages:
        raise ToolError("packages must be a non-empty list", code="bad_arguments", status=400)
    if any(not isinstance(package, str) or not re_fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", package) for package in packages):
        raise ToolError("Invalid package name", code="bad_arguments", status=400)
    computed_return_value = require_process_success(
        internal_run_process(["pip", "uninstall", "-y", "--", *packages]),
        "pip uninstall",
    )
    return computed_return_value


def parse_pip_list(output) -> list:
    """Stream-decode `pip list --format=json` bounded by one Workspace answer and container memory."""
    size = os_fstat(output.fileno()).st_size
    if size > PAYLOAD_LIMIT_BYTES or not whole_read_fits(size):
        raise ToolError(
            "Package list output cannot fit in one Workspace message",
            code="response_too_large",
            status=413,
        )
    try:
        entries = package_list_entries(output, PAYLOAD_LIMIT_BYTES)
    except OverflowError as err:
        raise ToolError(
            "Package list output cannot fit in one Workspace message",
            code="response_too_large",
            status=413,
        ) from err
    return entries


@tool
def pip_list():
    """List installed packages."""
    result = require_process_success(
        internal_run_process(["pip", "list", "--format=json"], stdout_stream_parser=parse_pip_list),
        "pip list",
    )
    computed_return_value = result.get("stdout", [])
    return computed_return_value


@tool
def pip_freeze():
    """Return installed packages in requirements-file form."""
    result = require_process_success(internal_run_process(["pip", "freeze"]), "pip freeze")
    computed_return_value = result.get("stdout", "")
    return computed_return_value


@tool
def run_command(command: str):
    """Execute a shell command in the workspace; the watchdog ends it only when it stalls."""
    if not isinstance(command, str) or not command.strip():
        raise ToolError("command must be a non-empty string", code="bad_arguments", status=400)
    computed_return_value = internal_run_process(command, shell=True)
    return computed_return_value


@tool
def run_python(script: str):
    """Execute Python code in the workspace; the watchdog ends it only when it stalls."""
    if not isinstance(script, str) or not script.strip():
        raise ToolError("script must be a non-empty string", code="bad_arguments", status=400)
    with tempfile_TemporaryFile(mode="w+b") as source:
        source.write(script.encode("utf-8"))
        source.seek(0)
        descriptor = source.fileno()
        bootstrap = (
            f"with open({descriptor}, encoding='utf-8') as source:\n"
            "    source_code = compile(source.read(), '<string>', 'exec')\n"
            "del source\n"
            "exec(globals().pop('source_code'))"
        )
        result = internal_run_process([sys_executable, "-c", bootstrap], inherited_descriptors=(descriptor,))
    return result


def validate_git_atom(value, label):
    if not isinstance(value, str) or not value or value.startswith("-") or "\x00" in value:
        raise ToolError(f"Invalid Git {label}", code="bad_arguments", status=400)
    return False


@tool
def git_init(branch: str = "main"):
    """Initialize a local Git repository with a validated initial branch."""
    validate_git_atom(branch, "branch")
    validation = run_git(["check-ref-format", "--branch", branch])
    require_process_success(validation, "git branch validation")
    result = run_git(["init", f"--initial-branch={branch}"], text_lines)
    require_process_success(result, "git init")
    current = require_process_success(run_git(["branch", "--show-current"], text_lines), "git branch")
    current_lines = current.get("stdout", [])
    actual_branch = current_lines[0] if current_lines else "HEAD"
    output = {
        "branch": actual_branch,
        "initialized": True,
        "message": "\n".join(result.get("stdout", [])),
    }
    return output


def remove_clone_tree(tree: Path) -> str:
    """Remove a staged or displaced clone tree, returning the first OSError type name if anything remains."""
    first_error = ""
    if tree.is_symlink() or not tree.is_dir():
        try:
            tree.unlink(missing_ok=True)
        except OSError as err:
            first_error = type(err).__name__
        return first_error
    try:
        entries = list(tree.iterdir())
    except OSError as err:
        return type(err).__name__
    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir():
                entry.unlink(missing_ok=True)
            else:
                shutil_rmtree(entry)
        except OSError as err:
            if not first_error:
                first_error = type(err).__name__
    if not first_error:
        try:
            tree.rmdir()
        except OSError as err:
            first_error = type(err).__name__
    return first_error


def remove_displaced_clones(workspace: Path, logger) -> None:
    """Remove staged or displaced clone trees left by earlier runs under `workspace`."""
    folder = workspace / CLONE_STAGE_FOLDERS
    if folder.is_symlink() or folder.exists() and folder.resolve() != folder:
        logger.warning("clone staging folder %s is a link; it is left as it is", folder)
        return
    if not folder.is_dir():
        return
    removed = 0
    for child in list(folder.iterdir()):
        error = remove_clone_tree(child)
        if error:
            logger.warning("displaced clone tree %s could not be removed at startup: %s", child.name, error)
        else:
            removed += 1
    logger.info("%s staged or displaced clone trees of earlier runs were removed", removed)


@tool
def git_clone(repo_url: str, branch: str = "main"):
    """Stage a clone before replacing the workspace when egress is enabled."""
    require_network("git_clone")
    validate_git_atom(repo_url, "repository URL")
    validate_git_atom(branch, "branch")
    workspace = current_workspace()
    clone_root = WORKSPACE / CLONE_STAGE_FOLDERS
    staging = clone_root / f"staging-{uuid4().hex}"
    displaced = clone_root / f"displaced-{uuid4().hex}"
    placed = []
    with FILE_LOCK:
        clone_root.mkdir(parents=True, exist_ok=True)
        if clone_root.resolve() != clone_root:
            raise ToolError("Clone staging folder is a link", code="path_escape", status=400)
        try:
            result = run_git(["clone", "--branch", branch, "--", repo_url, str(staging)])
            require_process_success(result, "git clone")
            displaced.mkdir(parents=False, exist_ok=False)
            for item in list(workspace.iterdir()):
                item.rename(displaced / item.name)
            for item in list(staging.iterdir()):
                destination = workspace / item.name
                shutil_move(str(item), destination)
                placed.append(destination)
            staging.rmdir()
        except Exception:
            for destination in placed:
                if destination.is_symlink() or not destination.is_dir():
                    destination.unlink(missing_ok=True)
                else:
                    shutil_rmtree(destination, ignore_errors=True)
            if displaced.is_dir():
                for prior in list(displaced.iterdir()):
                    prior.rename(workspace / prior.name)
                displaced.rmdir()
            shutil_rmtree(staging, ignore_errors=True)
            raise
        cleanup_error = remove_clone_tree(displaced)
        for leftover in list(clone_root.iterdir()):
            if leftover != displaced and leftover.name.startswith("displaced-"):
                remove_clone_tree(leftover)
    reply: dict = {"repository": repo_url, "branch": branch, "cloned": True}
    if cleanup_error:
        LOGGER.warning(
            "git_clone installed %s (%s) while displaced tree %s remains pending cleanup: %s",
            repo_url,
            branch,
            displaced.name,
            cleanup_error,
        )
        reply["displacedCleanupPending"] = True
    return reply


@tool
def git_status(path: str = "."):
    """Return the current repository branch and changes."""
    target = resolve_path(path)
    revalidate_git_metadata(target)
    branch = require_process_success(
        run_git(["-C", str(target), "branch", "--show-current"], text_lines),
        "git branch",
    )
    status = require_process_success(
        run_git(["-C", str(target), "--no-optional-locks", "status", "--porcelain"], text_lines),
        "git status",
    )
    head = run_git(["-C", str(target), "rev-parse", "--verify", "HEAD"], text_lines)
    head_lines = head.get("stdout", []) if head.get("ok", False) else []
    computed_return_value = {
        "branch": "".join(branch.get("stdout", [])[:1]),
        "head_sha": "".join(head_lines[:1]),
        "changes": status.get("stdout", []),
    }
    return computed_return_value


@tool
def git_diff(staged: bool = False, path: str = ".", base_ref: str = "", head_ref: str = "", include_untracked: bool = False):
    """Return the whole repository diff, a commit-range diff, or uncommitted tracked and untracked changes."""
    target = resolve_path(path)
    revalidate_git_metadata(target)
    if base_ref or head_ref:
        validate_git_atom(base_ref, "base_ref")
        validate_git_atom(head_ref, "head_ref")
        result = require_process_success(run_git(["-C", str(target), "diff", f"{base_ref}..{head_ref}"]), "git diff")
        range_return = {"diff": result.get("stdout", "")}
        return range_return
    if include_untracked and not staged:
        try:
            untracked_diff = uncommitted_and_untracked_diff(target)
        except ValueError as err:
            raise ToolError(str(err), code="process_failed", status=400) from err
        return untracked_diff
    args = ["-C", str(target), "diff", "--staged"] if staged else ["-C", str(target), "diff"]
    result = require_process_success(run_git(args), "git diff")
    computed_return_value = {"diff": result.get("stdout", "")}
    return computed_return_value


@tool
def git_working_tree_digest(path: str = "."):
    """Return `HEAD` and the deterministic SHA-256 digest of all tracked and untracked files in the clone."""
    target = resolve_path(path)
    try:
        summary = compute_sandbox_working_tree_digest(target)
    except ValueError as err:
        raise ToolError(str(err), code="process_failed", status=400) from err
    return summary


@tool
def git_commit(message: str):
    """Stage all workspace changes and commit them locally."""
    if not isinstance(message, str) or not message.strip():
        raise ToolError("message must be a non-empty string", code="bad_arguments", status=400)
    revalidate_git_metadata(current_workspace())
    require_process_success(run_git(["add", "-A"]), "git add")
    result = require_process_success(
        run_git(["commit", "-m", message]),
        "git commit",
    )
    computed_return_value = result.get("stdout", "")
    return computed_return_value


@tool
def git_push(remote: str = "origin", branch: str = ""):
    """Push commits directly to the selected remote when networking is enabled."""
    require_network("git_push")
    validate_git_atom(remote, "remote")
    revalidate_git_metadata(current_workspace())
    if not branch:
        current = require_process_success(
            run_git(["branch", "--show-current"], text_lines),
            "git branch",
        )
        branch = "".join(current.get("stdout", [])[:1])
    validate_git_atom(branch, "branch")
    result = run_git(["push", "--", remote, branch])
    require_process_success(result, "git push")
    return {"remote": remote, "branch": branch, "pushed": True}


@tool
def git_log(limit: int = 0, path: str = "."):
    """Return the repository's Git commits, newest first, as structured commit records: every commit, or the caller's
    positive `limit` of the most recent."""
    target = resolve_path(path)
    revalidate_git_metadata(target)
    try:
        requested_limit = int(limit)
    except (TypeError, ValueError) as err:
        raise ToolError("limit must be an integer", code="bad_arguments", status=400) from err
    if requested_limit < 0:
        raise ToolError("limit must be 0 for every commit or a positive count", code="bad_arguments", status=400)
    count = [f"--max-count={requested_limit + 1}"] if requested_limit else []
    result = run_git(["-C", str(target), "log", *count, "--format=%H%x00%h%x00%aI%x00%s"], log_commits)
    require_process_success(result, "git log")
    listed = result.get("stdout", [])
    truncated = bool(requested_limit) and len(listed) > requested_limit
    commits = listed[:requested_limit] if requested_limit else listed
    output = {"commits": commits, "truncated": truncated}
    return output


@tool
def workspace_tree(depth: int = WHOLE_TREE_DEPTH, max_results: int = 0):
    """Return the workspace file tree for initial task context: the whole tree, or the caller's depth."""
    result = file_list(".", depth=depth, max_results=max_results)
    return result


@tool
def python_version():
    """Get the Python version string."""
    return sys_version


def json_type(annotation):
    origin = getattr(annotation, "__origin__", False)
    if origin is list or annotation is list:
        arguments = getattr(annotation, "__args__", ())
        schema: dict = {"type": "array"}
        if arguments:
            schema["items"] = {"type": json_type(arguments[0])}
        return schema
    if origin is dict or annotation is dict:
        return {"type": "object"}
    computed_return_value = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
    }.get(annotation, "any")
    return computed_return_value


def camel_case(name):
    first, *rest = name.split("_")
    computed_return_value = first + "".join(part.capitalize() for part in rest)
    return computed_return_value


def snake_case(name):
    computed_return_value = re_sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    return computed_return_value


def observed_mounts() -> list:
    """Describe actual directory mount permissions; metadata grants no Task authority."""
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, PermissionError) as err:
        LOGGER.warning("Workspace mount metadata unavailable error_type=%s", type(err).__name__)
        unavailable = []
        return unavailable
    mounts = {}
    for line in lines:
        fields = line.split(" - ", 1)[0].split()
        if len(fields) < 6:
            raise ValueError("Workspace mount metadata has an invalid record")
        mount_path = fields[4]
        for encoded, decoded in (
            ("\\040", " "),
            ("\\011", "\t"),
            ("\\012", "\n"),
            ("\\134", "\\"),
        ):
            mount_path = mount_path.replace(encoded, decoded)
        target = Path(mount_path)
        try:
            if target.is_dir() and str(target.resolve()) == mount_path:
                mounts[mount_path] = {
                    "path": mount_path,
                    "readOnly": bool(os_statvfs(mount_path).f_flag & ST_RDONLY),
                }
        except PermissionError:
            LOGGER.debug("Workspace mount excluded reason=permission_denied")
    observed = [mounts.get(path, {}) for path in sorted(mounts)]
    return observed


def build_manifest():
    """Describe every tool with a JSON-schema-shaped signature."""
    tools = []
    for name, fn in TOOLS.items():
        parameters = []
        for param_name, param in inspect_signature(fn).parameters.items():
            required = param.default is inspect_Parameter.empty
            type_schema = json_type(param.annotation)
            if isinstance(type_schema, str):
                type_schema = {"type": type_schema}
            descriptor = {
                "name": camel_case(param_name),
                "required": required,
                **type_schema,
            }
            if not required:
                descriptor["default"] = param.default
            parameters.append(descriptor)
        tools.append(
            {
                "name": name,
                "description": (fn.__doc__ or "").strip(),
                "parameters": parameters,
            }
        )
    manifest = {
        "protocol": PROTOCOL_NAME,
        "incarnation": "",
        "egressPolicy": EGRESS_POLICY,
        "egressEnforcement": EGRESS_ENFORCEMENT,
        "mounts": observed_mounts(),
        "tools": tools,
    }
    return manifest


def build_readiness_report():
    """Return dependency, workspace, and capacity readiness information."""
    required_tools = ("git", "pip", "rg")
    tools = {name: bool(shutil_which(name)) for name in required_tools}
    workspace_exists = WORKSPACE.is_dir()
    workspace_writable = False
    workspace_free_bytes = 0
    if workspace_exists:
        try:
            with tempfile_NamedTemporaryFile(dir=WORKSPACE):
                workspace_writable = True
            workspace_free_bytes = shutil_disk_usage(WORKSPACE).free
        except OSError:
            workspace_writable = False
    dependencies_ready = all(tools.values())
    ready = workspace_exists and workspace_writable and dependencies_ready
    status = "healthy" if ready else "unhealthy"
    result = {
        "status": status,
        "checks": {
            "workspaceExists": workspace_exists,
            "workspaceWritable": workspace_writable,
            "workspaceFreeBytes": workspace_free_bytes,
            "tools": tools,
        },
    }
    if not ready:
        problems = []
        if not workspace_exists:
            problems.append(f"workspace {WORKSPACE} does not exist")
        elif not workspace_writable:
            problems.append(f"workspace {WORKSPACE} is not writable")
        missing = [name for name, found in tools.items() if not found]
        if missing:
            problems.append(f"required tools not on PATH: {', '.join(missing)}")
        result["error"] = {
            "code": "unhealthy",
            "message": "sandbox is not ready: " + "; ".join(problems),
        }
    return result


class WorkspaceService(WorkspaceServiceServicer):
    """Own authenticated RPC admission, accepted work, tool slots and one health projection.

    Every call runs on a thread of its own, and a tool call that finds every tool slot taken waits its turn in arrival
    order (`call_admission`), so no call is refused for want of a thread or a slot."""

    def __init__(self, auth_token: str, args):
        self.auth_token = auth_token
        self.incarnation = str(uuid4())
        self.max_concurrent_requests = args.max_concurrent_requests
        self.turns = ToolTurns(self.max_concurrent_requests)
        self.health = WorkspaceHealth(self.incarnation)
        self.workers = CallThreads()
        self.rpc = grpc_server(
            self.workers,
            options=(
                ("grpc.max_receive_message_length", PROTOBUF_MESSAGE_LIMIT_BYTES),
                ("grpc.max_send_message_length", PROTOBUF_MESSAGE_LIMIT_BYTES),
                # A client's keepalive watchdog pings through a long silent tool call; the server answers every ping
                # instead of counting it as abuse and closing the connection.
                ("grpc.http2.max_ping_strikes", 0),
            ),
        )
        add_WorkspaceServiceServicer_to_server(self, self.rpc)
        self.port = 0
        self.closed = False

    def start(self, address: str) -> int:
        """Bind and start the sole tool transport; a failed bind cannot become ready."""
        self.port = self.rpc.add_insecure_port(address)
        if not self.port:
            raise RuntimeError("Workspace gRPC address could not bind")
        self.rpc.start()
        self.health.grpc_state.update(available=True, url=address.rpartition(":")[0] + ":" + str(self.port))
        return self.port

    def close(self) -> None:
        """Stop admission and wait for every call in progress to finish and send its reply, with no grace after which a
        call is cancelled; a tool call still waiting for its turn takes it and runs, and a call whose caller disconnected
        still runs its tool function to its end."""
        if not self.closed:
            self.closed = True
            self.health.grpc_state["available"] = False
            self.rpc.stop(threading_TIMEOUT_MAX).wait()
            self.workers.shutdown(wait=True)

    def authorize(self, context, operation: str) -> None:
        headers = [value for key, value in context.invocation_metadata() if key == "authorization"]
        expected = f"Bearer {self.auth_token}".encode("utf-8")
        if len(headers) != 1 or type(headers[0]) is not str or not hmac_compare_digest(headers[0].encode("utf-8"), expected):
            self.health.refused(operation, "UNAUTHORIZED", "unauthorized")
            context.abort(StatusCode.UNAUTHENTICATED, "A valid Workspace service key is required")

    def decode(self, request, context, fields) -> dict:
        try:
            payload = decode_envelope(request.payload, PAYLOAD_LIMIT_BYTES, "Workspace")
            purposes = fields if type(fields) is tuple else (fields,)
            if set(payload) not in purposes:
                raise ValueError("Workspace RPC fields differ from its operation contract")
            if "request_id" in payload:
                identifier = payload.get("request_id", "")
                if type(identifier) is not str or not re_fullmatch(REQUEST_ID_PATTERN, identifier):
                    raise ValueError("Workspace request ID is invalid")
            if "read_part_bytes" in payload:
                part = payload.get("read_part_bytes", 0)
                if type(part) is not int or not 0 < part <= PAYLOAD_LIMIT_BYTES:
                    raise ValueError("Workspace read part is not a length within one answer")
        except (TypeError, ValueError, OverflowError) as err:
            self.health.refused("request", "INVALID_ARGUMENT", "invalid_request")
            context.abort(StatusCode.INVALID_ARGUMENT, str(err))
            raise
        return payload

    def encode(self, payload: dict):
        encoded = encode_envelope(payload, PAYLOAD_LIMIT_BYTES, "Workspace")
        response = WorkspaceEnvelope(payload=encoded)
        return response

    def readiness(self) -> dict:
        payload = build_readiness_report()
        payload.update({"incarnation": self.incarnation, "egressPolicy": EGRESS_POLICY, "egressEnforcement": EGRESS_ENFORCEMENT})
        return payload

    def health_snapshot(self) -> dict:
        snapshot = self.health.snapshot(
            build_readiness_report(),
            {
                "egress_policy": EGRESS_POLICY,
                "egress_enforcement": EGRESS_ENFORCEMENT,
                "image": IMAGE,
                "tool_call_limit": self.max_concurrent_requests,
            },
        )
        return snapshot

    def CheckHealth(self, request, context):
        self.decode(request, context, set())
        response = self.encode(self.readiness())
        return response

    def Describe(self, request, context):
        self.authorize(context, "manifest")
        payload = self.decode(request, context, ({"request_id"}, {"request_id", "root_task_id", "paths"}))
        identifier = payload.get("request_id", "")
        root, paths = payload.get("root_task_id", ""), payload.get("paths", [])
        if (
            type(root) is not str
            or "root_task_id" in payload
            and not root
            or type(paths) is not list
            or any(
                type(path) is not str
                or not path
                or path == "."
                or Path(path).is_absolute()
                or "\\" in path
                or any(part in {"", ".", ".."} for part in path.split("/"))
                or any(ord(character) < 32 for character in path)
                for path in paths
            )
            or len(set(paths)) != len(paths)
            or paths
            and not root
        ):
            self.health.refused("manifest", "INVALID_ARGUMENT", "invalid_request")
            context.abort(StatusCode.INVALID_ARGUMENT, "Root metadata requires distinct canonical relative paths")
        key = self.health.received("manifest", {"request_id": identifier})
        try:
            manifest = build_manifest()
            manifest.update(
                {"incarnation": self.incarnation, "request_id": identifier, "runningRequests": self.health.running_requests()}
            )
            if root:
                with FILE_LOCK:
                    manifest["file_catalog"] = root_file_catalog(root, paths)
            response = self.encode(manifest)
        except ToolError as err:
            self.health.finished(key, "CATALOGUE_FAILED", err.code)
            context.abort(StatusCode.FAILED_PRECONDITION, str(err))
            raise
        except (TypeError, ValueError, OSError):
            self.health.finished(key, "MANIFEST_FAILED", "manifest_failed")
            context.abort(StatusCode.INTERNAL, "Workspace manifest is unavailable")
            raise
        self.health.finished(key, "OK", "")
        return response

    def InvokeTool(self, request, context):
        self.authorize(context, "tool")
        # A call may name the read part its caller reads in; one that names none is answered in the shared read part and,
        # having no part reader, is refused an output larger than it. A run's reply carries at most one part of each output.
        payload = self.decode(
            request,
            context,
            (
                {"name", "arguments", "request_id", "root_task_id"},
                {"name", "arguments", "request_id", "root_task_id", "read_part_bytes"},
            ),
        )
        name = payload.get("name", "")
        arguments = payload.get("arguments", {})
        root = payload.get("root_task_id", "")
        if type(name) is not str or not re_fullmatch(r"[a-z][a-z0-9_]*", name):
            self.health.refused("tool", "INVALID_ARGUMENT", "invalid_request")
            context.abort(StatusCode.INVALID_ARGUMENT, "Workspace tool name is invalid")
        fn = TOOLS.get(name, False)
        operation = name if fn is not False else "unknown tool"
        if type(arguments) is not dict or any(type(key) is not str for key in arguments):
            self.health.refused(operation, "INVALID_ARGUMENT", "invalid_request")
            context.abort(StatusCode.INVALID_ARGUMENT, "Workspace arguments require a string-key mapping")
        identifier = payload.get("request_id", "")
        working = (
            {"root_task_id": root}
            if type(root) is str and re_fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", root)
            else {}
        )
        if not working:
            response = self.refuse(identifier, operation, 400, "invalid_working_context", "A canonical root Task is required", {})
            return response
        if fn is False:
            response = self.refuse(identifier, operation, 404, "unknown_tool", "Workspace tool is unknown", working)
            return response
        arrived = time_monotonic()
        # Accepted: reserve arrival order and health tracking together, then wait until earlier tool calls finish.
        key = self.turns.take(
            lambda waits: self.health.received(name, {"request_id": identifier, "root_task_id": root}, waits=waits)
        )
        self.health.admitted(key)
        started = time_monotonic()
        context_token = False
        observation = {"request_id": identifier, "status_code": 200, "result": {}, "workspace_context": working}
        code = ""
        try:
            normalized = {snake_case(key): value for key, value in arguments.items()}
            if len(normalized) != len(arguments):
                raise ToolError("Tool arguments repeat a normalized name", code="bad_arguments", status=400)
            inspect_signature(fn).bind(**normalized)
            resolved = request_working_context(root)
            context_token = WORKING_CONTEXT.set(
                {
                    **resolved,
                    "request_id": identifier,
                    "read_part_bytes": payload.get("read_part_bytes", READ_PART_LIMIT_BYTES),
                    "reads_references": "read_part_bytes" in payload,
                }
            )
            observation["result"] = fn(**normalized)
        except ToolError as err:
            code = err.code
            observation.update({"status_code": err.status, "result": {"error": {**err.details, "code": code, "message": str(err)}}})
        except (OSError, TypeError, ValueError) as err:
            status, code, message = tool_failure(err)
            observation.update({"status_code": status, "result": {"error": {"code": code, "message": message}}})
        except Exception:
            code = "internal_error"
            LOGGER.exception("Unhandled tool error request_id=%s tool=%s", identifier, name)
            observation.update({"status_code": 500, "result": {"error": {"code": code, "message": "Tool execution failed"}}})
        finally:
            if context_token is not False:
                WORKING_CONTEXT.reset(context_token)
            # Encoding is part of the outcome, and a disconnected client cannot release this slot early.
            try:
                response = self.encode(observation)
            except (TypeError, ValueError, OverflowError):
                code = "response_too_large"
                observation.update(
                    {
                        "status_code": 413,
                        "result": {"error": {"code": code, "message": "Tool response cannot be one Workspace message"}},
                    }
                )
                response = self.encode(observation)
            finally:
                self.turns.leave()
                result = observation.get("result", {})
                outcome = (
                    code.upper() if code else "PROCESS_FAILED" if type(result) is dict and result.get("ok", True) is False else "OK"
                )
                self.health.finished(key, outcome, code)
                LOGGER.info(
                    "tool_request request_id=%s tool=%s status=%s outcome=%s waited_ms=%.3f duration_ms=%.3f",
                    identifier,
                    name,
                    observation.get("status_code", 0),
                    outcome,
                    (started - arrived) * 1000,
                    (time_monotonic() - started) * 1000,
                )
        return response

    def refuse(self, identifier: str, operation: str, status: int, code: str, message: str, working: dict):
        self.health.refused(operation, code.upper(), code)
        response = self.encode(
            {
                "request_id": identifier,
                "status_code": status,
                "result": {"error": {"code": code, "message": message}},
                "workspace_context": working,
            }
        )
        return response


def tool_failure(error: Exception) -> tuple:
    """Classify the owning tool's bounded failure without leaking paths, arguments or subprocess output."""
    if isinstance(error, FileNotFoundError):
        failure = (
            404,
            "not_found",
            "Requested file or tool was not found; a file path is resolved relative to the working directory, this Task's own "
            "folder, and a path outside it cannot be reached by a file tool",
        )
    elif isinstance(error, IsADirectoryError):
        failure = (400, "not_file", "Expected a file")
    elif isinstance(error, NotADirectoryError):
        failure = (400, "not_directory", "Expected a directory")
    elif isinstance(error, PermissionError):
        failure = (403, "permission_denied", "Tool access was denied")
    elif isinstance(error, OSError):
        failure = (422, "tool_io_error", "Tool I/O failed")
    else:
        failure = (400, "bad_arguments", "Invalid tool arguments")
    return failure


def parse_args(argv: list):
    """Parse explicit server settings supplied by the container manager."""
    parser = argparse_ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--health-port", type=int, default=DEFAULT_HEALTH_PORT)
    parser.add_argument("--auth-token-fd", type=int, required=True)
    parser.add_argument("--egress-policy", choices=("web", "deny", "direct"), default="direct")
    parser.add_argument("--egress-enforcement", choices=("container", "deployment"), default="container")
    parser.add_argument("--max-concurrent-requests", type=int, default=DEFAULT_MAX_CONCURRENT_REQUESTS)
    parser.add_argument("--process-watchdog-seconds", type=int, default=DEFAULT_PROCESS_WATCHDOG_SECONDS)
    parser.add_argument("--request-read-watchdog-seconds", type=float, default=DEFAULT_REQUEST_READ_WATCHDOG_SECONDS)
    parser.add_argument("--image", default="")
    computed_return_value = parser.parse_args(argv)
    return computed_return_value


def withhold_process_access() -> None:
    """Close the server's own process to every other process of its account before it reads its key.

    Tool processes run under the server's account, and processes of one account can otherwise open each other's memory,
    descriptors and environment through /proc and ptrace, so code a Task runs could read the key out of the server's
    memory or rewrite the running server. A process that is not dumpable is reachable that way only with CAP_SYS_PTRACE,
    which no process in the container holds. Each tool process is an exec of its own program and so is dumpable again:
    the watchdog still reads its processes.
    """
    libc = ctypes_CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        number = ctypes_get_errno()
        raise OSError(number, "the Workspace server could not close its process to tool processes")


def read_auth_token(args):
    """Read the bearer key once from a regular file and close it, so no tool child inherits it."""
    descriptor = args.auth_token_fd
    with os_fdopen(descriptor, "rb") as stream:
        metadata = os_fstat(stream.fileno())
        if not S_ISREG(metadata.st_mode):
            raise ValueError("auth token file must be a regular file")
        content = stream.read(MAX_AUTH_TOKEN_FILE_BYTES + 1)
    if len(content) > MAX_AUTH_TOKEN_FILE_BYTES:
        raise ValueError("auth token file exceeds its bound")
    token = content.decode("utf-8").removesuffix("\n")
    max_token_length = MAX_AUTH_TOKEN_FILE_BYTES - 1
    if (
        len(token) < MIN_AUTH_TOKEN_LENGTH
        or len(token) > max_token_length
        or any(not 32 <= ord(character) <= 126 for character in token)
    ):
        raise ValueError(
            f"auth token must be one printable ASCII line between {MIN_AUTH_TOKEN_LENGTH} and {max_token_length} characters"
        )
    return token


def configure(args):
    """Apply validated process-wide settings before accepting requests."""
    global WORKSPACE, EGRESS_POLICY, EGRESS_ENFORCEMENT
    global PROCESS_WATCHDOG_SECONDS, IMAGE
    if not 1 <= args.port <= 65535 or not 1 <= args.health_port <= 65535 or args.port == args.health_port:
        raise ValueError("gRPC and health ports must be distinct ports between 1 and 65535")
    for name in ("max_concurrent_requests", "process_watchdog_seconds"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if (
        not math_isfinite(args.request_read_watchdog_seconds)
        or args.request_read_watchdog_seconds <= 0
        or args.request_read_watchdog_seconds > threading_TIMEOUT_MAX
    ):
        raise ValueError("request_read_watchdog_seconds must be a finite positive interval within platform timeout bounds")
    WORKSPACE = args.workspace.resolve()
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    remove_unowned_run_outputs(WORKSPACE, TASK_FOLDERS, LOGGER)
    remove_unfinished_writes(WORKSPACE, LOGGER)
    remove_displaced_clones(WORKSPACE, LOGGER)
    EGRESS_POLICY = args.egress_policy
    EGRESS_ENFORCEMENT = args.egress_enforcement
    PROCESS_WATCHDOG_SECONDS = args.process_watchdog_seconds
    IMAGE = args.image
    return False


class JournalStreamFormatter(logging_Formatter):
    """Prefix the stream record with its syslog priority for systemd's journal stream."""

    priorities = {logging_CRITICAL: 2, logging_ERROR: 3, logging_WARNING: 4, logging_INFO: 6, logging_DEBUG: 7}

    def format(self, record):
        return f"<{self.priorities.get(record.levelno, 6)}>{super().format(record)}"


def upgrade_pip() -> bool:
    """Upgrade pip on startup when network egress is permitted, using the process watchdog and without failing start."""
    if EGRESS_POLICY == "deny":
        LOGGER.info("workspace_pip_upgrade skipped egress_policy=deny")
        return False
    try:
        result = internal_run_process(
            [sys_executable, "-m", "pip", "install", "--no-cache-dir", "--upgrade", "pip"],
            cwd=str(WORKSPACE),
            capture_output=False,
        )
    except (OSError, RuntimeError) as err:
        LOGGER.warning("workspace_pip_upgrade failed error=%s", type(err).__name__)
        return False
    if result.get("ok", False) and not result.get("stalled", False):
        LOGGER.info("workspace_pip_upgrade completed duration_ms=%s", result.get("durationMs", 0))
        return True
    LOGGER.warning(
        "workspace_pip_upgrade failed exit_code=%s stalled=%s",
        result.get("exitCode", -1),
        result.get("stalled", False),
    )
    return False


def main(argv: list):
    # Before any thread exists, so every thread and tool process the server starts inherits the block (first_process).
    hold_signals()
    handler = logging_StreamHandler()
    handler.setFormatter(JournalStreamFormatter("%(asctime)s %(levelname)s %(message)s"))
    logging_basicConfig(level=logging_INFO, handlers=[handler])
    withhold_process_access()
    args = parse_args(argv)
    auth_token = read_auth_token(args)
    configure(args)
    upgrade_pip()
    owner = WorkspaceService(auth_token, args)
    # The container listens on every interface of its own network namespace so the published host port reaches it.
    server = HealthHTTPServer(("0.0.0.0", args.health_port), owner, args.request_read_watchdog_seconds)
    owner.start(f"0.0.0.0:{args.port}")
    # The signal reader runs for the server's life; the process ends with the main thread once the server has drained.
    threading_Thread(target=FIRST_PROCESS.serve, name="workspace-signals", daemon=True).start()
    try:
        server.timeout = 0.25
        while not FIRST_PROCESS.stopped.is_set():
            server.handle_request()
            owner.health.sample()
        LOGGER.info(
            "workspace_shutdown requested signal=%s; draining accepted requests",
            FIRST_PROCESS.stop_signal,
        )
    finally:
        try:
            owner.close()
        finally:
            server.server_close()
    LOGGER.info("workspace_shutdown completed accepted requests drained")
    return False


if __name__ == "__main__":
    main(sys_argv[1:])

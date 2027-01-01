# Copyright 2025-2026 Thought Pattern AI, LLC
# SPDX-License-Identifier: Apache-2.0

"""Read-only Git working-tree digest and diff helpers inside the isolated sandbox container."""

from hashlib import sha256
from json import dumps as json_dumps
from os import environ, listdir, readlink, scandir
from pathlib import Path
from signal import Signals
from subprocess import run as subprocess_run


def revalidate_directory(directory: Path) -> bool:
    """List one directory's entries so bind-mount VFS caches revalidate replaced child dentries."""
    try:
        listdir(directory)
    except OSError:
        return False
    return True


def touch_directory_tree(root: Path) -> bool:
    """Walk `root` without following symlinks so bind-mount VFS caches revalidate nested ref dentries."""
    pending = [root]
    visited = False
    while pending:
        current = pending.pop()
        try:
            with scandir(current) as entries:
                visited = True
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
        except OSError:
            continue
    return visited


def git_metadata_dirs(repo_dir: Path) -> list:
    """Resolve active Git metadata directories for `repo_dir` (including submodule `gitdir:` and worktree `commondir`)."""
    try:
        resolved = repo_dir.resolve()
    except OSError:
        return []
    directories = []
    for candidate in (resolved, *resolved.parents):
        marker = candidate / ".git"
        try:
            if marker.is_dir():
                directories.append(marker)
                break
            if marker.is_file():
                lines = marker.read_text(encoding="utf-8", errors="replace").splitlines()
                first = lines[0].strip() if lines else ""
                if first.startswith("gitdir:"):
                    raw_target = first[len("gitdir:") :].strip()
                    if raw_target:
                        target = Path(raw_target)
                        resolved_target = target if target.is_absolute() else (candidate / target).resolve()
                        if resolved_target.is_dir():
                            directories.append(resolved_target)
                break
        except OSError:
            break
    if directories:
        git_dir = directories[0]
        commondir_file = git_dir / "commondir"
        try:
            if commondir_file.is_file():
                raw_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
                if raw_common:
                    common_path = Path(raw_common)
                    resolved_common = common_path if common_path.is_absolute() else (git_dir / common_path).resolve()
                    if resolved_common != git_dir and resolved_common.is_dir():
                        directories.append(resolved_common)
        except OSError:
            return directories
    return directories


def revalidate_git_metadata(repo_dir: Path) -> bool:
    """Revalidate `.git` metadata directories for `repo_dir` before running Git inside a bind-mounted container."""
    revalidate_directory(repo_dir)
    revalidated = False
    for git_dir in git_metadata_dirs(repo_dir):
        if not revalidate_directory(git_dir):
            continue
        revalidated = True
        refs_dir = git_dir / "refs"
        if refs_dir.is_dir():
            touch_directory_tree(refs_dir)
        objects_dir = git_dir / "objects"
        if objects_dir.is_dir():
            revalidate_directory(objects_dir)
            pack_dir = objects_dir / "pack"
            if pack_dir.is_dir():
                revalidate_directory(pack_dir)
    return revalidated


def run_repo_git(repo_dir: Path, args: list) -> tuple:
    """Run a local read-only `git` command in `repo_dir` without interactive prompts or optional index locks."""
    revalidate_git_metadata(repo_dir)
    env = dict(environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C.UTF-8"
    completed = subprocess_run(
        ["git", "-C", str(repo_dir), *args],
        env=env,
        capture_output=True,
        check=False,
    )
    diagnostic = completed.stderr.decode("utf-8", errors="replace").strip()
    if completed.returncode and not diagnostic:
        diagnostic = (
            f"terminated by {Signals(-completed.returncode).name}"
            if completed.returncode < 0
            else f"exit status {completed.returncode}"
        )
    result = (int(completed.returncode), completed.stdout, diagnostic)
    return result


def compute_sandbox_working_tree_digest(repo_dir: Path) -> dict:
    """Compute the exact `HEAD` SHA and deterministic SHA-256 digest of all tracked and untracked files in `repo_dir`."""
    resolved = repo_dir.resolve()
    if not (resolved / ".git").exists():
        raise ValueError(f"Directory is not a Git clone: {resolved}")
    head_code, head_bytes, head_err = run_repo_git(resolved, ["rev-parse", "--verify", "HEAD"])
    if head_code != 0:
        raise ValueError(f"git rev-parse HEAD failed: {head_err}")
    head_sha = head_bytes.decode("utf-8", errors="replace").strip()

    ls_code, ls_bytes, ls_err = run_repo_git(resolved, ["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    if ls_code != 0:
        raise ValueError(f"git ls-files failed: {ls_err}")
    rel_paths = sorted({chunk.decode("utf-8", errors="surrogateescape") for chunk in ls_bytes.split(b"\x00") if chunk})
    entries = []
    for rel_text in rel_paths:
        candidate = resolved / rel_text
        if candidate.is_symlink():
            target_text = readlink(candidate)
            digest_hex = sha256(target_text.encode("utf-8", errors="surrogateescape")).hexdigest()
            entries.append({"path": rel_text, "kind": "symlink", "mode": "120000", "sha256": digest_hex})
        elif candidate.is_file():
            stat_result = candidate.stat()
            mode = "100755" if (stat_result.st_mode & 0o111) else "100644"
            digest_hex = sha256(candidate.read_bytes()).hexdigest()
            entries.append({"path": rel_text, "kind": "file", "mode": mode, "sha256": digest_hex})
        elif candidate.is_dir() and (candidate / ".git").exists():
            sub_code, sub_out, _ = run_repo_git(candidate, ["rev-parse", "--verify", "HEAD"])
            sub_head = sub_out.decode("utf-8", errors="replace").strip() if sub_code == 0 else ""
            entries.append({"path": rel_text, "kind": "gitlink", "mode": "160000", "sha256": sub_head})

    st_code, st_bytes, st_err = run_repo_git(resolved, ["--no-optional-locks", "status", "--porcelain=v1", "-uall"])
    if st_code != 0:
        raise ValueError(f"git status failed: {st_err}")
    status_lines = [line for line in st_bytes.decode("utf-8", errors="replace").splitlines() if line.strip()]
    canonical = json_dumps({"head_sha": head_sha, "entries": entries}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    tree_digest = sha256(canonical).hexdigest()
    summary = {
        "head_sha": head_sha,
        "tree_digest": tree_digest,
        "entry_count": len(entries),
        "entries": entries,
        "clean": len(status_lines) == 0,
        "status_lines": status_lines,
    }
    return summary


def uncommitted_and_untracked_diff(repo_dir: Path) -> dict:
    """Return tracked diff against `HEAD` plus untracked non-ignored file previews and digests for Regulator review."""
    resolved = repo_dir.resolve()
    code, diff_bytes, err = run_repo_git(resolved, ["diff", "HEAD"])
    if code != 0:
        code, diff_bytes, err = run_repo_git(resolved, ["diff"])
        if code != 0:
            raise ValueError(f"git diff failed: {err}")
    diff_text = diff_bytes.decode("utf-8", errors="replace")
    untracked_code, untracked_bytes, untracked_err = run_repo_git(resolved, ["ls-files", "-z", "--others", "--exclude-standard"])
    if untracked_code != 0:
        raise ValueError(f"git ls-files failed: {untracked_err}")
    untracked_files = []
    rel_paths = sorted({chunk.decode("utf-8", errors="surrogateescape") for chunk in untracked_bytes.split(b"\x00") if chunk})
    for rel_text in rel_paths:
        candidate = resolved / rel_text
        if candidate.is_symlink():
            target = readlink(candidate)
            untracked_files.append({"path": rel_text, "kind": "symlink", "content": target})
        elif candidate.is_file():
            raw = candidate.read_bytes()
            preview = raw.decode("utf-8", errors="replace")
            untracked_files.append(
                {
                    "path": rel_text,
                    "kind": "file",
                    "size": len(raw),
                    "sha256": sha256(raw).hexdigest(),
                    "content": preview,
                }
            )
    combined = {"diff": diff_text, "untracked_files": untracked_files}
    return combined

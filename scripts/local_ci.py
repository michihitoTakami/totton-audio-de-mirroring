"""Local CI: run the merge checks on a clean checkout of one commit.

This repository cannot use hosted CI, so the checks run on the developer
machine. Unlike a plain pre-push hook, they run against a pristine checkout of
the pushed commit (no uncommitted or untracked files) and the outcome is
reported to GitHub as the ``local-ci`` commit status, which the ``main``
ruleset requires before a pull request can merge.

Usage:
    uv run --frozen --extra dev python scripts/local_ci.py run [--sha REF]
    uv run --frozen --extra dev python scripts/local_ci.py publish [--sha REF]
    uv run --frozen --extra dev python scripts/local_ci.py hook  # pre-push
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

STATUS_CONTEXT = "local-ci"
COVERAGE_FLOOR_PERCENT = 80
PUBLISH_WAIT_SECONDS = 180.0
PUBLISH_RETRY_SECONDS = 5.0
STATE_SUCCESS = "success"
STATE_FAILURE = "failure"
# The pushed commit reaches GitHub only after the pre-push hook returns, so
# the status API answers 422 until then.
_COMMIT_NOT_ON_REMOTE_MARKERS = ("HTTP 422", "No commit found")
_ENV_KEYS_TO_DROP = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_PREFIX",
    "VIRTUAL_ENV",
    "UV_PROJECT_ENVIRONMENT",
)
_UV_RUN = ("uv", "run", "--frozen", "--extra", "dev")
_CMAKE = os.environ.get("CMAKE_BIN", "/usr/bin/cmake")
_CTEST = os.environ.get("CTEST_BIN", "/usr/bin/ctest")
_SOURCES = ("src", "tests", "scripts")

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class Check:
    """One named command of the CI sequence."""

    name: str
    command: tuple[str, ...]


@dataclass(frozen=True)
class CiResult:
    """Outcome of the CI sequence for one commit."""

    sha: str
    state: str
    description: str


CHECKS: tuple[Check, ...] = (
    Check("sync", ("uv", "sync", "--frozen", "--extra", "dev")),
    Check("ruff-format", (*_UV_RUN, "ruff", "format", "--check", *_SOURCES)),
    Check("ruff-check", (*_UV_RUN, "ruff", "check", *_SOURCES)),
    Check("mypy", (*_UV_RUN, "mypy", "src")),
    Check(
        "pytest",
        (
            *_UV_RUN,
            "pytest",
            "-m",
            "not slow and not gpu",
            "-p",
            "no:cacheprovider",
            "--cov=totton_audio_de_mirroring",
            f"--cov-fail-under={COVERAGE_FLOOR_PERCENT}",
        ),
    ),
    Check(
        "cpp-configure",
        (_CMAKE, "-S", "cpp", "-B", "cpp/build", "-DCMAKE_BUILD_TYPE=Release"),
    ),
    Check("cpp-build", (_CMAKE, "--build", "cpp/build", "--parallel")),
    Check("cpp-test", (_CTEST, "--test-dir", "cpp/build", "--output-on-failure")),
)


def clean_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment that is safe for another checkout.

    Args:
        environ: Source environment. Defaults to ``os.environ``.

    Returns:
        A new mapping without the variables that would redirect git or uv to
        the checkout the hook was started from.
    """
    source = os.environ if environ is None else environ
    return {key: value for key, value in source.items() if key not in _ENV_KEYS_TO_DROP}


def _git(*args: str, cwd: Path | None = None) -> str:
    """Run git and return its stripped stdout.

    Raises:
        RuntimeError: If git exits with a non-zero status.
    """
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def resolve_sha(ref: str, cwd: Path | None = None) -> str:
    """Resolve a ref to the full SHA of the commit it names.

    Raises:
        ValueError: If the ref is empty or does not name a commit.
    """
    if not ref or ref.startswith("-"):
        raise ValueError(f"Invalid git ref: {ref!r}")
    try:
        return _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", cwd=cwd)
    except RuntimeError as error:
        raise ValueError(f"Not a commit: {ref!r}") from error


def common_git_dir(cwd: Path | None = None) -> Path:
    """Return the git directory shared by every worktree of this repository."""
    return Path(
        _git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd)
    )


def results_dir(git_dir: Path) -> Path:
    """Return the directory holding one result file per checked commit."""
    return git_dir / "local-ci" / "results"


def default_checkout_dir(git_dir: Path) -> Path:
    """Return the persistent CI checkout location for this repository.

    The checkout lives outside the repository so that tools which skip
    ``.git`` directories still see its files, and it is reused between runs so
    the virtual environment stays warm.
    """
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache_home / "local-ci" / git_dir.parent.name / "checkout"


def prepare_checkout(sha: str, checkout: Path, repo: Path | None = None) -> None:
    """Make ``checkout`` contain exactly the tracked files of ``sha``.

    Everything untracked is removed except the virtual environment, which
    ``uv sync --frozen`` brings back in line with the lock file.

    Raises:
        RuntimeError: If git cannot create or reset the checkout.
    """
    if (checkout / ".git").exists():
        _git("checkout", "--detach", "--force", sha, cwd=checkout)
    else:
        checkout.parent.mkdir(parents=True, exist_ok=True)
        _git("worktree", "prune", cwd=repo)
        _git("worktree", "add", "--detach", str(checkout), sha, cwd=repo)
    _git("clean", "-fdx", "-e", ".venv", cwd=checkout)


def run_checks(checks: Sequence[Check], cwd: Path) -> tuple[str, str]:
    """Run the checks in order and stop at the first failure.

    Args:
        checks: Commands to run.
        cwd: Directory the commands run in.

    Returns:
        ``(state, description)`` suitable for a commit status.
    """
    started = time.monotonic()
    env = clean_env()
    for check in checks:
        print(f"\n[local-ci] {check.name}: {' '.join(check.command)}", flush=True)
        try:
            returncode = subprocess.run(check.command, cwd=cwd, env=env).returncode
        except OSError as error:
            print(f"[local-ci] cannot start {check.command[0]}: {error}", flush=True)
            returncode = 1
        if returncode != 0:
            return STATE_FAILURE, f"{check.name} failed"
    elapsed = round(time.monotonic() - started)
    return STATE_SUCCESS, f"{len(checks)} checks passed in {elapsed}s"


def save_result(result: CiResult, directory: Path) -> Path:
    """Write the result for one commit and return the file path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{result.sha}.json"
    path.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
    return path


def load_result(sha: str, directory: Path) -> CiResult | None:
    """Read the stored result for one commit, or ``None`` if there is none.

    Raises:
        RuntimeError: If the stored file is unreadable or malformed.
    """
    path = directory / f"{sha}.json"
    if not path.exists():
        return None
    try:
        return CiResult(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as error:
        raise RuntimeError(f"Corrupt local-ci result {path}: {error}") from error


def run_ci(ref: str, checkout: Path | None = None) -> CiResult:
    """Check one commit on a clean checkout and store the result.

    Args:
        ref: Commit to check.
        checkout: CI checkout directory. Defaults to the per-repository cache.

    Returns:
        The stored result.
    """
    sha = resolve_sha(ref)
    git_dir = common_git_dir()
    target = default_checkout_dir(git_dir) if checkout is None else checkout
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_checkout(sha, target)
        state, description = run_checks(CHECKS, target)
    result = CiResult(sha=sha, state=state, description=description)
    save_result(result, results_dir(git_dir))
    print(f"\n[local-ci] {sha[:10]}: {state} ({description})", flush=True)
    return result


def _gh(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run the GitHub CLI and capture its output."""
    return subprocess.run(
        command, env=clean_env(), capture_output=True, text=True, check=False
    )


def post_status(
    result: CiResult,
    wait_seconds: float = 0.0,
    runner: Runner = _gh,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Report a result to GitHub as the ``local-ci`` commit status.

    Args:
        result: Result to report.
        wait_seconds: How long to keep retrying while GitHub does not know the
            commit yet (it arrives only after the push completes).
        runner: Command runner, replaceable in tests.
        sleep: Sleep function, replaceable in tests.

    Raises:
        RuntimeError: If GitHub rejects the status or the wait runs out.
    """
    command = (
        "gh",
        "api",
        "--method",
        "POST",
        f"repos/{{owner}}/{{repo}}/statuses/{result.sha}",
        "-f",
        f"state={result.state}",
        "-f",
        f"context={STATUS_CONTEXT}",
        "-f",
        f"description={result.description}",
    )
    remaining = wait_seconds
    while True:
        completed = runner(command)
        if completed.returncode == 0:
            return
        output = f"{completed.stdout}{completed.stderr}"
        pending = any(marker in output for marker in _COMMIT_NOT_ON_REMOTE_MARKERS)
        if not pending or remaining <= 0:
            raise RuntimeError(f"Could not post {STATUS_CONTEXT}: {output.strip()}")
        sleep(PUBLISH_RETRY_SECONDS)
        remaining -= PUBLISH_RETRY_SECONDS


def publish(ref: str, wait_seconds: float) -> CiResult:
    """Post the stored result of one commit, running the checks if needed."""
    sha = resolve_sha(ref)
    result = load_result(sha, results_dir(common_git_dir())) or run_ci(sha)
    post_status(result, wait_seconds=wait_seconds)
    print(f"[local-ci] posted {result.state} for {sha[:10]}", flush=True)
    return result


def _publish_in_background(sha: str, log_path: Path) -> None:
    """Start a detached process that posts the status once the push lands."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "publish",
        "--sha",
        sha,
        "--wait",
        str(PUBLISH_WAIT_SECONDS),
    ]
    with log_path.open("a", encoding="utf-8") as log:
        subprocess.Popen(
            command,
            env=clean_env(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def run_hook() -> int:
    """Pre-push entry point: check the pushed commit, then report it.

    Returns:
        Process exit code; non-zero blocks the push.
    """
    sha = resolve_sha(os.environ.get("PRE_COMMIT_TO_REF") or "HEAD")
    git_dir = common_git_dir()
    result = load_result(sha, results_dir(git_dir))
    if result is None or result.state != STATE_SUCCESS:
        result = run_ci(sha)
    else:
        print(f"[local-ci] {sha[:10]} already passed: {result.description}")
    if result.state != STATE_SUCCESS:
        return 1
    log_path = git_dir / "local-ci" / "publish.log"
    _publish_in_background(sha, log_path)
    print(f"[local-ci] status will be posted after the push (log: {log_path})")
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="check one commit")
    run_parser.add_argument("--sha", default="HEAD", help="commit to check")
    publish_parser = commands.add_parser("publish", help="post the commit status")
    publish_parser.add_argument("--sha", default="HEAD", help="commit to report")
    publish_parser.add_argument(
        "--wait",
        type=float,
        default=0.0,
        help="seconds to wait for the commit to reach GitHub",
    )
    commands.add_parser("hook", help="pre-push hook entry point")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = _parse_args(argv)
    try:
        if args.command == "hook":
            return run_hook()
        if args.command == "publish":
            result = publish(args.sha, args.wait)
        else:
            result = run_ci(args.sha)
    except (RuntimeError, ValueError) as error:
        print(f"[local-ci] error: {error}", file=sys.stderr)
        return 2
    return 0 if result.state == STATE_SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())

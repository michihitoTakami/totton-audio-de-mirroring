"""Tests for the local CI runner."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from scripts.local_ci import (
    STATE_FAILURE,
    STATE_SUCCESS,
    Check,
    CiResult,
    clean_env,
    load_result,
    post_status,
    prepare_checkout,
    resolve_sha,
    run_checks,
    save_result,
)

_GIT_IDENTITY = ("-c", "user.name=ci", "-c", "user.email=ci@example.invalid")


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *_GIT_IDENTITY, *args],
        cwd=repo,
        env=clean_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a repository with two commits of one tracked file."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "--quiet")
    for content in ("first", "second"):
        (path / "tracked.txt").write_text(content, encoding="utf-8")
        _git(path, "add", "tracked.txt")
        _git(path, "commit", "--quiet", "--no-verify", "-m", content)
    return path


def _python(code: str) -> tuple[str, ...]:
    return (sys.executable, "-c", code)


def _completed(returncode: int, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stderr=stderr)


def test_clean_env_drops_checkout_specific_variables() -> None:
    environ = {"GIT_DIR": "/a/.git", "VIRTUAL_ENV": "/a/.venv", "PATH": "/bin"}

    assert clean_env(environ) == {"PATH": "/bin"}


def test_clean_env_does_not_mutate_input() -> None:
    environ = {"GIT_DIR": "/a/.git", "PATH": "/bin"}

    clean_env(environ)

    assert environ == {"GIT_DIR": "/a/.git", "PATH": "/bin"}


def test_run_checks_reports_success(tmp_path: Path) -> None:
    checks = [Check("one", _python("")), Check("two", _python(""))]

    state, description = run_checks(checks, tmp_path)

    assert state == STATE_SUCCESS
    assert description.startswith("2 checks passed")


def test_run_checks_stops_at_first_failure(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    checks = [
        Check("broken", _python("raise SystemExit(3)")),
        Check("later", _python(f"open({str(marker)!r}, 'w')")),
    ]

    state, description = run_checks(checks, tmp_path)

    assert (state, description) == (STATE_FAILURE, "broken failed")
    assert not marker.exists()


def test_run_checks_treats_missing_tool_as_failure(tmp_path: Path) -> None:
    checks = [Check("ghost", ("local-ci-no-such-tool",))]

    assert run_checks(checks, tmp_path) == (STATE_FAILURE, "ghost failed")


def test_result_round_trip(tmp_path: Path) -> None:
    result = CiResult(sha="a" * 40, state=STATE_SUCCESS, description="ok")

    save_result(result, tmp_path / "results")

    assert load_result("a" * 40, tmp_path / "results") == result


def test_load_result_returns_none_when_unchecked(tmp_path: Path) -> None:
    assert load_result("b" * 40, tmp_path) is None


def test_load_result_rejects_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / f"{'c' * 40}.json").write_text("{", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Corrupt local-ci result"):
        load_result("c" * 40, tmp_path)


def test_resolve_sha_returns_full_commit_sha(repo: Path) -> None:
    assert resolve_sha("HEAD", cwd=repo) == _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("ref", ["", "--upload-pack=x", "no-such-ref"])
def test_resolve_sha_rejects_invalid_ref(repo: Path, ref: str) -> None:
    with pytest.raises(ValueError, match="git ref|Not a commit"):
        resolve_sha(ref, cwd=repo)


def test_prepare_checkout_ignores_uncommitted_work(repo: Path, tmp_path: Path) -> None:
    (repo / "tracked.txt").write_text("dirty", encoding="utf-8")
    (repo / "untracked.txt").write_text("local only", encoding="utf-8")
    checkout = tmp_path / "ci" / "checkout"

    prepare_checkout(resolve_sha("HEAD", cwd=repo), checkout, repo=repo)

    assert (checkout / "tracked.txt").read_text(encoding="utf-8") == "second"
    assert not (checkout / "untracked.txt").exists()


def test_prepare_checkout_resets_reused_checkout(repo: Path, tmp_path: Path) -> None:
    checkout = tmp_path / "ci" / "checkout"
    prepare_checkout(resolve_sha("HEAD", cwd=repo), checkout, repo=repo)
    (checkout / "stale.txt").write_text("left over", encoding="utf-8")
    (checkout / ".venv").mkdir()

    prepare_checkout(resolve_sha("HEAD~1", cwd=repo), checkout, repo=repo)

    assert (checkout / "tracked.txt").read_text(encoding="utf-8") == "first"
    assert not (checkout / "stale.txt").exists()
    assert (checkout / ".venv").is_dir()


def test_post_status_sends_state_and_context() -> None:
    calls: list[Sequence[str]] = []

    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return _completed(0)

    post_status(CiResult("d" * 40, STATE_SUCCESS, "ok"), runner=runner)

    assert f"repos/{{owner}}/{{repo}}/statuses/{'d' * 40}" in calls[0]
    assert "state=success" in calls[0]
    assert "context=local-ci" in calls[0]


def test_post_status_retries_until_commit_reaches_remote() -> None:
    responses = [_completed(1, "gh: No commit found for SHA (HTTP 422)"), _completed(0)]
    naps: list[float] = []

    post_status(
        CiResult("e" * 40, STATE_SUCCESS, "ok"),
        wait_seconds=30.0,
        runner=lambda _command: responses.pop(0),
        sleep=naps.append,
    )

    assert responses == []
    assert len(naps) == 1


def test_post_status_gives_up_when_wait_runs_out() -> None:
    with pytest.raises(RuntimeError, match="Could not post local-ci"):
        post_status(
            CiResult("f" * 40, STATE_SUCCESS, "ok"),
            wait_seconds=0.0,
            runner=lambda _command: _completed(1, "No commit found for SHA"),
        )


def test_post_status_does_not_retry_other_errors() -> None:
    naps: list[float] = []

    with pytest.raises(RuntimeError, match="HTTP 401"):
        post_status(
            CiResult("f" * 40, STATE_SUCCESS, "ok"),
            wait_seconds=30.0,
            runner=lambda _command: _completed(1, "gh: Bad credentials (HTTP 401)"),
            sleep=naps.append,
        )

    assert naps == []

import io
import sys

import pytest

from src.simulations.logging_utils import tee_stdout_to_file


def test_tee_stdout_to_file_mirrors_console_and_file(tmp_path, monkeypatch) -> None:
    """Verify text written to stdout inside the context reaches both console and file."""
    console = io.StringIO()
    monkeypatch.setattr(sys, "stdout", console)
    log_path = tmp_path / "run.log"

    with tee_stdout_to_file(log_path) as returned_path:
        print("hello world")

    assert returned_path == log_path
    assert console.getvalue() == "hello world\n"
    assert log_path.read_text(encoding="utf-8") == "hello world\n"


def test_tee_stdout_to_file_restores_original_stdout_after_use(tmp_path, monkeypatch) -> None:
    """Verify stdout is restored to its prior stream once the context exits."""
    console = io.StringIO()
    monkeypatch.setattr(sys, "stdout", console)

    with tee_stdout_to_file(tmp_path / "run.log"):
        pass

    assert sys.stdout is console


def test_tee_stdout_to_file_restores_stdout_even_if_the_body_raises(tmp_path, monkeypatch) -> None:
    """Verify stdout restoration happens even when the wrapped block raises."""
    console = io.StringIO()
    monkeypatch.setattr(sys, "stdout", console)

    with pytest.raises(RuntimeError):
        with tee_stdout_to_file(tmp_path / "run.log"):
            raise RuntimeError("boom")

    assert sys.stdout is console


def test_tee_stdout_to_file_creates_missing_parent_directories(tmp_path) -> None:
    """Verify nested parent directories are created for the log file."""
    log_path = tmp_path / "nested" / "dir" / "run.log"

    with tee_stdout_to_file(log_path):
        print("nested log")

    assert log_path.exists()
    assert "nested log" in log_path.read_text(encoding="utf-8")

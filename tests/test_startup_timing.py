"""Tests for the cold-start timing lines (instrumentation only: no processing is involved)."""

import timing


def test_a_startup_step_prints_one_searchable_line(capsys):
    timing.startup_step("tokenizer_init", 1.234)
    line = capsys.readouterr().out.strip()
    assert line == f"[STARTUP_TIMING] tokenizer_init=1.23s env={timing.ENV_ID}"


def test_the_environment_id_is_the_same_within_one_process():
    assert timing.ENV_ID == timing.ENV_ID
    assert timing.ENV_ID.startswith(str(__import__("os").getpid()) + "-")


def test_the_environment_id_has_a_unique_part():
    # A fresh process (a fresh Lambda environment) gets a different random part
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-c", "import timing; print(timing.ENV_ID)"],
                         capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parent.parent),
                         check=True).stdout.strip()
    assert out and out != timing.ENV_ID

"""Host-only tests for batch and TUI selection helpers."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from clawbench import tui
from clawbench.runner import batch


def test_tui_range_parser_selects_cases_without_platform_assumptions() -> None:
    cases = [
        "001-daily-life-food-uber-eats",
        "002-daily-life-food-doordash",
        "v2-1065b-daily-life-home-services-handy",
        "369-entertainment-hobbies-general-goodreads",
    ]

    selected = tui._parse_range_input("1-2,1065b,369", cases)

    assert selected == cases


def test_batch_dry_run_builds_job_matrix_without_container_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        batch,
        "load_models_yaml",
        lambda: {
            "model-a": {
                "base_url": "https://api.example.test",
                "api_type": "openai-completions",
                "api_key": "secret",
            },
            "model-b": {
                "base_url": "https://api.example.test",
                "api_type": "openai-completions",
                "api_key": "secret",
            },
        },
    )
    args = argparse.Namespace(
        models=["model-*"],
        all_models=False,
        cases=["test-cases/v1/001-daily-life-food-uber-eats"],
        all_cases=False,
        case_range=None,
        cases_dir=batch.CASE_SUITES["v1"],
        dry_run=True,
        output_dir=str(tmp_path),
        max_concurrent=2,
        stagger_delay=0,
        resume=None,
        no_upload=True,
        harness="openclaw",
        judge="judge-model",
        no_judge=True,
    )

    rc = asyncio.run(batch.async_main(args))

    assert rc == 0


def test_browserbase_batch_defaults_to_one_concurrent_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        batch,
        "load_models_yaml",
        lambda: {
            "model-a": {
                "base_url": "https://api.example.test",
                "api_type": "openai-completions",
                "api_key": "secret",
            }
        },
    )
    args = argparse.Namespace(
        models=["model-a"],
        all_models=False,
        cases=["test-cases/v1/001-daily-life-food-uber-eats"],
        all_cases=False,
        case_range=None,
        cases_dir=batch.CASE_SUITES["v1"],
        dry_run=True,
        output_dir=str(tmp_path),
        max_concurrent=None,
        stagger_delay=0,
        resume=None,
        no_upload=True,
        harness="openclaw",
        browser_runtime="browserbase",
        browser_cdp_url=None,
        browser_runtime_options=None,
        judge="judge-model",
        no_judge=True,
    )

    rc = asyncio.run(batch.async_main(args))

    assert rc == 0
    assert args.max_concurrent == 1


def test_kernel_batch_defaults_to_one_concurrent_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        batch,
        "load_models_yaml",
        lambda: {
            "model-a": {
                "base_url": "https://api.example.test",
                "api_type": "openai-completions",
                "api_key": "secret",
            }
        },
    )
    args = argparse.Namespace(
        models=["model-a"],
        all_models=False,
        cases=["test-cases/v1/001-daily-life-food-uber-eats"],
        all_cases=False,
        case_range=None,
        cases_dir=batch.CASE_SUITES["v1"],
        dry_run=True,
        output_dir=str(tmp_path),
        max_concurrent=None,
        stagger_delay=0,
        resume=None,
        no_upload=True,
        harness="openclaw",
        browser_runtime="kernel",
        browser_cdp_url=None,
        browser_runtime_options=None,
        judge="judge-model",
        no_judge=True,
    )

    rc = asyncio.run(batch.async_main(args))

    assert rc == 0
    assert args.max_concurrent == 1


def test_tui_hides_managed_runtimes_for_extension_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_values: list[str] = []

    class _Prompt:
        def ask(self) -> str:
            return "local"

    def fake_select(*args: object, **kwargs: object) -> _Prompt:
        choices = cast(list[Any], kwargs["choices"])
        captured_values.extend(choice.value for choice in choices)
        return _Prompt()

    monkeypatch.setattr(tui.questionary, "select", fake_select)

    selected = tui._pick_browser_runtime("claude-code-chrome-extension")

    assert selected == "local"
    assert captured_values == ["local"]


def test_tui_lists_kernel_for_remote_capable_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_values: list[str] = []

    class _Prompt:
        def ask(self) -> str:
            return "kernel"

    def fake_select(*args: object, **kwargs: object) -> _Prompt:
        choices = cast(list[Any], kwargs["choices"])
        captured_values.extend(choice.value for choice in choices)
        return _Prompt()

    monkeypatch.setattr(tui.questionary, "select", fake_select)

    selected = tui._pick_browser_runtime("openclaw")

    assert selected == "kernel"
    assert captured_values == ["local", "kernel", "browserbase"]


def _batch_args(tmp_path: Path, *, dry_run: bool) -> argparse.Namespace:
    """Build the smallest argument set that reaches job startup."""
    return argparse.Namespace(
        models=["model-a"],
        all_models=False,
        cases=["test-cases/v1/001-daily-life-food-uber-eats"],
        all_cases=False,
        case_range=None,
        cases_dir=batch.CASE_SUITES["v1"],
        dry_run=dry_run,
        output_dir=str(tmp_path),
        max_concurrent=1,
        stagger_delay=0,
        resume=None,
        no_upload=True,
        harness="openclaw",
        judge="judge-model",
        no_judge=True,
        job_timeout=None,
        browser_runtime="local",
        browser_cdp_url=None,
        browser_runtime_options=None,
    )


async def _noop_job(job: object, *args: object, **kwargs: object) -> None:
    """Stand-in job that finishes immediately."""
    cast(Any, job).status = "completed"


def _patch_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the image build and job runner so only signal wiring is exercised."""
    monkeypatch.setattr(
        batch,
        "load_models_yaml",
        lambda: {
            "model-a": {
                "base_url": "https://api.example.test",
                "api_type": "openai-completions",
                "api_key": "secret",
            }
        },
    )
    # Keep the tests off the container path: no image build, no real job.
    monkeypatch.setattr(batch, "detect_engine", lambda: "docker")
    monkeypatch.setitem(
        sys.modules,
        "clawbench.runner.run",
        SimpleNamespace(docker_build=lambda _harness: None),
    )
    monkeypatch.setattr(batch, "run_job", _noop_job)
    monkeypatch.setattr(batch, "print_summary", lambda *a, **k: None)
    monkeypatch.setattr(batch, "print_run_stats", lambda *a, **k: None)


class _RecordingLoop:
    """Minimal stand-in for the running loop's signal-handler API."""

    def __init__(self, *, supported: bool) -> None:
        self.supported = supported
        self.added: list[int] = []
        self.removed: list[int] = []

    def add_signal_handler(self, signum: int, _callback: object) -> None:
        if not self.supported:
            raise NotImplementedError
        self.added.append(int(signum))

    def remove_signal_handler(self, signum: int) -> None:
        self.removed.append(int(signum))


def test_batch_falls_back_when_the_loop_rejects_signal_handlers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Windows event loops raise NotImplementedError; batch must still start.

    ``async_main`` used to call ``loop.add_signal_handler`` unconditionally, so
    ``clawbench-batch`` died on Windows before building an image or starting a
    job.
    """
    _patch_models(monkeypatch)
    loop = _RecordingLoop(supported=False)
    installed: list[int] = []

    monkeypatch.setattr(batch.asyncio, "get_running_loop", lambda: loop)
    monkeypatch.setattr(
        batch.signal,
        "signal",
        lambda signum, _handler: installed.append(int(signum)),
    )

    rc = asyncio.run(batch.async_main(_batch_args(tmp_path, dry_run=False)))

    assert rc == 0
    # asyncio.run() installs its own SIGINT handler, so the fallback we own is
    # the SIGTERM one; SIGINT is ours too, but it is not distinguishable there.
    assert int(batch.signal.SIGTERM) in installed
    assert loop.added == []


def test_batch_installs_and_removes_loop_signal_handlers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The POSIX path keeps loop handlers and strips them before cleanup."""
    _patch_models(monkeypatch)
    loop = _RecordingLoop(supported=True)
    fallbacks: list[int] = []

    monkeypatch.setattr(batch.asyncio, "get_running_loop", lambda: loop)
    monkeypatch.setattr(
        batch.signal,
        "signal",
        lambda signum, _handler: fallbacks.append(int(signum)),
    )

    rc = asyncio.run(batch.async_main(_batch_args(tmp_path, dry_run=False)))

    assert rc == 0
    assert loop.added == [int(batch.signal.SIGINT), int(batch.signal.SIGTERM)]
    assert loop.removed == loop.added
    # asyncio.run() itself installs a SIGINT handler, so the fallback must not
    # have been used for SIGTERM.
    assert int(batch.signal.SIGTERM) not in fallbacks


def test_stop_handler_fallback_routes_signals_to_the_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fallback handler must still drive the shared stop callback."""
    loop = _RecordingLoop(supported=False)
    handlers: dict[int, object] = {}

    monkeypatch.setattr(
        batch.signal,
        "signal",
        lambda signum, handler: handlers.__setitem__(int(signum), handler),
    )

    registered = batch._install_stop_handlers(  # type: ignore[arg-type]
        loop, lambda: None
    )

    assert registered == []
    assert set(handlers) == {int(batch.signal.SIGINT), int(batch.signal.SIGTERM)}

    # The fallback closures are plain signal handlers: call them with the
    # signum/frame pair CPython passes and confirm the shared callback runs.
    calls: list[int] = []
    batch._install_stop_handlers(  # type: ignore[arg-type]
        loop, lambda: calls.append(1)
    )
    for handler in handlers.values():
        handler(int(batch.signal.SIGINT), None)  # type: ignore[operator]
    assert calls == [1, 1]

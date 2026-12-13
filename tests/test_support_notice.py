"""Tests for the support hint rules."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from sine import support_notice as sn

DAY = 24 * 60 * 60


def test_not_due_without_first_seen() -> None:
    assert not sn.is_due({}, 1000 * DAY)


def test_not_due_before_14_days() -> None:
    assert not sn.is_due({"first_seen": 0}, 13 * DAY)


def test_due_after_14_days() -> None:
    assert sn.is_due({"first_seen": 0}, 14 * DAY)


def test_not_due_within_180_days_of_last_show() -> None:
    assert not sn.is_due({"first_seen": 0, "last_shown": 20 * DAY}, 199 * DAY)


def test_due_again_after_180_days() -> None:
    assert sn.is_due({"first_seen": 0, "last_shown": 20 * DAY}, 200 * DAY)


def test_opt_out_in_state_is_permanent() -> None:
    assert not sn.is_due({"first_seen": 0, "opted_out": True}, 1000 * DAY)


def test_never_shows_when_not_interactive(tmp_path: Path) -> None:
    path = tmp_path / "support-notice.json"
    out = io.StringIO()
    shown = sn.maybe_show_support_hint(
        stream=out, interactive=False, state_path=path, now=100 * DAY
    )
    assert not shown
    assert out.getvalue() == ""
    assert not path.exists()


def test_first_run_records_and_does_not_show(tmp_path: Path) -> None:
    path = tmp_path / "support-notice.json"
    out = io.StringIO()
    assert not sn.maybe_show_support_hint(
        stream=out, interactive=True, state_path=path, now=0
    )
    assert sn.load_state(path)["first_seen"] == 0
    assert out.getvalue() == ""


def test_shows_once_due_then_waits_180_days(tmp_path: Path) -> None:
    path = tmp_path / "support-notice.json"
    sn.maybe_show_support_hint(
        stream=io.StringIO(), interactive=True, state_path=path, now=0
    )

    out = io.StringIO()
    assert sn.maybe_show_support_hint(
        stream=out, interactive=True, state_path=path, now=14 * DAY
    )
    assert "ko-fi.com/ewancroft" in out.getvalue()

    again = io.StringIO()
    assert not sn.maybe_show_support_hint(
        stream=again, interactive=True, state_path=path, now=100 * DAY
    )
    assert again.getvalue() == ""


def test_env_opt_out_suppresses_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "support-notice.json"
    monkeypatch.setenv(sn.OPT_OUT_ENV, "1")
    assert not sn.maybe_show_support_hint(
        stream=io.StringIO(), interactive=True, state_path=path, now=0
    )
    assert not path.exists()


def test_corrupt_state_is_treated_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "support-notice.json"
    path.write_text("not json", encoding="utf-8")
    assert sn.load_state(path) == {}

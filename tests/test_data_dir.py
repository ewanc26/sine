"""The default data folder follows XDG, and the old ~/.ewanc26/sine folder is moved there once."""

from __future__ import annotations

from pathlib import Path

import pytest

from sine.config import DataConfig, default_data_dir


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake = tmp_path / "home"
    fake.mkdir()
    monkeypatch.setenv("HOME", str(fake))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    return fake


def test_the_default_is_the_xdg_state_folder(home: Path) -> None:
    assert default_data_dir() == Path("~/.local/state/ewanc26/sine")
    assert (
        DataConfig().expand().data_dir == home / ".local" / "state" / "ewanc26" / "sine"
    )


def test_xdg_state_home_moves_the_default(
    home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg))
    assert DataConfig().expand().data_dir == xdg / "ewanc26" / "sine"


def test_a_relative_xdg_state_home_is_ignored(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", "state")
    assert (
        DataConfig().expand().data_dir == home / ".local" / "state" / "ewanc26" / "sine"
    )


def test_the_legacy_folder_is_moved_on_first_use(home: Path) -> None:
    legacy = home / ".ewanc26" / "sine" / "history"
    legacy.mkdir(parents=True)
    (legacy / "a.history.json").write_text("{}")

    target = DataConfig().expand().data_dir

    assert (target / "history" / "a.history.json").read_text() == "{}"
    assert not (home / ".ewanc26").exists()


def test_an_existing_new_folder_is_never_overwritten(home: Path) -> None:
    (home / ".ewanc26" / "sine").mkdir(parents=True)
    (home / ".ewanc26" / "sine" / "old.txt").write_text("old")
    new = home / ".local" / "state" / "ewanc26" / "sine"
    new.mkdir(parents=True)

    DataConfig().expand()

    assert (home / ".ewanc26" / "sine" / "old.txt").exists()
    assert not (new / "old.txt").exists()


def test_a_chosen_data_dir_is_not_moved(home: Path, tmp_path: Path) -> None:
    (home / ".ewanc26" / "sine").mkdir(parents=True)
    chosen = tmp_path / "chosen"

    assert DataConfig(data_dir=chosen).expand().data_dir == chosen
    assert (home / ".ewanc26" / "sine").exists()

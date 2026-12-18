"""Python 3.14.x exact-minor gate tests.

Accepts any 3.14 patch. Rejects everything below or above 3.14,
including 3.15 (now uninstalled, so covered by mock only).
"""
import sys

sys.path.insert(0, ".")

import pytest

from lab import cli, installer
from lab.checks import check_python_version


def _fake_version(monkeypatch, version_info):
    monkeypatch.setattr(sys, "version_info", version_info)


@pytest.mark.parametrize("version_info", [(3, 14, 0), (3, 14, 11), (3, 14, 99)])
def test_accepts_3_14_x(version_info, monkeypatch):
    _fake_version(monkeypatch, version_info)
    ok, msg = check_python_version()
    assert ok is True
    assert "3.14" in msg


@pytest.mark.parametrize(
    "version_info",
    [(2, 7, 18), (3, 10, 11), (3, 13, 5), (3, 15, 2), (4, 0, 0)],
)
def test_rejects_non_3_14(version_info, monkeypatch):
    _fake_version(monkeypatch, version_info)
    ok, msg = check_python_version()
    assert ok is False
    found = f"{version_info[0]}.{version_info[1]}.{version_info[2]}"
    assert found in msg
    assert "3.14.x" in msg
    assert "3.14.11" in msg
    assert "python.org" in msg
    assert "py -3.14" in msg


def test_create_venv_rejects_before_touching_existing(tmp_path, monkeypatch):
    _fake_version(monkeypatch, (3, 15, 2))
    os_type = "windows" if sys.platform == "win32" else "linux"
    sep = "\\" if os_type == "windows" else "/"
    venv_dir = tmp_path / f".venvs{sep}prof"
    venv_dir.mkdir(parents=True)
    sentinel = venv_dir / "SENTINEL.txt"
    sentinel.write_text("keep me", encoding="utf-8")

    calls = []
    monkeypatch.setattr(installer.subprocess, "run", lambda *a, **k: calls.append(a))

    with pytest.raises(SystemExit) as exc_info:
        installer.create_venv("prof", tmp_path, os_type)

    assert exc_info.value.code == 1
    assert sentinel.exists()
    assert calls == []


def test_create_venv_accepts_3_14(tmp_path, monkeypatch):
    _fake_version(monkeypatch, (3, 14, 11))
    monkeypatch.setattr(installer, "get_python_launcher", lambda os_type=None: sys.executable)
    calls = []
    monkeypatch.setattr(installer.subprocess, "run", lambda cmd, check=True: calls.append(cmd))

    installer.create_venv("prof", tmp_path)

    assert len(calls) == 1
    assert "-m" in calls[0] and "venv" in calls[0]


def test_cli_rejects_before_dispatch(monkeypatch):
    _fake_version(monkeypatch, (3, 13, 5))
    monkeypatch.setattr(sys, "argv", ["labctl", "check", "openai-langchain-chroma"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1

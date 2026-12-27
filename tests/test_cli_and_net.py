import subprocess
import sys
from pathlib import Path

from oche.__main__ import parse_args
from oche.net import discover_lan_ip, format_dependency_help, format_startup_banner


def test_discover_lan_ip_filters_loopback_and_apipa(monkeypatch):
    import socket

    class DeadSocket:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def connect(self, _addr):
            raise OSError("offline")
        def getsockname(self):
            return ("127.0.0.1", 0)

    monkeypatch.setattr(socket, "socket", DeadSocket)
    monkeypatch.setattr(socket, "gethostname", lambda: "pi")
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_k: [
            (socket.AF_INET, 0, 0, "", ("127.0.1.1", 0)),
            (socket.AF_INET, 0, 0, "", ("169.254.12.34", 0)),
            (socket.AF_INET, 0, 0, "", ("192.168.1.42", 0)),
        ],
    )
    assert discover_lan_ip() == "192.168.1.42"


def test_startup_banner_includes_local_and_lan_urls():
    text = format_startup_banner("0.0.0.0", 5055, "192.168.1.42", demo=True, debug_detection=True)
    assert "http://127.0.0.1:5055" in text
    assert "http://192.168.1.42:5055" in text
    assert "demo" in text.lower()
    assert "debug" in text.lower()


def test_cli_parse_args_flags_host_port_camera_demo_debug():
    args = parse_args(
        ["--host", "127.0.0.1", "--port", "5055", "--demo", "--debug", "--config", "/tmp/c.json", "--state", "/tmp/s.json"]
    )
    assert args.host == "127.0.0.1"
    assert args.port == 5055
    assert args.demo is True
    assert args.debug is True
    assert args.config == "/tmp/c.json"
    assert args.state == "/tmp/s.json"


def test_dependency_check_prints_os_specific_instructions_when_missing():
    win = format_dependency_help(["flask", "cv2"], platform_name="win32")
    assert "pip install -r requirements.txt" in win

    linux = format_dependency_help(["flask", "cv2"], platform_name="linux")
    assert "apt-get" in linux
    assert "pacman" in linux
    assert "dnf" in linux


def test_darts_scorer_launcher_help_runs_cleanly():
    repo = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo / "Darts_scorer.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    assert "--demo" in proc.stdout
    assert "--port" in proc.stdout
    assert "--debug" in proc.stdout

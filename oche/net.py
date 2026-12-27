"""Offline-safe LAN IP discovery, startup banner, and OS-aware dependency tips."""

from __future__ import annotations

import ipaddress
import socket
import sys


def _is_usable_lan_ipv4(addr: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(addr)
    except ipaddress.AddressValueError:
        return False
    return not (ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast)


_RFC1918_NETS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)


def _is_rfc1918(addr: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(addr)
    except ipaddress.AddressValueError:
        return False
    return any(ip in net for net in _RFC1918_NETS)


def discover_lan_ip() -> str | None:
    """Best-effort LAN IPv4 discovery that works offline and avoids loopback/APIPA."""
    for probe_target in (("10.255.255.255", 1), ("8.8.8.8", 80)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(probe_target)
                candidate = sock.getsockname()[0]
                if _is_usable_lan_ipv4(candidate):
                    return candidate
        except OSError:
            continue

    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET)
    except OSError:
        return None

    usable: list[str] = []
    for info in infos:
        addr = info[4][0]
        if _is_usable_lan_ipv4(addr) and addr not in usable:
            usable.append(addr)

    for addr in usable:
        if _is_rfc1918(addr):
            return addr
    return usable[0] if usable else None


def format_dependency_help(missing: list[str], platform_name: str | None = None) -> str:
    """Return friendly, OS-specific instructions when required packages are missing."""
    plat = (platform_name or sys.platform).lower()
    joined = ", ".join(missing)
    lines = [
        f"Missing required Python packages: {joined}",
        "",
    ]
    if plat.startswith("win"):
        lines.extend(
            [
                "Install on Windows 10/11 (PowerShell or Command Prompt):",
                "  py -m venv .venv",
                "  .venv\\Scripts\\activate",
                "  py -m pip install -r requirements.txt",
            ]
        )
    else:
        lines.extend(
            [
                "Install on Linux:",
                "  Debian / Raspberry Pi OS / Ubuntu:",
                "    sudo apt-get update && sudo apt-get install -y python3-flask python3-numpy python3-opencv",
                "  Arch Linux / Manjaro:",
                "    sudo pacman -S python python-flask python-numpy python-opencv",
                "  Fedora:",
                "    sudo dnf install python3-flask python3-numpy python3-opencv",
                "  Or with pip in a virtual environment:",
                "    python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt",
            ]
        )
    return "\n".join(lines)


def format_startup_banner(
    host: str,
    port: int,
    lan_ip: str | None,
    *,
    demo: bool = False,
    debug_detection: bool = False,
) -> str:
    modes: list[str] = []
    if demo:
        modes.append("demo board")
    if debug_detection:
        modes.append("detection debug logging")
    mode_line = f"  Mode:    {', '.join(modes)}" if modes else "  Mode:    live camera"

    lines = [
        "",
        "Oche darts scorer is running",
        mode_line,
        f"  Local:   http://127.0.0.1:{port}",
    ]
    if host in ("0.0.0.0", "::") and lan_ip:
        lines.append(f"  Network: http://{lan_ip}:{port}")
    elif host not in ("127.0.0.1", "localhost"):
        lines.append(f"  Bind:    http://{host}:{port}")
    lines.extend(["  Press Ctrl+C to stop.", ""])
    return "\n".join(lines)

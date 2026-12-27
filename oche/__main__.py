"""CLI entry point for `python -m oche` and the thin `Darts_scorer.py` launcher."""

from __future__ import annotations

import argparse
import atexit
import logging
import signal
import sys
import threading
from pathlib import Path

from werkzeug.serving import make_server

from oche.net import discover_lan_ip, format_startup_banner
from oche.server import create_app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="oche",
        description="Oche — cross-platform single-camera X01 darts scorer web app.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Interface to bind (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on (default: 5000).")
    parser.add_argument("--demo", action="store_true", help="Run with a virtual demo dartboard (no webcam needed).")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose detection diagnostic logging (never enables Flask's LAN debugger).",
    )
    parser.add_argument("--config", default=None, help="Path to config.json.")
    parser.add_argument("--state", default=None, help="Path to game_state.json.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.debug:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    base_dir = Path(__file__).resolve().parent.parent
    cfg_path = Path(args.config) if args.config else base_dir / "config.json"
    state_path = Path(args.state) if args.state else base_dir / "game_state.json"

    app = create_app(
        config_path=cfg_path,
        state_path=state_path,
        demo=args.demo,
        debug_detection=args.debug,
        start_camera=True,
    )
    ctx = app.extensions["oche"]

    try:
        server = make_server(args.host, args.port, app, threaded=True)
    except OSError as exc:
        ctx.shutdown()
        print(f"Could not bind to {args.host}:{args.port} ({exc}). Try --port 5050.", file=sys.stderr)
        return 1

    shutdown_lock = threading.Lock()
    shutdown_started = threading.Event()
    shutdown_done = threading.Event()

    def shutdown_all() -> None:
        if shutdown_started.is_set():
            shutdown_done.wait(timeout=5.0)
            return
        with shutdown_lock:
            if shutdown_started.is_set():
                return
            shutdown_started.set()
            try:
                ctx.shutdown_event.set()
                ctx.broadcaster.shutdown()
                ctx.detector.stop()
                try:
                    server.shutdown()
                except Exception:
                    pass
            finally:
                shutdown_done.set()

    def handle_signal(_signum, _frame) -> None:
        threading.Thread(target=shutdown_all, daemon=True).start()

    atexit.register(shutdown_all)
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, handle_signal)
            except (ValueError, OSError):
                pass

    lan_ip = discover_lan_ip()
    print(
        format_startup_banner(
            args.host,
            args.port,
            lan_ip,
            demo=args.demo,
            debug_detection=args.debug,
        ),
        flush=True,
    )
    if ctx.detector.camera_error:
        print(f"Camera note: {ctx.detector.camera_error}", flush=True)
        print("Manual scoring is still fully available in the web app.", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_all()
        try:
            server.server_close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Oche — Darts Scorer

Single-camera X01 (`301` / `501` / `701`) darts scorer web app that runs on **Windows 10/11** and **Linux** (Raspberry Pi OS, Debian, Ubuntu, Arch, Fedora). Connect from any phone, tablet, laptop, or TV on your local network.

## Features

- **Modern Light & Dark UI** with a one-tap theme switch, smooth animations, responsive mobile controls with a collapsible camera drawer, and a dedicated **TV** display mode.
- **Camera Detection v2**: per-channel exposure normalization, RGB color differencing, expanded board ROI masking, soft-shadow filtering, dual-baseline bounce-out/removal rejection, wall-clock multi-frame settle averaging, and PCA taper tip estimation.
- **Editable turn review**: all 3 darts (plus busts and finishes) stay editable until you confirm **Next turn** / **Confirm bust** / **Confirm win** — with camera auto-pause while pulling darts, tap-on-snapshot or manual score editing, dart deletion, and lossless multi-turn undo.
- **Live checkouts & stats**: dart-count-aware double-out and straight-out routes, 3-dart average, darts thrown, best visit, and recent visit history.
- **Real-time sync**: Server-Sent Events (`/api/events`) with automatic polling fallback, shared MJPEG frame encoding, active-match persistence across restarts, and optional muted-by-default sound cues.
- **Manual & demo modes**: works cleanly with no camera attached, or run `--demo` for a built-in virtual dartboard.

## Quick Run

```bash
python3 Darts_scorer.py
# or
python3 -m oche
```

On Windows:

```powershell
py Darts_scorer.py
```

Useful flags:

- `--demo` — launch with a virtual dartboard (no webcam needed)
- `--debug` — print verbose detection diagnostics in the terminal (does **not** expose Flask's remote debugger)
- `--port 5050` — choose a different port if `5000` is busy
- `--host 127.0.0.1` — restrict access to the local machine

## Setup Guides

- [QUICKSTART.md](QUICKSTART.md) — Raspberry Pi OS / Debian / Ubuntu
- [ARCH_SETUP_INSTRUCTIONS.md](ARCH_SETUP_INSTRUCTIONS.md) — Arch Linux / Manjaro
- [WINDOWS_SETUP.md](WINDOWS_SETUP.md) — Windows 10 & Windows 11

## Known Limitations

A single ordinary camera cannot see depth, so overlapping darts or tight wire boundaries can still be misread occasionally. Every detected dart keeps its snapshot while editable (and for one previous turn so an accidental turn advance can still be undone), then older snapshots are automatically pruned from memory. Treat camera scoring as an assistant with one-tap editing and manual entry always ready.

## Development & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
pytest -v
```

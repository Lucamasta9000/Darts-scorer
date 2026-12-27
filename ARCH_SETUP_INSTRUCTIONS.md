# Arch Linux Setup

Oche uses plain Python, Flask, NumPy, and OpenCV — all available directly in the official Arch repositories.

## Install

```bash
sudo pacman -Syu
sudo pacman -S python python-flask python-numpy python-opencv
```

*(Prefer a virtual environment?)*

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
git clone https://github.com/Lucamasta9000/Darts-scorer.git
cd Darts-scorer
python3 Darts_scorer.py
```

Oche prints both `Local` and `Network` URLs automatically on startup. If you need to check manually:

```bash
ip addr show
```

Open `http://<that-ip>:5000` from any phone, laptop, or TV on your network. Pass `--demo` to test with the built-in virtual dartboard or `--debug` for verbose detection logs.

See [QUICKSTART.md](QUICKSTART.md) for calibration and gameplay instructions.

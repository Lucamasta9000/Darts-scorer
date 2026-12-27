# Quick Start (Raspberry Pi OS / Debian / Ubuntu)

Get scoring in a few minutes: install, aim the camera, calibrate, play.

## 1. What you need

- A Raspberry Pi (**Pi 4 or newer recommended**, 64-bit OS; Pi 3 works best at `640x480`) or any Debian/Ubuntu PC
- A USB UVC webcam (optional — manual scoring and `--demo` work without one)

## 2. Install

```bash
git clone https://github.com/Lucamasta9000/Darts-scorer.git
cd Darts-scorer
```

Fastest path using prebuilt system packages (recommended on Raspberry Pi):

```bash
sudo apt-get update
sudo apt-get install -y python3-flask python3-numpy python3-opencv
```

Or use a virtual environment with pip:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(On 32-bit Raspberry Pi OS, create the venv with `--system-site-packages` after installing `python3-opencv` via `apt-get` so pip doesn't compile OpenCV from source.)*

## 3. Run

```bash
python3 Darts_scorer.py
```

The terminal prints both the local URL and your LAN URL (for example `http://192.168.1.42:5000`). Open that URL from any phone, laptop, or TV on the same Wi-Fi.

To try the app without a webcam:

```bash
python3 Darts_scorer.py --demo
```

## 4. Calibrate

1. Open **Setup** in the top navigation bar.
2. Click **Refresh snapshot** if needed.
3. Drag the four handles onto the **outer edge of the double wire** at:
   - **Top · D20**
   - **Right · D6**
   - **Bottom · D3**
   - **Left · D11**
   Use Arrow keys (`Shift` for 5 px) to nudge a focused handle accurately.
4. Confirm the live wireframe overlay lines up with the rings and spider wires, then click **Save calibration**.

Switching between `4:3` and `16:9` resolutions crops a webcam's sensor, so Oche will prompt you to recalibrate.

## 5. Play

1. Click **New game**, add 1–8 players, choose `301`, `501`, or `701`, and toggle **Double out**.
2. Throw up to 3 darts. Detected darts appear live; tap any dart tile to edit it on its snapshot, pick a manual override, or delete a false detection.
3. When your turn ends (dart 3, bust, or checkout), detection pauses automatically so pulling darts never scores phantom throws.
4. Press **Next turn** / **Confirm bust** / **Confirm win** after pulling darts to commit the visit, prune old snapshots, and resync the baseline.

## Troubleshooting detection

Run with verbose detection logs:

```bash
python3 Darts_scorer.py --debug
```

You can also toggle **Vision mask** on the camera dock in the Match view to inspect the board ROI, foreground mask, and PCA tip vector.

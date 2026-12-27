# Windows 10 & Windows 11 Setup

Oche runs natively on Windows 10 and Windows 11 using Python 3.10+. On Windows, Oche automatically prefers the **DirectShow (`CAP_DSHOW`)** webcam backend before falling back to Media Foundation (`CAP_MSMF`), which avoids long camera-open delays.

## 1. Install Python

Download Python 3.11 or 3.12 from [python.org](https://www.python.org/downloads/windows/). During installation, check **Add python.exe to PATH**.

## 2. Clone and install dependencies

Open PowerShell or Command Prompt:

```powershell
git clone https://github.com/Lucamasta9000/Darts-scorer.git
cd Darts-scorer
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
```

## 3. Run

```powershell
py Darts_scorer.py
```

Oche prints both:
- `Local:   http://127.0.0.1:5000` (open on this PC)
- `Network: http://<your-lan-ip>:5000` (open from phones, tablets, or TVs on the same Wi-Fi)

Useful flags:

```powershell
py Darts_scorer.py --demo          # Try with a virtual dartboard (no webcam)
py Darts_scorer.py --debug         # Verbose detection logs
py Darts_scorer.py --port 5050     # Use another port if 5000 is in use
```

## 4. Allow LAN access in Windows Defender Firewall

The first time you run Oche, Windows Firewall may ask to allow Python on your **Private network**. Click **Allow access**. If phones on the same Wi-Fi cannot connect later, run PowerShell as Administrator:

```powershell
New-NetFirewallRule -DisplayName "Oche Darts Scorer" -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Allow -Profile Private
```

To verify your PC's Wi-Fi IPv4 address manually, run `ipconfig` and look under **Wireless LAN adapter Wi-Fi**.

## 5. Next steps

See [QUICKSTART.md](QUICKSTART.md) for camera mounting, calibration, and gameplay.

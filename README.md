# KingGambit RL

KingGambit trains DQN trading agents against different causal feature profiles. The
desktop application provides manual genetic evolution and optional Optuna tuning.
A headless mode is included for Raspberry Pi and remote Linux systems.

## Desktop

Use Python 3.11 or 3.12 in a virtual environment:

```powershell
python -m pip install -r requirements-desktop.txt
python main.py
```

MetaTrader 5 loading is optional and only available on Windows. CSV training and
model testing continue to work when MT5 is unavailable.

## Raspberry Pi

Use a 64-bit Raspberry Pi OS and Python 3.11 or 3.12. A Pi 4 with at least 4 GB RAM
is recommended; smaller hidden layers and populations are substantially faster.

### Install as a desktop app

After uploading these project files to the
[KingGambit repository](https://github.com/georg22tech/KingGambit), run:

```bash
curl -fsSL https://raw.githubusercontent.com/georg22tech/KingGambit/main/install_pi.sh | bash
```

The installer creates `~/KingGambit`, an isolated Python environment, an
Applications-menu entry, a desktop shortcut, and the command `kinggambit`.
Double-click **KingGambit** on the desktop to launch the Qt interface.

To install after cloning manually:

```bash
git clone https://github.com/georg22tech/KingGambit.git KingGambit
cd KingGambit
bash install_pi.sh --desktop
```

Update an installed GitHub copy with:

```bash
cd ~/KingGambit
bash update_pi.sh
```

For a Pi without a graphical desktop, replace `--desktop` with `--headless`.
MetaTrader 5 is unavailable on Raspberry Pi; export OHLCV data to CSV instead.

## Data

CSV files require at least 200 chronologically ordered rows with numeric,
positive `open`, `high`, `low`, and `close` columns plus numeric `volume`.
Training uses the first 70%, validation uses the next 15%, and the final 15% is
kept as a held-out test.

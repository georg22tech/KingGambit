import argparse
import os
import sys


def build_parser():
    parser = argparse.ArgumentParser(description="KingGambit RL trading trainer")
    parser.add_argument("--headless", action="store_true", help="Run without the Qt GUI")
    parser.add_argument("--dataset", default="tsla.csv", help="OHLCV CSV file")
    parser.add_argument("--model", help="Load a checkpoint before testing")
    parser.add_argument("--save", default="models/KingGambit_Headless.pth")
    parser.add_argument("--no-save", action="store_true", help="Do not save after training")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--cash", type=float, default=1000.0)
    parser.add_argument("--position-size", type=float, default=0.1)
    parser.add_argument("--profile", default="full")
    parser.add_argument("--hidden-layers", default="128,64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-stacking", action="store_true")
    return parser


def run_gui():
    try:
        from PySide6.QtWidgets import QApplication
        from GUI import Gui
        from Agent import Agent
    except ImportError as exc:
        raise SystemExit(
            f"GUI dependency unavailable: {exc}\n"
            "Install requirements-desktop.txt or run with --headless."
        ) from exc

    qt_app = QApplication(sys.argv)
    window = Gui(Agent)
    window.show()
    return qt_app.exec()


if __name__ == "__main__":
    args = build_parser().parse_args()
    no_display = sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    if args.headless or no_display:
        from cli import run_headless

        if args.no_save:
            args.save = None
        raise SystemExit(run_headless(args))
    raise SystemExit(run_gui())

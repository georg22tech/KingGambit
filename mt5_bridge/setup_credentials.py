import argparse
import getpass
import json
import secrets
from pathlib import Path

import keyring


SERVICE_NAME = "KingGambitMT5Bridge"
PASSWORD_KEY = "mt5-password"
CONFIG_PATH = Path(__file__).with_name("bridge_config.json")


def main():
    parser = argparse.ArgumentParser(description="Configure KingGambit MT5 bridge")
    parser.add_argument("--account", required=True, type=int)
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rotate-token", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        raise SystemExit("Port must be between 1 and 65535.")

    password = getpass.getpass("MetaTrader 5 password: ")
    if not password:
        raise SystemExit("Password cannot be empty.")
    keyring.set_password(SERVICE_NAME, PASSWORD_KEY, password)

    existing = {}
    if CONFIG_PATH.exists():
        existing = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    token = existing.get("token")
    if not token or args.rotate_token:
        token = secrets.token_urlsafe(32)

    config = {
        "account": args.account,
        "server": args.server.strip(),
        "host": "0.0.0.0",
        "port": args.port,
        "token": token,
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nBridge configured.")
    print(f"API token: {token}")
    print("Keep this token private. Enter it once in the KingGambit Pi application.")


if __name__ == "__main__":
    main()

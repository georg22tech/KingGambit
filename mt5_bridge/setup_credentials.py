import argparse
import getpass
import json
import secrets
from pathlib import Path

import keyring
import MetaTrader5 as mt5


SERVICE_NAME = "KingGambitMT5Bridge"
PASSWORD_KEY = "mt5-password"
CONFIG_PATH = Path(__file__).with_name("bridge_config.json")


def main():
    parser = argparse.ArgumentParser(description="Configure KingGambit MT5 bridge")
    parser.add_argument("--account", type=int)
    parser.add_argument("--server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rotate-token", action="store_true")
    parser.add_argument("--use-terminal-session", action="store_true")
    parser.add_argument("--terminal-path")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        raise SystemExit("Port must be between 1 and 65535.")

    if args.use_terminal_session:
        initialized = (
            mt5.initialize(args.terminal_path, timeout=30_000)
            if args.terminal_path
            else mt5.initialize(timeout=30_000)
        )
        if not initialized:
            raise SystemExit(f"Could not connect to the open MT5 terminal: {mt5.last_error()}")
        account_info = mt5.account_info()
        mt5.shutdown()
        if account_info is None:
            raise SystemExit("MT5 is open, but no logged-in trading account was detected.")
        account = int(account_info.login)
        server = account_info.server
        print(f"Detected MT5 account: {account}")
        print(f"Detected MT5 server: {server}")
    else:
        if args.account is None or not args.server:
            raise SystemExit("--account and --server are required for credential login.")
        account = args.account
        server = args.server.strip()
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
        "account": account,
        "server": server,
        "use_terminal_session": args.use_terminal_session,
        "terminal_path": args.terminal_path,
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

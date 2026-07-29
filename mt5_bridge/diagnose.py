import json
from pathlib import Path

import keyring
import MetaTrader5 as mt5


SERVICE_NAME = "KingGambitMT5Bridge"
PASSWORD_KEY = "mt5-password"
CONFIG_PATH = Path(__file__).with_name("bridge_config.json")


def main():
    print("KingGambit MT5 Bridge Diagnostic")
    print("=" * 38)
    if not CONFIG_PATH.exists():
        print("FAIL: bridge_config.json is missing. Run the bridge installer again.")
        return 1

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    print(f"Account configured: {config.get('account')}")
    print(f"Server configured: {config.get('server')}")
    print(f"Terminal configured: {config.get('terminal_path') or 'automatic discovery'}")
    print(f"Bridge port: {config.get('port', 8765)}")
    use_session = config.get("use_terminal_session", False)
    print(f"Connection mode: {'open terminal session' if use_session else 'credential login'}")

    terminal_path = config.get("terminal_path")
    initialized = (
        mt5.initialize(terminal_path, timeout=30_000)
        if terminal_path
        else mt5.initialize(timeout=30_000)
    )
    print(f"Terminal initialization: {'OK' if initialized else 'FAILED'}")
    if not initialized:
        print(f"MT5 error: {mt5.last_error()}")
        print("Check that the 64-bit MT5 terminal is installed and open.")
        return 1

    terminal = mt5.terminal_info()
    if terminal:
        print(f"Terminal connected: {terminal.connected}")
        print(f"Terminal path: {terminal.path}")

    if use_session:
        current_account = mt5.account_info()
        logged_in = bool(
            current_account and int(current_account.login) == int(config["account"])
        )
    else:
        password = keyring.get_password(SERVICE_NAME, PASSWORD_KEY)
        print(f"Password available in Credential Manager: {'yes' if password else 'NO'}")
        if not password:
            print("FAIL: rerun install_windows_bridge.bat as the same Windows user.")
            mt5.shutdown()
            return 1
        logged_in = mt5.login(
            login=int(config["account"]),
            password=password,
            server=config["server"],
            timeout=30_000,
        )
    print(f"Account login: {'OK' if logged_in else 'FAILED'}")
    if not logged_in:
        print(f"MT5 error: {mt5.last_error()}")
        if use_session:
            current = mt5.account_info()
            print(
                f"Expected account {config['account']}; "
                f"terminal account is {current.login if current else 'unavailable'}."
            )
        else:
            print("Confirm the account number, password, and exact server name in MT5.")
        mt5.shutdown()
        return 1

    account = mt5.account_info()
    if account:
        print(f"Connected account: {account.login}")
        print(f"Connected server: {account.server}")
    mt5.shutdown()
    print("PASS: MetaTrader 5 connection is working.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

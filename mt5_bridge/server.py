import hmac
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import keyring
import MetaTrader5 as mt5
from fastapi import Depends, FastAPI, Header, HTTPException, Query


SERVICE_NAME = "KingGambitMT5Bridge"
PASSWORD_KEY = "mt5-password"
CONFIG_PATH = Path(__file__).with_name("bridge_config.json")
MT5_LOCK = threading.Lock()
MAX_BARS = 100_000

TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}
TIMEFRAME_SECONDS = {
    "M1": 60,
    "M5": 5 * 60,
    "M15": 15 * 60,
    "M30": 30 * 60,
    "H1": 60 * 60,
    "H4": 4 * 60 * 60,
    "D1": 24 * 60 * 60,
}


def load_config():
    if not CONFIG_PATH.exists():
        raise RuntimeError("Bridge is not configured. Run setup_credentials.py first.")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


CONFIG = load_config()
app = FastAPI(
    title="KingGambit MT5 Bridge",
    description="Authenticated, read-only market-data bridge.",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
)


def require_token(authorization: str = Header(default="")):
    scheme, _, supplied = authorization.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied, CONFIG["token"]):
        raise HTTPException(status_code=401, detail="Invalid bridge token.")


def connect_mt5():
    terminal_path = CONFIG.get("terminal_path")
    initialized = (
        mt5.initialize(terminal_path, timeout=30_000)
        if terminal_path
        else mt5.initialize(timeout=30_000)
    )
    if not initialized:
        raise HTTPException(
            status_code=503,
            detail=f"MT5 terminal initialization failed: {mt5.last_error()}",
        )
    if CONFIG.get("use_terminal_session", False):
        account = mt5.account_info()
        if account is None:
            mt5.shutdown()
            raise HTTPException(
                status_code=503,
                detail="MT5 terminal has no logged-in account.",
            )
        if int(account.login) != int(CONFIG["account"]):
            mt5.shutdown()
            raise HTTPException(
                status_code=503,
                detail=(
                    f"MT5 terminal is logged into account {account.login}, "
                    f"but the bridge expects {CONFIG['account']}."
                ),
            )
        return

    password = keyring.get_password(SERVICE_NAME, PASSWORD_KEY)
    if not password:
        mt5.shutdown()
        raise HTTPException(status_code=503, detail="MT5 password is unavailable in Windows Credential Manager.")
    if not mt5.login(
        login=int(CONFIG["account"]),
        password=password,
        server=CONFIG["server"],
        timeout=30_000,
    ):
        error = mt5.last_error()
        mt5.shutdown()
        raise HTTPException(
            status_code=503,
            detail=f"MT5 account login failed: {error}",
        )


@app.get("/health", dependencies=[Depends(require_token)])
def health():
    with MT5_LOCK:
        connect_mt5()
        try:
            terminal = mt5.terminal_info()
            return {
                "status": "ok",
                "terminal_connected": bool(terminal and terminal.connected),
                "server": CONFIG["server"],
            }
        finally:
            mt5.shutdown()


@app.get("/symbols", dependencies=[Depends(require_token)])
def symbols(
    query: str = Query(default="", max_length=40),
    limit: int = Query(default=500, ge=1, le=2000),
):
    needle = query.strip().lower()
    with MT5_LOCK:
        connect_mt5()
        try:
            available = mt5.symbols_get()
        finally:
            mt5.shutdown()
    if available is None:
        raise HTTPException(status_code=502, detail="MT5 returned no symbols.")

    results = []
    for symbol in available:
        searchable = f"{symbol.name} {symbol.description} {symbol.path}".lower()
        if needle and needle not in searchable:
            continue
        results.append(
            {
                "name": symbol.name,
                "description": symbol.description,
                "path": symbol.path,
            }
        )
        if len(results) >= limit:
            break
    return {"symbols": results}


@app.get("/bars/{symbol}", dependencies=[Depends(require_token)])
def bars(
    symbol: str,
    timeframe: str = Query(default="M30"),
    date_from: datetime = Query(...),
    date_to: datetime = Query(...),
):
    timeframe = timeframe.upper()
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Unsupported timeframe: {timeframe}")
    if date_from.tzinfo is None:
        date_from = date_from.replace(tzinfo=timezone.utc)
    if date_to.tzinfo is None:
        date_to = date_to.replace(tzinfo=timezone.utc)
    if date_from >= date_to:
        raise HTTPException(status_code=400, detail="date_from must be earlier than date_to.")
    projected_bars = (date_to - date_from).total_seconds() / TIMEFRAME_SECONDS[timeframe]
    if projected_bars > MAX_BARS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Requested range may exceed {MAX_BARS:,} bars. "
                "Use a larger timeframe or fewer history days."
            ),
        )

    with MT5_LOCK:
        connect_mt5()
        try:
            if not mt5.symbol_select(symbol, True):
                raise HTTPException(status_code=404, detail=f"Symbol not available: {symbol}")
            rates = mt5.copy_rates_range(symbol, TIMEFRAMES[timeframe], date_from, date_to)
        finally:
            mt5.shutdown()

    if rates is None or len(rates) == 0:
        raise HTTPException(status_code=404, detail=f"No bars returned for {symbol}.")
    if len(rates) > MAX_BARS:
        raise HTTPException(status_code=413, detail="Requested history is too large.")

    records = []
    for row in rates:
        real_volume = float(row["real_volume"])
        records.append(
            {
                "time": datetime.fromtimestamp(int(row["time"]), tz=timezone.utc).isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": real_volume if real_volume > 0 else float(row["tick_volume"]),
            }
        )
    return {"symbol": symbol, "timeframe": timeframe, "bars": records}


def main():
    import uvicorn

    uvicorn.run(app, host=CONFIG.get("host", "0.0.0.0"), port=int(CONFIG.get("port", 8765)))


if __name__ == "__main__":
    main()

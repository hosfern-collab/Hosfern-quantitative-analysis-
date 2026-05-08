"""
HosFern Strategies — Forex Signal Bot
ICT + SMC Framework | Telegram Alerts
Property of Hugo Osfern
"""

import os
import time
import logging
import asyncio
from datetime import datetime, timezone
import yfinance as yf
import pandas as pd
import numpy as np
import requests

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
log = logging.getLogger("HosFern")

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — edit these values
# ══════════════════════════════════════════════════════════════════════════════
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
TELEGRAM_CHAT_ID   = os.environ.get("TELEGRAM_CHAT_ID",   "YOUR_CHAT_ID_HERE")

SCAN_INTERVAL_SECONDS = 3600  # Every hour

PAIRS = {
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "JPY=X":    "USD/JPY",
    "CHF=X":    "USD/CHF",
    "AUDUSD=X": "AUD/USD",
    "NZDUSD=X": "NZD/USD",
    "CAD=X":    "USD/CAD",
}

# Risk per trade type
RISK = {"SCALP": 1.0, "INTRADAY": 2.0, "SWING": 3.0}

# Minimum RR
MIN_RR = 2.0

# OB settings
OB_MIN_BODY_PIPS  = 5
OB_SL_BUFFER_PIPS = 3
SWING_LOOKBACK    = 5   # candles each side for swing point
FVG_MIN_PIPS      = 3

# Killzone hours (UTC)
KILLZONES = {
    "Asian":  (0,  2),
    "London": (7,  9),
    "NY":     (13, 16),
}

# ══════════════════════════════════════════════════════════════════════════════
# TELEGRAM
# ══════════════════════════════════════════════════════════════════════════════
def send_telegram(message: str) -> bool:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id":    TELEGRAM_CHAT_ID,
        "text":       message,
        "parse_mode": "HTML",
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            log.info("Telegram message sent.")
            return True
        else:
            log.error(f"Telegram error: {r.status_code} — {r.text}")
            return False
    except Exception as e:
        log.error(f"Telegram exception: {e}")
        return False

# ══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ══════════════════════════════════════════════════════════════════════════════
def fetch_ohlc(ticker: str, interval: str, period: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, interval=interval, period=period,
                         progress=False, auto_adjust=True)
        if df.empty:
            return pd.DataFrame()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df = df.rename(columns=str.lower)
        df = df.dropna()
        return df
    except Exception as e:
        log.warning(f"Data fetch failed for {ticker} {interval}: {e}")
        return pd.DataFrame()

def get_pip_size(pair_name: str) -> float:
    return 0.001 if "JPY" in pair_name else 0.0001

# ══════════════════════════════════════════════════════════════════════════════
# KILLZONE
# ══════════════════════════════════════════════════════════════════════════════
def get_current_killzone() -> str:
    hour = datetime.now(timezone.utc).hour
    for name, (start, end) in KILLZONES.items():
        if start <= hour < end:
            return name
    return "None"

def killzone_to_trade_type(kz: str) -> str:
    if kz == "Asian":  return "SCALP"
    if kz == "London": return "INTRADAY"
    if kz == "NY":     return "INTRADAY"
    return "NONE"

def get_exec_interval(trade_type: str) -> tuple:
    """Returns (yfinance interval, period, htf interval, htf period)"""
    if trade_type == "SCALP":
        return "5m", "5d", "15m", "5d"
    if trade_type == "INTRADAY":
        return "15m", "5d", "1h", "30d"
    if trade_type == "SWING":
        return "1h", "30d", "1d", "6mo"
    return "15m", "5d", "1h", "30d"

# ══════════════════════════════════════════════════════════════════════════════
# MARKET STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════
def find_swing_highs_lows(df: pd.DataFrame, n: int = SWING_LOOKBACK):
    highs, lows = [], []
    for i in range(n, len(df) - n):
        if all(df["high"].iloc[i] > df["high"].iloc[i-j] and
               df["high"].iloc[i] > df["high"].iloc[i+j] for j in range(1, n+1)):
            highs.append((df.index[i], df["high"].iloc[i]))
        if all(df["low"].iloc[i] < df["low"].iloc[i-j] and
               df["low"].iloc[i] < df["low"].iloc[i+j] for j in range(1, n+1)):
            lows.append((df.index[i], df["low"].iloc[i]))
    return highs, lows

def get_bias(df: pd.DataFrame) -> str:
    highs, lows = find_swing_highs_lows(df)
    if len(highs) < 2 or len(lows) < 2:
        return "NEUTRAL"

    hh = highs[-1][1] > highs[-2][1]
    hl = lows[-1][1]  > lows[-2][1]
    lh = highs[-1][1] < highs[-2][1]
    ll = lows[-1][1]  < lows[-2][1]

    if hh and hl: return "BULLISH"
    if lh and ll: return "BEARISH"
    return "NEUTRAL"

def detect_choch(df: pd.DataFrame) -> str:
    highs, lows = find_swing_highs_lows(df)
    if len(highs) < 3 or len(lows) < 3:
        return "NEUTRAL"

    was_bull = highs[-3][1] < highs[-2][1]
    broke_low = lows[-1][1] < lows[-2][1] < lows[-3][1]
    if was_bull and broke_low:
        return "BEARISH"

    was_bear = lows[-3][1] > lows[-2][1]
    broke_high = highs[-1][1] > highs[-2][1] > highs[-3][1]
    if was_bear and broke_high:
        return "BULLISH"

    return "NEUTRAL"

# ══════════════════════════════════════════════════════════════════════════════
# ORDER BLOCK
# ══════════════════════════════════════════════════════════════════════════════
def find_order_block(df: pd.DataFrame, bias: str, pair_name: str):
    pip = get_pip_size(pair_name)
    min_body = OB_MIN_BODY_PIPS * pip
    cur_price = df["close"].iloc[-1]

    for i in range(len(df) - 3, 2, -1):
        body = abs(df["close"].iloc[i] - df["open"].iloc[i])
        if body < min_body:
            continue

        is_bear = df["close"].iloc[i] < df["open"].iloc[i]
        is_bull = df["close"].iloc[i] > df["open"].iloc[i]

        if bias == "BULLISH" and is_bear:
            # Check displacement after
            displaced = any(
                (df["close"].iloc[i+j] - df["open"].iloc[i+j]) > min_body * 2
                and df["close"].iloc[i+j] > df["open"].iloc[i+j]
                for j in range(1, min(4, len(df)-i))
            )
            if not displaced:
                continue
            ob_high = df["high"].iloc[i]
            ob_low  = df["low"].iloc[i]
            if ob_high < cur_price:
                return {
                    "type":  "BULLISH",
                    "high":  ob_high,
                    "low":   ob_low,
                    "mid":   (ob_high + ob_low) / 2,
                    "entry": ob_low + (ob_high - ob_low) * 0.62,
                    "sl":    ob_low - OB_SL_BUFFER_PIPS * pip,
                    "time":  df.index[i],
                }

        if bias == "BEARISH" and is_bull:
            displaced = any(
                (df["open"].iloc[i+j] - df["close"].iloc[i+j]) > min_body * 2
                and df["close"].iloc[i+j] < df["open"].iloc[i+j]
                for j in range(1, min(4, len(df)-i))
            )
            if not displaced:
                continue
            ob_high = df["high"].iloc[i]
            ob_low  = df["low"].iloc[i]
            if ob_low > cur_price:
                return {
                    "type":  "BEARISH",
                    "high":  ob_high,
                    "low":   ob_low,
                    "mid":   (ob_high + ob_low) / 2,
                    "entry": ob_high - (ob_high - ob_low) * 0.62,
                    "sl":    ob_high + OB_SL_BUFFER_PIPS * pip,
                    "time":  df.index[i],
                }

    return None

# ══════════════════════════════════════════════════════════════════════════════
# FAIR VALUE GAP
# ══════════════════════════════════════════════════════════════════════════════
def find_fvg(df: pd.DataFrame, bias: str, pair_name: str):
    pip = get_pip_size(pair_name)
    min_size = FVG_MIN_PIPS * pip
    cur_price = df["close"].iloc[-1]

    for i in range(len(df) - 3, 1, -1):
        if bias == "BULLISH":
            gap_high = df["low"].iloc[i-1]
            gap_low  = df["high"].iloc[i+1] if i+1 < len(df) else 0
            if gap_high > gap_low and (gap_high - gap_low) >= min_size:
                if gap_high < cur_price:
                    return {"high": gap_high, "low": gap_low,
                            "mid": (gap_high + gap_low) / 2,
                            "bullish": True, "time": df.index[i]}

        if bias == "BEARISH":
            gap_low  = df["high"].iloc[i-1]
            gap_high = df["low"].iloc[i+1] if i+1 < len(df) else 999
            if gap_high > gap_low and (gap_high - gap_low) >= min_size:
                if gap_low > cur_price:
                    return {"high": gap_high, "low": gap_low,
                            "mid": (gap_high + gap_low) / 2,
                            "bullish": False, "time": df.index[i]}
    return None

# ══════════════════════════════════════════════════════════════════════════════
# DRAW ON LIQUIDITY
# ══════════════════════════════════════════════════════════════════════════════
def get_draw_on_liquidity(df: pd.DataFrame, bias: str) -> float:
    highs, lows = find_swing_highs_lows(df)
    cur_price = df["close"].iloc[-1]

    if bias == "BULLISH":
        targets = [h[1] for h in highs if h[1] > cur_price]
        return min(targets) if targets else 0.0

    if bias == "BEARISH":
        targets = [l[1] for l in lows if l[1] < cur_price]
        return max(targets) if targets else 0.0

    return 0.0

# ══════════════════════════════════════════════════════════════════════════════
# DEALING RANGE — PREMIUM / DISCOUNT CHECK
# ══════════════════════════════════════════════════════════════════════════════
def check_premium_discount(df: pd.DataFrame, entry_price: float, bias: str) -> bool:
    highs, lows = find_swing_highs_lows(df)
    if not highs or not lows:
        return False

    range_high = max(h[1] for h in highs[-3:]) if len(highs) >= 3 else highs[-1][1]
    range_low  = min(l[1] for l in lows[-3:])  if len(lows)  >= 3 else lows[-1][1]
    eq = (range_high + range_low) / 2

    if bias == "BULLISH":
        return entry_price < eq  # Must be in discount
    if bias == "BEARISH":
        return entry_price > eq  # Must be in premium
    return False

# ══════════════════════════════════════════════════════════════════════════════
# SIGNAL CARD FORMATTER
# ══════════════════════════════════════════════════════════════════════════════
def format_signal_card(
    pair_name:  str,
    trade_type: str,
    bias:       str,
    killzone:   str,
    ob:         dict,
    fvg:        dict,
    draw:       float,
    tp1:        float,
    rr:         float,
    cur_price:  float,
    pip:        float,
    htf_bias:   str,
    choch:      str,
) -> str:
    direction  = "🟢 LONG"  if bias == "BULLISH" else "🔴 SHORT"
    type_emoji = "⚡" if trade_type == "SCALP" else "📊" if trade_type == "INTRADAY" else "🏔"
    kz_emoji   = "🌏" if killzone == "Asian" else "🇬🇧" if killzone == "London" else "🗽"

    sl_pips  = abs(ob["entry"] - ob["sl"]) / pip
    tp1_pips = abs(tp1 - ob["entry"])      / pip
    tp2_pips = abs(draw - ob["entry"])     / pip

    fvg_line = ""
    if fvg:
        fvg_line = (f"\n📐 <b>FVG Confluence:</b> {fvg['low']:.5f} – {fvg['high']:.5f}"
                    f"  ({'Bullish' if fvg['bullish'] else 'Bearish'})")

    card = (
        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"🏦 <b>HOSFERN STRATEGIES</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"{type_emoji} <b>{trade_type}</b> | {kz_emoji} {killzone} Killzone\n"
        f"💱 <b>{pair_name}</b> — {direction}\n\n"
        f"📈 <b>HTF Bias:</b> {htf_bias.title()}\n"
        f"🔀 <b>SMC Trigger:</b> CHOCH → {choch.title()}\n\n"
        f"🎯 <b>Entry Zone (OTE 62%):</b>\n"
        f"    <code>{ob['low']:.5f} – {ob['high']:.5f}</code>\n"
        f"    Precise Entry: <code>{ob['entry']:.5f}</code>\n"
        f"\n🛑 <b>Stop Loss:</b> <code>{ob['sl']:.5f}</code>"
        f"  ({sl_pips:.1f} pips)\n"
        f"\n✅ <b>TP1:</b> <code>{tp1:.5f}</code>"
        f"  ({tp1_pips:.1f} pips — move SL to BE)\n"
        f"✅ <b>TP2:</b> <code>{draw:.5f}</code>"
        f"  ({tp2_pips:.1f} pips — draw on liquidity)\n"
        f"{fvg_line}\n"
        f"\n📊 <b>Risk : Reward:</b>  1 : {rr:.1f}\n"
        f"💰 <b>Risk per trade:</b>  {RISK[trade_type]}% of capital\n"
        f"📍 <b>Current Price:</b>  <code>{cur_price:.5f}</code>\n"
        f"\n⏰ <b>Time (UTC):</b>  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"⚠️ <i>Always verify manually. Not financial advice.</i>"
    )
    return card

# ══════════════════════════════════════════════════════════════════════════════
# MAIN SCAN LOGIC
# ══════════════════════════════════════════════════════════════════════════════
def scan_pair(ticker: str, pair_name: str, killzone: str, trade_type: str) -> bool:
    exec_interval, exec_period, htf_interval, htf_period = get_exec_interval(trade_type)

    # Fetch data
    df_exec = fetch_ohlc(ticker, exec_interval, exec_period)
    df_htf  = fetch_ohlc(ticker, htf_interval,  htf_period)

    if df_exec.empty or df_htf.empty:
        log.warning(f"{pair_name}: No data returned.")
        return False

    if len(df_exec) < 30 or len(df_htf) < 20:
        log.info(f"{pair_name}: Not enough bars.")
        return False

    pip       = get_pip_size(pair_name)
    cur_price = float(df_exec["close"].iloc[-1])

    # HTF Bias
    htf_bias = get_bias(df_htf)
    if htf_bias == "NEUTRAL":
        log.info(f"{pair_name}: HTF bias neutral — skip.")
        return False

    # SMC — CHOCH on exec TF
    choch = detect_choch(df_exec)
    if choch == "NEUTRAL" or choch != htf_bias:
        log.info(f"{pair_name}: CHOCH does not align with HTF bias — skip.")
        return False

    # Find Order Block
    ob = find_order_block(df_exec, htf_bias, pair_name)
    if not ob:
        log.info(f"{pair_name}: No valid OB found — skip.")
        return False

    # Premium / Discount check
    if not check_premium_discount(df_exec, ob["entry"], htf_bias):
        log.info(f"{pair_name}: OB not in correct zone — skip.")
        return False

    # Draw on liquidity
    draw = get_draw_on_liquidity(df_exec, htf_bias)
    if draw == 0.0:
        log.info(f"{pair_name}: No draw on liquidity — skip.")
        return False

    # RR check
    sl_dist  = abs(ob["entry"] - ob["sl"])
    tp2_dist = abs(draw - ob["entry"])
    if sl_dist <= 0:
        return False

    rr = tp2_dist / sl_dist
    if rr < MIN_RR:
        log.info(f"{pair_name}: RR {rr:.2f} below minimum {MIN_RR} — skip.")
        return False

    # TP1
    if htf_bias == "BULLISH":
        tp1 = ob["entry"] + sl_dist * 1.5
    else:
        tp1 = ob["entry"] - sl_dist * 1.5

    # Find FVG (optional confluence)
    fvg = find_fvg(df_exec, htf_bias, pair_name)

    # All checks passed — format and send signal
    log.info(f"✅ SIGNAL: {pair_name} {htf_bias} {trade_type} | RR {rr:.2f}")

    card = format_signal_card(
        pair_name  = pair_name,
        trade_type = trade_type,
        bias       = htf_bias,
        killzone   = killzone,
        ob         = ob,
        fvg        = fvg,
        draw       = draw,
        tp1        = tp1,
        rr         = rr,
        cur_price  = cur_price,
        pip        = pip,
        htf_bias   = htf_bias,
        choch      = choch,
    )

    send_telegram(card)
    return True

def scan_all():
    killzone = get_current_killzone()
    log.info(f"Scanning — Killzone: {killzone} | UTC {datetime.now(timezone.utc).strftime('%H:%M')}")

    if killzone == "None":
        log.info("No active killzone. Skipping scan.")
        return

    trade_type = killzone_to_trade_type(killzone)
    signals_found = 0

    for ticker, pair_name in PAIRS.items():
        log.info(f"Scanning {pair_name}...")
        try:
            found = scan_pair(ticker, pair_name, killzone, trade_type)
            if found:
                signals_found += 1
                time.sleep(2)  # Avoid Telegram flood
        except Exception as e:
            log.error(f"Error scanning {pair_name}: {e}")

    if signals_found == 0:
        log.info("No signals this scan.")
        # Optional: send a heartbeat so you know bot is alive
        # send_telegram("🤖 HosFern Scanner — No signals this hour.")
    else:
        log.info(f"Scan complete — {signals_found} signal(s) sent.")

# ══════════════════════════════════════════════════════════════════════════════
# STARTUP MESSAGE
# ══════════════════════════════════════════════════════════════════════════════
def send_startup():
    msg = (
        "🤖 <b>HosFern Forex Signal Bot — ONLINE</b>\n\n"
        "📋 Framework: ICT + SMC + Volume Confluence\n"
        f"💱 Pairs: {', '.join(PAIRS.values())}\n"
        f"⏱ Scan interval: Every {SCAN_INTERVAL_SECONDS // 60} minutes\n"
        "🕐 Killzones: Asian (00–02) | London (07–09) | NY (13–16) UTC\n\n"
        "✅ Bot is running. Signals will appear here when conditions are met.\n"
        "<i>Property of Hugo Osfern — HosFern Strategies</i>"
    )
    send_telegram(msg)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════
def main():
    log.info("HosFern Forex Signal Bot starting...")

    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
        log.error("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID before running.")
        return

    send_startup()

    while True:
        try:
            scan_all()
        except Exception as e:
            log.error(f"Scan loop error: {e}")

        log.info(f"Next scan in {SCAN_INTERVAL_SECONDS // 60} minutes...")
        time.sleep(SCAN_INTERVAL_SECONDS)

if __name__ == "__main__":
    main()

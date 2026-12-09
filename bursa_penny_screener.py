"""
Bursa Malaysia Penny Stock Screener  (price RM0.15 – RM0.50)
==========================================================
Lists POTENTIAL BUY candidates only, with an entry price, stop loss and target.

Indicators used (daily candles):
  EMA   : 9 / 21 / 50          - trend direction and support
  BOLL  : 20, 2                - lower-band rebound / middle-band breakout
  RSI   : 14                   - momentum, not overbought
  RVI   : Relative Vigor Index 10 (+ 4-bar signal line)
  MACD  : 12 / 26 / 9          - bullish cross / rising histogram
  KDJ   : 9 / 3 / 3            - K/D golden cross, J not overheated

Data sources
  1. TradingView screener (scanner.tradingview.com) -> list of Bursa stocks priced RM0.15-0.50
  2. Yahoo Finance (yfinance, ticker format 1234.KL) -> 1 year of daily OHLCV per stock
  (Bursa Malaysia's own website has no public API, so it is not scraped.
   You can skip TradingView and supply your own stock codes with --codes.)

Install once:
    pip install pandas numpy requests yfinance openpyxl

Run:
    python bursa_penny_screener.py
    python bursa_penny_screener.py --min-score 7 --min-vol 1000000 --vol-basis both
    python bursa_penny_screener.py --codes my_codes.txt      (one code per line, e.g. 0166, 5099)

Output:
    bursa_buy_candidates_YYYYMMDD.csv / .xlsx  (+ printed table)

DISCLAIMER: technical screening only, not financial advice. Always confirm on the chart.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None


# ----------------------------------------------------------------------------
# Settings (can be overridden from the command line)
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    min_price=0.15,
    max_price=0.50,
    min_score=7.0,        # out of 12 (6 indicators x 2 points)
    min_vol=1_000_000,    # minimum volume (shares) - default 1 million
    history="1y",
)
TICK = 0.005              # Bursa tick size for stocks priced below RM1.00
CACHE_FILE = Path(__file__).with_name("bursa_symbol_cache.json")
TV_URL = "https://scanner.tradingview.com/malaysia/scan"
HEADERS = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}


# ----------------------------------------------------------------------------
# 1. Universe: stocks in price range from TradingView
# ----------------------------------------------------------------------------
def tv_scan(min_price: float, max_price: float, min_vol: float) -> pd.DataFrame:
    """Return Bursa stocks priced in range from TradingView's public screener."""
    if requests is None:
        raise RuntimeError("pip install requests")

    base_cols = ["name", "description", "close", "volume", "average_volume_10d_calc"]
    payload = {
        "markets": ["malaysia"],
        "symbols": {"query": {"types": []}, "tickers": []},
        "options": {"lang": "en"},
        "filter": [
            {"left": "close", "operation": "in_range", "right": [min_price, max_price]},
            {"left": "type", "operation": "equal", "right": "stock"},
            {"left": "average_volume_10d_calc", "operation": "egreater", "right": min_vol * 0.2},
        ],
        "sort": {"sortBy": "volume", "sortOrder": "desc"},
        "range": [0, 3000],
    }

    # Try with ISIN (gives us the 4-digit Bursa code); fall back if the column is rejected.
    for cols in (base_cols + ["isin"], base_cols):
        payload["columns"] = cols
        r = requests.post(TV_URL, headers=HEADERS, data=json.dumps(payload), timeout=30)
        if r.status_code == 200:
            rows = [dict(zip(cols, item["d"]), tv_symbol=item["s"]) for item in r.json().get("data", [])]
            df = pd.DataFrame(rows)
            if "isin" not in df.columns:
                df["isin"] = None
            return df
    r.raise_for_status()
    return pd.DataFrame()


def _load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    try:
        CACHE_FILE.write_text(json.dumps(cache, indent=1))
    except Exception:
        pass


def to_yahoo_ticker(name: str, isin: str | None, description: str, cache: dict) -> str | None:
    """Map a TradingView Bursa symbol to a Yahoo ticker like 0166.KL."""
    name = str(name or "").upper()
    if re.fullmatch(r"\d{4}[A-Z0-9]*", name):           # already a stock code
        return f"{name}.KL"
    if isin:
        m = re.match(r"^MY[A-Z](\d{4})", str(isin))       # e.g. MYL5099OO008 / MYQ0166OO007
        if m:
            return f"{m.group(1)}.KL"
    if name in cache:
        return cache[name]
    # Last resort: Yahoo search by name / description
    if yf is not None and hasattr(yf, "Search"):
        for q in (name, description):
            if not q:
                continue
            try:
                quotes = yf.Search(q, max_results=8).quotes
            except Exception:
                quotes = []
            for qt in quotes:
                sym = qt.get("symbol", "")
                if sym.endswith(".KL"):
                    cache[name] = sym
                    return sym
            time.sleep(0.2)
    cache[name] = None
    return None


# ----------------------------------------------------------------------------
# 2. Price history from Yahoo Finance
# ----------------------------------------------------------------------------
def download_history(tickers: list[str], period: str) -> dict[str, pd.DataFrame]:
    if yf is None:
        raise RuntimeError("pip install yfinance")
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), 80):                 # batches keep Yahoo happy
        batch = tickers[i:i + 80]
        data = yf.download(batch, period=period, interval="1d", group_by="ticker",
                           auto_adjust=False, threads=True, progress=False)
        for t in batch:
            try:
                df = data[t] if len(batch) > 1 else data
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(-1)
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df = df[df["Volume"] > 0]
                if len(df) >= 60:
                    out[t] = df
            except Exception:
                continue
    return out


# ----------------------------------------------------------------------------
# 3. Indicators
# ----------------------------------------------------------------------------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def macd(close: pd.Series, fast=12, slow=26, sig=9):
    line = ema(close, fast) - ema(close, slow)
    signal = ema(line, sig)
    return line, signal, line - signal


def bollinger(close: pd.Series, n=20, k=2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    return mid, mid + k * sd, mid - k * sd


def rvi(df: pd.DataFrame, n: int = 10):
    """Relative Vigor Index (Ehlers) and its signal line."""
    co = df["Close"] - df["Open"]
    hl = df["High"] - df["Low"]
    num = (co + 2 * co.shift(1) + 2 * co.shift(2) + co.shift(3)) / 6
    den = (hl + 2 * hl.shift(1) + 2 * hl.shift(2) + hl.shift(3)) / 6
    val = num.rolling(n).sum() / den.rolling(n).sum().replace(0, np.nan)
    sig = (val + 2 * val.shift(1) + 2 * val.shift(2) + val.shift(3)) / 6
    return val, sig


def kdj(df: pd.DataFrame, n=9, m1=3, m2=3):
    low_n = df["Low"].rolling(n).min()
    high_n = df["High"].rolling(n).max()
    rsv = ((df["Close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100).fillna(50)
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    return k, d, 3 * k - 2 * d


def atr(df: pd.DataFrame, n=14) -> pd.Series:
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def crossed_up(a: pd.Series, b: pd.Series, within: int = 3) -> bool:
    """True if a crossed above b within the last `within` bars."""
    diff = (a - b).dropna()
    if len(diff) < within + 1:
        return False
    w = diff.iloc[-(within + 1):]
    return bool(w.iloc[-1] > 0 and (w.iloc[:-1] <= 0).any())


def round_tick(x: float, mode: str = "near") -> float:
    if x is None or math.isnan(x):
        return float("nan")
    f = {"near": round, "down": math.floor, "up": math.ceil}[mode]
    return round(f(x / TICK) * TICK, 3)


# ----------------------------------------------------------------------------
# 4. Scoring – each indicator gives 0, 1 or 2 points (max 12)
# ----------------------------------------------------------------------------
def analyse(df: pd.DataFrame) -> dict:
    c, h, l = df["Close"], df["High"], df["Low"]
    e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
    bb_mid, bb_up, bb_lo = bollinger(c)
    r = rsi(c)
    m_line, m_sig, m_hist = macd(c)
    rv, rv_sig = rvi(df)
    k, d, j = kdj(df)
    a = atr(df)

    last = c.iloc[-1]
    notes, pts = [], {}

    # EMA ------------------------------------------------------------------
    s = 0
    if last > e21.iloc[-1] and e9.iloc[-1] > e21.iloc[-1]:
        s = 1
        if crossed_up(e9, e21, 5) or (e21.iloc[-1] > e50.iloc[-1] and last > e50.iloc[-1]):
            s = 2
    pts["EMA"] = s
    if crossed_up(e9, e21, 5):
        notes.append("EMA9 crossed above EMA21")

    # Bollinger -------------------------------------------------------------
    s = 0
    pct_b = (last - bb_lo.iloc[-1]) / max(bb_up.iloc[-1] - bb_lo.iloc[-1], 1e-9)
    touched_lower = (l.iloc[-5:] <= bb_lo.iloc[-5:] * 1.01).any()
    boll_note = ""
    if touched_lower and last > bb_lo.iloc[-1] and c.iloc[-1] > c.iloc[-2]:
        s = 2
        boll_note = "Rebound from lower Bollinger band"
    elif crossed_up(c, bb_mid, 3):
        s = 2
        boll_note = "Broke above Bollinger middle band"
    elif 0.2 <= pct_b <= 0.8 and last > bb_mid.iloc[-1]:
        s = 1
    if pct_b > 1.0:                                   # stretched above upper band
        s, boll_note = 0, ""
    if boll_note:
        notes.append(boll_note)
    pts["BOLL"] = s

    # RSI ----------------------------------------------------------------------
    s = 0
    rv_now, rv_prev = r.iloc[-1], r.iloc[-2]
    if crossed_up(r, pd.Series(30, index=r.index), 5):
        s = 2
        notes.append("RSI recovered above 30")
    elif 40 <= rv_now <= 65 and rv_now > rv_prev:
        s = 2
    elif 30 <= rv_now < 70 and rv_now > rv_prev:
        s = 1
    pts["RSI"] = s

    # RVI ----------------------------------------------------------------------
    s = 0
    if crossed_up(rv, rv_sig, 3):
        s = 2
        notes.append("RVI bullish cross")
    elif rv.iloc[-1] > rv_sig.iloc[-1]:
        s = 1
    pts["RVI"] = s

    # MACD ---------------------------------------------------------------------
    s = 0
    if crossed_up(m_line, m_sig, 3):
        s = 2
        notes.append("MACD bullish cross" + (" below zero" if m_line.iloc[-1] < 0 else ""))
    elif m_hist.iloc[-1] > 0 and m_hist.iloc[-1] > m_hist.iloc[-2]:
        s = 2
    elif m_hist.iloc[-1] > m_hist.iloc[-2]:
        s = 1                                          # histogram improving
    pts["MACD"] = s

    # KDJ ----------------------------------------------------------------------
    s = 0
    if crossed_up(k, d, 3) and k.iloc[-1] < 80:
        s = 2
        notes.append("KDJ golden cross")
    elif k.iloc[-1] > d.iloc[-1] and j.iloc[-1] < 100:
        s = 1
    if j.iloc[-1] > 110:                               # overheated
        s = 0
    pts["KDJ"] = s

    score = sum(pts.values())

    # Entry / stop / target ---------------------------------------------------
    atr_v = a.iloc[-1]
    support = max(e9.iloc[-1], last - 0.5 * atr_v)     # buy on small pullback toward EMA9
    entry = round_tick(min(last, support), "down")
    if entry <= 0 or math.isnan(entry):
        entry = round_tick(last, "down")
    entry_max = round_tick(last, "near")               # do not chase above last close
    swing_low = l.iloc[-10:].min()
    stop = round_tick(max(min(swing_low, entry - 1.5 * atr_v), bb_lo.iloc[-1] - 0.5 * atr_v, TICK), "down")
    if stop >= entry:
        stop = round_tick(entry - max(atr_v, TICK), "down")
    risk = max(entry - stop, TICK)
    target = round_tick(max(bb_up.iloc[-1], h.iloc[-20:].max(), entry + 2 * risk), "up")
    rr = (target - entry) / risk

    return dict(
        Close=round(last, 3),
        Score=score,
        **{f"{kk}_pts": vv for kk, vv in pts.items()},
        EMA9=round(e9.iloc[-1], 4), EMA21=round(e21.iloc[-1], 4), EMA50=round(e50.iloc[-1], 4),
        BB_Lower=round(bb_lo.iloc[-1], 4), BB_Mid=round(bb_mid.iloc[-1], 4), BB_Upper=round(bb_up.iloc[-1], 4),
        RSI=round(rv_now, 1), RVI=round(rv.iloc[-1], 3), RVI_Signal=round(rv_sig.iloc[-1], 3),
        MACD=round(m_line.iloc[-1], 4), MACD_Signal=round(m_sig.iloc[-1], 4), MACD_Hist=round(m_hist.iloc[-1], 4),
        K=round(k.iloc[-1], 1), D=round(d.iloc[-1], 1), J=round(j.iloc[-1], 1),
        Entry=entry, Entry_Max=entry_max, Stop_Loss=stop, Target=target,
        Risk_pct=round(risk / entry * 100, 1) if entry else np.nan,
        Reward_Risk=round(rr, 2),
        AvgVol20=int(df["Volume"].iloc[-20:].mean()),
        LastVol=int(df["Volume"].iloc[-1]),
        Last_Date=df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") else str(df.index[-1]),
        Signals="; ".join(notes),
    )


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
def build_universe(args) -> pd.DataFrame:
    if args.codes:
        codes = [ln.strip().upper().replace(".KL", "") for ln in Path(args.codes).read_text().splitlines() if ln.strip()]
        return pd.DataFrame({"name": codes, "description": "", "yahoo": [f"{c}.KL" for c in codes]})

    print(f"[1/3] TradingView screener: Bursa stocks RM{args.min_price}-{args.max_price} ...")
    uni = tv_scan(args.min_price, args.max_price, args.min_vol)
    print(f"      {len(uni)} stocks found")
    cache = _load_cache()
    uni["yahoo"] = [to_yahoo_ticker(n, i, d, cache) for n, i, d in zip(uni["name"], uni["isin"], uni["description"])]
    _save_cache(cache)
    missing = uni["yahoo"].isna().sum()
    if missing:
        print(f"      {missing} symbols could not be mapped to Yahoo and were skipped")
    return uni.dropna(subset=["yahoo"]).drop_duplicates("yahoo")


def score_all(uni: pd.DataFrame, hist: dict[str, pd.DataFrame], log=print) -> pd.DataFrame:
    rows = []
    meta = uni.set_index("yahoo")
    for t, df in hist.items():
        try:
            res = analyse(df)
        except Exception as e:  # keep going on bad data
            log(f"      skip {t}: {e}")
            continue
        res.update(Code=t.replace(".KL", ""), Name=meta.at[t, "name"] if t in meta.index else t,
                   Company=(meta.at[t, "description"] if ("description" in meta.columns and t in meta.index) else ""))
        rows.append(res)
    return pd.DataFrame(rows)


def filter_buys(allres: pd.DataFrame, min_price, max_price, min_score, min_vol, min_rr,
                vol_basis: str = "avg") -> pd.DataFrame:
    """vol_basis: "avg" = 20-day average volume, "last" = latest day volume, "both" = both must pass."""
    if allres.empty:
        return allres
    vol_ok = {"avg": allres["AvgVol20"] > min_vol, "last": allres["LastVol"] > min_vol,
              "both": (allres["AvgVol20"] > min_vol) & (allres["LastVol"] > min_vol)}[vol_basis]
    buy = allres[
        allres["Close"].between(min_price, max_price)
        & (allres["Score"] >= min_score)
        & vol_ok
        & (allres["RSI"] < 70)
        & (allres["Reward_Risk"] >= min_rr)
    ].sort_values(["Score", "Reward_Risk", "AvgVol20"], ascending=False)
    lead = ["Code", "Name", "Company", "Close", "Score", "Entry", "Entry_Max", "Stop_Loss", "Target",
            "Risk_pct", "Reward_Risk", "Signals"]
    return buy[lead + [c for c in buy.columns if c not in lead]]


def main() -> None:
    p = argparse.ArgumentParser(description="Bursa penny stock buy screener (EMA/BOLL/RSI/RVI/MACD/KDJ)")
    p.add_argument("--min-price", type=float, default=DEFAULTS["min_price"])
    p.add_argument("--max-price", type=float, default=DEFAULTS["max_price"])
    p.add_argument("--min-score", type=float, default=DEFAULTS["min_score"], help="0-12, default 7")
    p.add_argument("--min-vol", type=float, default=DEFAULTS["min_vol"], help="min volume, default 1,000,000")
    p.add_argument("--vol-basis", choices=["avg", "last", "both"], default="avg",
                   help="avg = 20-day average, last = latest day, both")
    p.add_argument("--min-rr", type=float, default=1.5, help="min reward:risk, default 1.5")
    p.add_argument("--codes", help="text file of Bursa stock codes (skips TradingView)")
    p.add_argument("--out", default=".", help="output folder")
    args = p.parse_args()

    uni = build_universe(args)
    if uni.empty:
        sys.exit("No stocks in universe.")

    print(f"[2/3] Downloading daily prices for {len(uni)} stocks from Yahoo Finance ...")
    hist = download_history(uni["yahoo"].tolist(), DEFAULTS["history"])
    print(f"      history received for {len(hist)} stocks")

    print("[3/3] Calculating indicators and scoring ...")
    allres = score_all(uni, hist)
    if allres.empty:
        sys.exit("No results.")

    buy = filter_buys(allres, args.min_price, args.max_price, args.min_score, args.min_vol, args.min_rr,
                      args.vol_basis)
    _write_and_print(buy, allres, args)


def _write_and_print(buy, allres, args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    csv_path = out_dir / f"bursa_buy_candidates_{stamp}.csv"
    buy.to_csv(csv_path, index=False)
    try:
        with pd.ExcelWriter(out_dir / f"bursa_buy_candidates_{stamp}.xlsx") as xw:
            buy.to_excel(xw, sheet_name="Buy Candidates", index=False)
            allres.sort_values("Score", ascending=False).to_excel(xw, sheet_name="All Scored", index=False)
    except Exception:
        pass  # openpyxl not installed – CSV is still written

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"\nPOTENTIAL BUY: {len(buy)} of {len(allres)} stocks (score >= {args.min_score}/12)\n")
    if not buy.empty:
        print(buy[["Code", "Name", "Close", "Score", "Entry", "Entry_Max", "Stop_Loss", "Target",
                   "Reward_Risk", "AvgVol20", "LastVol", "Signals"]].to_string(index=False))
    print(f"\nSaved: {csv_path}")
    print("Entry = buy-on-pullback price; Entry_Max = do not chase above. Not financial advice.")


if __name__ == "__main__":
    main()

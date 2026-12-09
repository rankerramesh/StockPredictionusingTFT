"""
NEPSE short-term feature + label pipeline (v5).

Objective: find stocks likely to rise at least +5% within 3 to 10 trading sessions of buying
(T+2 settlement, buy at the next session's open), before they fall -5%.

What changed from v4 (each change comes from the 2019-2026 walk-forward research):
  1. Prices are back-adjusted for bonus / right / merger resets. The adjustment factor comes from
     NEPSE's official previous close (implied by its daily % change), which NEPSE resets on the
     book-closure date; this finds small bonuses (e.g. 5%) that prices alone cannot reveal. Where
     that field is missing or not yet adjusted (before ~2018), an open beyond the 10% daily band
     marks the reset. Unadjusted, resets look like crashes and corrupt labels and indicators.
  2. Two targets per buy row:
       Label_10 : UP / NONE / DOWN  = +5% (High) before -5% (Low) in sessions b+2 .. b+10
       Rel_10   : TOP / MID / BOT   = was the stock's 3-10 session return in the top 30%, middle,
                                      or bottom 30% of all stocks bought the same day
     The second target teaches stock selection separately from market direction.
  3. Inputs describe the STOCK, its SECTOR and its RANK among all stocks that day. Market-level
     inputs are off by default (USE_MARKET_INPUTS): with them, models learned "bull market ->
     everything rises" and kept saying so after the market turned (FY2021/22).
  4. Extra outputs for the portfolio backtest: Exit_Offset_10 (sessions held), Fwd_Ret_10.

Trade definition (per row j of a stock = the BUY session b):
    signal after the close of row j-1; entry = Open of b; sell window = sessions [b+2, b+10];
    first touch of +5% / -5%; if both on one day the Open decides, else it counts as DOWN.

Every feature is point-in-time (rolling windows over past data only).
"""
import functools
import warnings

import numpy as np
import pandas as pd

import nepse_calendar as nc

if hasattr(pd.errors, "SettingWithCopyWarning"):
    warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# -------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------
FEATURE_START = "2016-07-01"     # warm-up history for rolling features / encoder
LABEL_START = "2017-07-17"       # FY 2074/75 start: first session used as a training target
MIN_ROWS_PER_STOCK = 120
HOLD_SESSIONS = 10               # max holding period in trading sessions after the buy session
TARGET_PCT = 0.05                # take-profit (the +5% objective)
STOP_PCT = 0.05                  # stop / downside barrier
SETTLEMENT_SESSIONS = 2          # T+2
CIRCUIT_PCT = 0.095              # ~10% daily price band; >=9.5% counts as circuit hit
ADJ_BAND = 0.11                  # an open beyond +/-11% of the previous close is a price reset, not a trade
WIDE_BAND_FROM, WIDE_ADJ_BAND = "2026-04-20", 0.16   # NEPSE widened the daily price band to +/-15% on this day
OFFICIAL_MIN_MOVE = 0.005         # official previous close this far below our close = bonus / right adjustment
REL_TOP, REL_BOT = 0.70, 0.30    # day-percentile cut-offs for the relative target
USE_MARKET_INPUTS = False        # see module docstring, point 3

H = HOLD_SESSIONS
LABEL, REL_LABEL = f"Label_{H}", f"Rel_{H}"
TRADE_RET, FWD_RET, EXIT_OFFSET = f"Trade_Ret_{H}", f"Fwd_Ret_{H}", f"Exit_Offset_{H}"
TARGETS = [LABEL, REL_LABEL]
LABEL_CLASSES = ["DOWN", "NONE", "UP"]
REL_CLASSES = ["BOT", "MID", "TOP"]

STOCK_INPUTS = [
    # price / volatility
    "Log_Return", "Gap_Return", "Intraday_Return", "NATR", "RVol_10", "RVol_Ratio_10_60", "BB_Width_Rank_120",
    "Norm_Dist_MA10", "Norm_Dist_MA20", "Norm_Dist_MA50", "Dist_MA50", "MA20_Slope_5",
    "ROC_3", "ROC_5", "ROC_10", "ROC_20", "ROC_60", "Norm_Momentum_5", "RSI_3", "RSI_5", "RSI_14",
    # candle shape
    "Body_Ratio", "Upper_Shadow_Ratio", "Lower_Shadow_Ratio", "Close_Location", "NR7",
    # breakout / range position / reversal
    "Breakout_Strength", "Range_Compression", "Dist_High_20", "Dist_High_60", "Dist_High_250", "Dist_Low_60",
    "DD_Close_20", "Up_From_Low_10", "At_Low_20", "New_High_20", "New_Highs_5", "Down_Streak", "Up_Streak",
    "Upper_Circuit", "Lower_Circuit", "Upper_Circuits_10", "Max_Ret_10", "Sessions_Since_Prev_Trade",
    # volume / accumulation / liquidity
    "Volume_Spike", "Volume_DryUp", "Volume_ZScore", "Volume_Ratio_5_60", "CMF", "Up_Vol_Share_10",
    "Down_Vol_Share_5", "Log_Turnover", "Turnover_Ratio_5_20", "Liquidity_Adjusted_Return", "Amihud_20",
    # the stock's own record of +5% moves (known on the signal day)
    "Past_UP_Rate_60",
]
RANK_INPUTS = [  # percentile among all stocks that day: comparable across bull and bear markets
    "R_ROC_5", "R_ROC_20", "R_ROC_60", "R_NATR", "R_Volume_Spike", "R_Log_Turnover", "R_Dist_High_60",
    "R_RSI_14", "R_Volume_Ratio_5_60", "R_DD_Close_20", "R_ROC_20_In_Sector",
    "Rel_Strength", "Rel_Strength_5", "Norm_Rel_Strength", "Rel_Sector_Strength", "Rel_Sector_Strength_5",
]
SECTOR_INPUTS = [
    "Sector_Return", "Sector_Ret_5", "Sector_Ret_20", "Sector_Breadth", "Sector_Breadth_5",
    "Sector_Turnover_Share", "Sector_Turnover_Rotation", "Sector_Rank_5", "Sector_Rank_20",
]
MARKET_INPUTS = [  # computed and saved for the scanner's market panel; model inputs only if USE_MARKET_INPUTS
    "Mkt_Return", "Mkt_Ret_5", "Mkt_Ret_20", "Mkt_Breadth", "Mkt_Breadth_5",
    "Mkt_Turnover_Z20", "Mkt_Turnover_Ratio_5_20", "Mkt_Turnover_Chg",
    "Mkt_Up_Turnover_Share", "Mkt_Upper_Circuit_Share",
]
MARKET_PANEL = MARKET_INPUTS + ["M_DD_20", "M_DD_60", "M_Pct_Above_MA50", "M_Pct_RSI30", "M_Pct_At_Low20"]

# Single source of truth for model inputs (imported by training, the benchmark and the scanner)
FEATURE_SPEC = {
    "static_categoricals": ["Stock", "Sector"],
    # Deterministic for the decoder (buy) session -> TFT known-future inputs
    "time_varying_known_categoricals": ["Week_Position", "BS_Month", "Fiscal_Quarter"],
    "time_varying_known_reals": [
        "Is_Week_Last", "Gap_Prev_Days", "Gap_Next_Days",
        "BS_Month_Sin", "BS_Month_Cos", "Days_To_FQ_End", "Days_Since_FQ_End",
    ],
    "time_varying_unknown_categoricals": ["Vol_Regime", "Trend_Regime", "Liquidity_Tier"],
    "time_varying_unknown_reals": STOCK_INPUTS + RANK_INPUTS + SECTOR_INPUTS
                                  + (MARKET_INPUTS if USE_MARKET_INPUTS else []),
}
f32 = np.float32


# -------------------------------------------------------------
# 1. LOAD, CLEAN, ADJUST
# -------------------------------------------------------------
def read_official_prices(path):
    """NEPSE's daily price file (Stock, published_date, open, high, low, close, per_change, traded_quantity)."""
    from pathlib import Path
    if not path or not Path(path).exists():
        return None
    return _read_official(str(path)).copy()


@functools.lru_cache(maxsize=2)
def _read_official(path):
    o = pd.read_csv(path, usecols=["Stock", "published_date", "open", "high", "low", "close", "per_change",
                                   "traded_quantity"])
    o["Date"] = pd.to_datetime(o["published_date"]).dt.normalize()
    o["Stock"] = o["Stock"].astype(str).str.strip()
    return o.drop(columns="published_date").sort_values(["Stock", "Date"]).drop_duplicates(["Stock", "Date"], keep="last")


def load_and_clean_data(file_path, start_date=FEATURE_START, official_path=None):
    """
    Raw OHLCV per stock and session. If NEPSE's official price file is available, its rows replace the raw
    file up to the official file's last date (same stocks): the raw export has shifted dates (19% of 2022 rows
    carry the previous session's prices), missing sessions and a few non-trading days in 2021-2023.
    After the official file ends, the raw file is used (so daily updates still flow in).
    """
    print("  -> Loading raw data...")
    df = pd.read_csv(file_path, sep=None, thousands=",", engine="python", on_bad_lines="warn")
    df.columns = df.columns.str.strip().str.replace(" ", "")
    if "Date" not in df.columns or "Stock" not in df.columns:
        raise ValueError("CSV must contain 'Date' and 'Stock' columns.")

    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df["Stock"] = df["Stock"].astype(str).str.strip()
    df["Sector"] = (df["Sector"] if "Sector" in df.columns else "Unknown")
    df["Sector"] = df["Sector"].fillna("Unknown").astype(str).str.strip()

    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        if df[col].dtype == "object" or str(df[col].dtype) in ("str", "string"):
            df[col] = df[col].astype(str).str.replace(",", "").str.strip()
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric_cols)
    off = read_official_prices(official_path)
    if off is not None:
        cut = off["Date"].max()
        sector = df.sort_values("Date").groupby("Stock")["Sector"].last()
        o = off[off["Stock"].isin(sector.index)].rename(columns={"open": "Open", "high": "High", "low": "Low",
                                                                  "close": "Close", "traded_quantity": "Volume"})
        o = o.assign(Sector=o["Stock"].map(sector))[["Stock", "Sector", "Date"] + numeric_cols]
        # official rows replace raw rows from the stock's first official date to the cut-off; stocks the official
        # file lacks (e.g. merged / delisted microfinance) keep their raw rows, so the universe does not shrink
        o_first = df["Stock"].map(o.groupby("Stock")["Date"].min())
        replaced = o_first.notna() & (df["Date"] >= o_first) & (df["Date"] <= cut)
        df = pd.concat([o, df[~replaced]], ignore_index=True)
        # up to the cut-off the official file defines the trading calendar: raw rows dated on other days are errors
        off_day = (df["Date"] > cut) | df["Date"].isin(set(off["Date"]))
        print(f"  -> Prices to {cut.date()} from NEPSE's official file ({len(o):,} rows replace {int(replaced.sum()):,} "
              f"raw rows of {o['Stock'].nunique()} stocks); other stocks and later sessions from the raw file; "
              f"{int((~off_day).sum())} raw rows on non-trading days dropped")
        df = df[off_day]
    df = df[(df["High"] >= df["Low"]) & (df["Open"] > 0) & (df["Close"] > 0) & (df["Volume"] >= 0)]

    if start_date:
        df = df[df["Date"] >= pd.Timestamp(start_date)]

    # One row per (Stock, Date); latest sector label wins
    df = df.sort_values(["Stock", "Date"]).drop_duplicates(["Stock", "Date"], keep="last")
    df["Sector"] = df.groupby("Stock")["Sector"].transform("last")
    return df.reset_index(drop=True)


def adj_band(dates):
    """Open gap beyond which a move cannot come from trading (daily band 10%, 15% from WIDE_BAND_FROM)."""
    return np.where(pd.DatetimeIndex(dates) >= pd.Timestamp(WIDE_BAND_FROM), WIDE_ADJ_BAND, ADJ_BAND)


def official_adjustments(path):
    """
    Adjustment events from NEPSE's official previous close. NEPSE publishes a daily % change measured
    from an official previous close, which it lowers on the book-closure date of a bonus / right issue.
    So  factor = official previous close / actual previous close = close / (1 + %change) / previous close.
    Returns Stock, Date, Factor (Factor < 1 for bonus / right; > 1 only kept with a gap beyond ADJ_BAND).
    """
    o = read_official_prices(path)
    if o is None:
        return None
    o = o.dropna(subset=["close", "per_change"])
    pc = o.groupby("Stock")["close"].shift(1)
    o["Factor"] = o["close"] / (1 + o["per_change"] / 100) / pc
    placeholder = (o["per_change"] == 0) & (o["close"] != pc)          # "0.00" written for unknown change
    gap = o["open"] / pc - 1
    down = o["Factor"].between(0.2, 1 - OFFICIAL_MIN_MOVE)
    up = (o["Factor"] > 1 + OFFICIAL_MIN_MOVE) & (gap.abs() > adj_band(o["Date"]))
    keep = ~placeholder & (down | up)
    ev = o.loc[keep, ["Stock", "Date", "Factor"]].reset_index(drop=True)
    ev.attrs["last_date"] = o["Date"].max()
    return ev


def adjust_corporate_actions(df, official_path=None):
    """
    Back-adjust O/H/L/C and volume for price resets (bonus / right shares, mergers).
    1. Official events (NEPSE previous close, see official_adjustments) of any size. An event on a day
       missing from our file is applied to the stock's next row within 10 days.
    2. Other days: a session opening beyond +/-ADJ_BAND of the previous close is a reset (the 10% daily
       band makes that impossible through trading; 16% from WIDE_BAND_FROM); factor = Open / previous close.
    All earlier prices are multiplied by the factor so the series is continuous; the latest prices are
    never changed.
    """
    df = df.sort_values(["Stock", "Date"]).reset_index(drop=True)
    pc = df.groupby("Stock")["Close"].shift(1)
    fac = pd.Series(1.0, index=df.index)
    src = pd.Series("", index=df.index)
    off = official_adjustments(official_path)
    if off is not None and len(off):
        rows = df[["Stock", "Date"]].assign(row=df.index, App_Date=df["Date"]).sort_values("Date")
        m = pd.merge_asof(off.sort_values("Date"), rows, on="Date", by="Stock", direction="forward",
                          tolerance=pd.Timedelta(days=10)).dropna(subset=["row"])
        m = m[pc.loc[m["row"].astype(int)].notna().to_numpy()]          # needs a previous row to adjust
        f = m.groupby(m["row"].astype(int))["Factor"].prod()
        fac.loc[f.index] = f.to_numpy()
        src.loc[f.index] = "official previous close"
    gap = df["Open"] / pc - 1
    by_gap = (gap.abs() > adj_band(df["Date"])) & (src == "")
    fac[by_gap] = (df["Open"] / pc)[by_gap]
    src[by_gap] = "open gap > band"
    ev = src != ""
    adj = fac.groupby(df["Stock"]).transform(lambda s: s[::-1].cumprod()[::-1].shift(-1).fillna(1.0))
    df["Raw_Close"] = df["Close"]
    for c in ("Open", "High", "Low", "Close"):
        df[c] = df[c] * adj
    df["Volume"] = df["Volume"] / adj
    events = df.loc[ev, ["Stock", "Date"]].assign(Factor=fac[ev].round(4).to_numpy(), Source=src[ev].to_numpy())
    if off is not None:
        events.attrs["official_last_date"] = off.attrs.get("last_date")
    return df, events


# -------------------------------------------------------------
# helpers (all per-stock, past-only)
# -------------------------------------------------------------
def _roll(s, keys, window, func, min_periods=None, **kw):
    r = s.groupby(keys).rolling(window, min_periods=min_periods or window)
    r = getattr(r, func)(**kw)
    return r.reset_index(level=0, drop=True).sort_index()


def _ewm_mean(s, keys, span):
    r = s.groupby(keys).ewm(span=span, min_periods=span).mean()
    return r.reset_index(level=0, drop=True).sort_index()


def _tercile(rank_pct):
    return pd.cut(rank_pct.fillna(0.5), bins=[-0.01, 0.33, 0.67, 1.01], labels=["0", "1", "2"]).astype(str)


def _streak(flag, keys):
    """Length of the current run of True values, per stock."""
    flag = flag.astype(int)
    return flag.groupby([keys, (flag == 0).groupby(keys).cumsum()]).cumsum().astype(f32)


# -------------------------------------------------------------
# 2. STOCK FEATURES
# -------------------------------------------------------------
def add_stock_features(df):
    k = df["Stock"]
    g = df.groupby("Stock", group_keys=False)
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    df["Prev_Close"] = g["Close"].shift(1)
    df["Log_Return"] = np.log(c / df["Prev_Close"]).astype(f32)
    df["Gap_Return"] = np.log(df["Open"] / df["Prev_Close"]).astype(f32)
    df["Intraday_Return"] = np.log(c / df["Open"]).astype(f32)
    df["Sessions_Since_Prev_Trade"] = g["Session_Idx"].diff().astype(f32)
    ret = df["Log_Return"]

    # ATR / volatility state
    tr = pd.concat([h - l, (h - df["Prev_Close"]).abs(), (l - df["Prev_Close"]).abs()], axis=1).max(axis=1)
    df["ATR20"] = _roll(tr, k, 20, "mean")
    df["NATR"] = (df["ATR20"] / c).astype(f32)
    df["Vol_Regime"] = _tercile(_roll(df["NATR"], k, 60, "rank", min_periods=20, pct=True))
    rv10 = _roll(ret, k, 10, "std")
    df["RVol_10"] = rv10.astype(f32)
    df["RVol_Ratio_10_60"] = (rv10 / (_roll(ret, k, 60, "std", min_periods=20) + 1e-8)).clip(0, 5).astype(f32)

    # Trend
    ma10, ma20, ma50 = _roll(c, k, 10, "mean"), _roll(c, k, 20, "mean"), _roll(c, k, 50, "mean")
    atr = df["ATR20"] + 1e-8
    df["Norm_Dist_MA10"] = ((c - ma10) / atr).astype(f32)
    df["Norm_Dist_MA20"] = ((c - ma20) / atr).astype(f32)
    df["Norm_Dist_MA50"] = ((c - ma50) / atr).astype(f32)
    df["Dist_MA50"] = (c / ma50 - 1.0).astype(f32)
    df["MA20_Slope_5"] = (ma20 / ma20.groupby(k).shift(5) - 1.0).astype(f32)
    df["Trend_Regime"] = (c > ma50).astype(int).astype(str)
    bbw = _roll(c, k, 20, "std") / (ma20 + 1e-8)
    df["BB_Width_Rank_120"] = _roll(bbw, k, 120, "rank", min_periods=40, pct=True).astype(f32)

    # Momentum
    for n in (3, 5, 10, 20, 60):
        df[f"ROC_{n}"] = np.log(c / g["Close"].shift(n)).astype(f32)
    df["Norm_Momentum_5"] = ((c - g["Close"].shift(5)) / atr).astype(f32)
    delta = g["Close"].diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    for n in (3, 5, 14):
        ag, al = _ewm_mean(gain, k, n), _ewm_mean(loss, k, n)
        df[f"RSI_{n}"] = (100 - 100 / (1 + ag / (al + 1e-8))).astype(f32)

    # Candle shape
    rng = (h - l).replace(0, 1e-8)
    df["Body_Ratio"] = ((c - df["Open"]).abs() / rng).astype(f32)
    df["Upper_Shadow_Ratio"] = ((h - np.maximum(df["Open"], c)) / rng).astype(f32)
    df["Lower_Shadow_Ratio"] = ((np.minimum(df["Open"], c) - l) / rng).astype(f32)
    df["Close_Location"] = ((c - l) / rng).astype(f32)
    df["NR7"] = ((h - l) <= _roll(h - l, k, 7, "min")).astype(f32)

    # Breakout / compression / range position / reversal
    max20, min20 = _roll(c, k, 20, "max"), _roll(c, k, 20, "min")
    df["Breakout_Strength"] = ((c - min20) / (max20 - min20 + 1e-8)).clip(0, 1).astype(f32)
    spread = (h - l) / c
    df["Range_Compression"] = (_roll(spread, k, 5, "mean") / (_roll(spread, k, 20, "mean") + 1e-8)).clip(0, 3).astype(f32)
    df["Dist_High_20"] = (c / _roll(h, k, 20, "max", min_periods=10) - 1.0).astype(f32)
    df["Dist_High_60"] = (c / _roll(h, k, 60, "max", min_periods=20) - 1.0).astype(f32)
    df["Dist_High_250"] = (c / _roll(h, k, 250, "max", min_periods=60) - 1.0).astype(f32)
    df["Dist_Low_60"] = (c / _roll(l, k, 60, "min", min_periods=20) - 1.0).astype(f32)
    max20c, min20c = _roll(c, k, 20, "max", min_periods=5), _roll(c, k, 20, "min", min_periods=5)
    df["DD_Close_20"] = (c / max20c - 1.0).astype(f32)
    df["Up_From_Low_10"] = (c / _roll(l, k, 10, "min", min_periods=3) - 1.0).astype(f32)
    df["At_Low_20"] = (c <= min20c * 1.01).astype(f32)
    df["New_High_20"] = (c >= max20c * 0.999).astype(f32)
    df["New_Highs_5"] = _roll(df["New_High_20"], k, 5, "sum").astype(f32)
    df["Down_Streak"] = _streak(ret < 0, k)
    df["Up_Streak"] = _streak(ret > 0, k)

    # Circuit behaviour (NEPSE ~10% daily band): operator / pump signature
    simple_ret = c / df["Prev_Close"] - 1.0
    df["Upper_Circuit"] = (simple_ret >= CIRCUIT_PCT).astype(f32)
    df["Lower_Circuit"] = (simple_ret <= -CIRCUIT_PCT).astype(f32)
    df["Upper_Circuits_10"] = _roll(df["Upper_Circuit"], k, 10, "sum").astype(f32)
    df["Max_Ret_10"] = _roll(ret, k, 10, "max").astype(f32)

    # Volume / accumulation / liquidity
    v20, v5 = _roll(v, k, 20, "mean"), _roll(v, k, 5, "mean")
    df["Volume_Spike"] = (v / (v20 + 1e-8)).astype(f32)
    df["Volume_DryUp"] = (v / (v5 + 1e-8)).astype(f32)
    df["Volume_ZScore"] = ((v - v20) / (_roll(v, k, 20, "std") + 1e-8)).clip(-3, 5).astype(f32)
    df["Volume_Ratio_5_60"] = (v5 / (_roll(v, k, 60, "mean", min_periods=20) + 1e-8)).clip(0, 20).astype(f32)
    mf = (((c - l) - (h - c)) / rng) * v
    df["CMF"] = (_roll(mf, k, 20, "sum") / (_roll(v, k, 20, "sum") + 1e-8)).clip(-1, 1).astype(f32)
    df["Up_Vol_Share_10"] = (_roll(v * (ret > 0), k, 10, "sum") / (_roll(v, k, 10, "sum") + 1e-8)).astype(f32)
    df["Down_Vol_Share_5"] = (_roll(v * (ret < 0), k, 5, "sum") / (_roll(v, k, 5, "sum") + 1e-8)).astype(f32)

    df["Turnover"] = c * v
    df["Log_Turnover"] = np.log1p(df["Turnover"]).astype(f32)
    df["Turnover_Ratio_5_20"] = (_roll(df["Turnover"], k, 5, "mean") /
                                 (_roll(df["Turnover"], k, 20, "mean") + 1e-8)).clip(0, 10).astype(f32)
    df["Liquidity_Adjusted_Return"] = (ret * df["Volume_Spike"]).astype(f32)
    df["Liquidity_Tier"] = _tercile(_roll(df["Turnover"], k, 60, "rank", min_periods=20, pct=True))
    df["Amihud_20"] = np.log1p(_roll(ret.abs() / (df["Turnover"] + 1.0), k, 20, "mean") * 1e9).astype(f32)
    return df


# -------------------------------------------------------------
# 3. MARKET, SECTOR AND CROSS-SECTIONAL CONTEXT (point-in-time)
# -------------------------------------------------------------
def add_context_features(df):
    valid = df["Log_Return"].notna()
    d = df[valid]
    up = (d["Log_Return"] > 0)

    mkt = pd.DataFrame({
        "Mkt_Return": d.groupby("Date")["Log_Return"].mean(),
        "Mkt_Breadth": up.groupby(d["Date"]).mean(),
        "Mkt_Turnover": d.groupby("Date")["Turnover"].sum(),
        "Mkt_Up_Turnover": d["Turnover"].where(up, 0.0).groupby(d["Date"]).sum(),
        "Mkt_Upper_Circuit_Share": d.groupby("Date")["Upper_Circuit"].mean(),
        "M_Pct_Above_MA50": (d["Norm_Dist_MA50"] > 0).groupby(d["Date"]).mean(),
        "M_Pct_RSI30": (d["RSI_14"] < 30).groupby(d["Date"]).mean(),
        "M_Pct_At_Low20": d.groupby("Date")["At_Low_20"].mean(),
    }).sort_index()
    log_to = np.log1p(mkt["Mkt_Turnover"])
    idx = mkt["Mkt_Return"].cumsum()
    mkt["Mkt_Ret_5"] = mkt["Mkt_Return"].rolling(5).sum()
    mkt["Mkt_Ret_20"] = mkt["Mkt_Return"].rolling(20).sum()
    mkt["Mkt_Breadth_5"] = mkt["Mkt_Breadth"].rolling(5).mean()
    mkt["Mkt_Turnover_Z20"] = ((log_to - log_to.rolling(20).mean()) / (log_to.rolling(20).std() + 1e-8)).clip(-4, 4)
    mkt["Mkt_Turnover_Ratio_5_20"] = mkt["Mkt_Turnover"].rolling(5).mean() / (mkt["Mkt_Turnover"].rolling(20).mean() + 1e-8)
    mkt["Mkt_Turnover_Chg"] = log_to.diff()
    mkt["Mkt_Up_Turnover_Share"] = mkt["Mkt_Up_Turnover"] / (mkt["Mkt_Turnover"] + 1e-8)
    mkt["M_DD_20"] = idx - idx.rolling(20).max()
    mkt["M_DD_60"] = idx - idx.rolling(60).max()
    mkt = mkt.drop(columns=["Mkt_Turnover", "Mkt_Up_Turnover"]).astype(f32)

    sec = pd.DataFrame({
        "Sector_Return": d.groupby(["Sector", "Date"])["Log_Return"].mean(),
        "Sector_Breadth": up.groupby([d["Sector"], d["Date"]]).mean(),
        "Sector_Turnover": d.groupby(["Sector", "Date"])["Turnover"].sum(),
    }).reset_index().sort_values(["Sector", "Date"])
    tot = sec.groupby("Date")["Sector_Turnover"].transform("sum")
    sec["Sector_Turnover_Share"] = sec["Sector_Turnover"] / (tot + 1e-8)
    gs = sec.groupby("Sector", group_keys=False)
    sec["Sector_Ret_5"] = gs["Sector_Return"].transform(lambda x: x.rolling(5).sum())
    sec["Sector_Ret_20"] = gs["Sector_Return"].transform(lambda x: x.rolling(20).sum())
    sec["Sector_Breadth_5"] = gs["Sector_Breadth"].transform(lambda x: x.rolling(5).mean())
    sec["Sector_Turnover_Rotation"] = (
        gs["Sector_Turnover_Share"].transform(lambda x: x.rolling(5).mean())
        / (gs["Sector_Turnover_Share"].transform(lambda x: x.rolling(20).mean()) + 1e-8)
    ).clip(0, 10)
    sd = sec.groupby("Date")
    sec["Sector_Rank_5"] = sd["Sector_Ret_5"].rank(pct=True)      # sector rotation: which sectors lead
    sec["Sector_Rank_20"] = sd["Sector_Ret_20"].rank(pct=True)
    sec = sec.drop(columns=["Sector_Turnover"])
    for col in sec.columns.difference(["Sector", "Date"]):
        sec[col] = sec[col].astype(f32)

    df = df.merge(mkt, left_on="Date", right_index=True, how="left")
    df = df.merge(sec, on=["Sector", "Date"], how="left")
    df = df.sort_values(["Stock", "Date"]).reset_index(drop=True)

    df["Rel_Strength"] = (df["Log_Return"] - df["Mkt_Return"]).astype(f32)
    df["Rel_Strength_5"] = (df["ROC_5"] - df["Mkt_Ret_5"]).astype(f32)
    df["Norm_Rel_Strength"] = (df["Rel_Strength"] / (df["NATR"] + 1e-8)).clip(-20, 20).astype(f32)
    df["Rel_Sector_Strength"] = (df["Log_Return"] - df["Sector_Return"]).astype(f32)
    df["Rel_Sector_Strength_5"] = (df["ROC_5"] - df["Sector_Ret_5"]).astype(f32)

    # Percentile among all stocks that day
    by_day = df.groupby("Date")
    for col in ("ROC_5", "ROC_20", "ROC_60", "NATR", "Volume_Spike", "Log_Turnover", "Dist_High_60", "RSI_14",
                "Volume_Ratio_5_60", "DD_Close_20"):
        df[f"R_{col}"] = by_day[col].rank(pct=True).astype(f32)
    df["R_ROC_20_In_Sector"] = df.groupby(["Date", "Sector"])["ROC_20"].rank(pct=True).astype(f32)
    return df


# -------------------------------------------------------------
# 4. LABELS
# -------------------------------------------------------------
def compute_trade_labels(df, n_sessions, h=HOLD_SESSIONS, target=TARGET_PCT, stop=STOP_PCT,
                         settle=SETTLEMENT_SESSIONS):
    """
    Adds, per buy row (NaN while the 10-session window is still open):
      Label_h       UP / NONE / DOWN (first touch of +target / -stop in sessions b+settle .. b+h)
      Trade_Ret_h   realised return of that trade (target / stop / gap open / last close)
      Exit_Offset_h sessions from the buy session to the exit
      Fwd_Ret_h     mean close over the sell window / entry - 1  ("how much did it rise in 3-10 sessions")
      Rel_h         TOP / MID / BOT by Fwd_Ret percentile among all stocks bought that day
    """
    codes, _ = pd.factorize(df["Stock"])
    sess = df["Session_Idx"].to_numpy()
    S = codes.max() + 1

    def dense(col):
        m = np.full((S, n_sessions + h + 1), np.nan)
        m[codes, sess] = df[col].to_numpy(dtype=float)
        return m

    O, Hi, Lo, C = dense("Open"), dense("High"), dense("Low"), dense("Close")
    entry = df["Open"].to_numpy(dtype=float)
    up_lvl, dn_lvl = entry * (1 + target), entry * (1 - stop)

    resolved = np.zeros(len(sess), dtype=bool)
    label = np.full(len(sess), "NONE", dtype=object)
    ret = np.full(len(sess), np.nan)
    exit_off = np.full(len(sess), float(h))
    last_close = df["Close"].to_numpy(dtype=float).copy()
    win_closes = []
    for kk in range(1, h + 1):
        hk, lk, ok_, ck = Hi[codes, sess + kk], Lo[codes, sess + kk], O[codes, sess + kk], C[codes, sess + kk]
        last_close = np.where(np.isnan(ck), last_close, ck)
        if kk < settle:
            continue
        win_closes.append(ck)
        hit_up, hit_dn = hk >= up_lvl, lk <= dn_lvl
        both = hit_up & hit_dn
        gap_up, gap_dn = ok_ >= up_lvl, ok_ <= dn_lvl
        new_up = ~resolved & ((hit_up & ~hit_dn) | (both & gap_up))
        new_dn = ~resolved & ((hit_dn & ~hit_up) | (both & ~gap_up))
        label[new_up] = "UP"
        ret[new_up] = np.where(gap_up[new_up], ok_[new_up] / entry[new_up] - 1, target)
        label[new_dn] = "DOWN"
        ret[new_dn] = np.where(gap_dn[new_dn], ok_[new_dn] / entry[new_dn] - 1, -stop)
        exit_off[new_up | new_dn] = kk
        resolved |= new_up | new_dn

    ret[~resolved] = last_close[~resolved] / entry[~resolved] - 1
    fwd = np.nanmean(np.stack(win_closes, axis=1), axis=1) / entry - 1
    fwd = np.where(np.isnan(fwd), ret, fwd)     # stock did not trade in the sell window: use its last close
    incomplete = (sess + h) >= n_sessions
    label[incomplete] = np.nan
    for arr in (ret, exit_off, fwd):
        arr[incomplete] = np.nan

    df[LABEL] = label
    df[TRADE_RET] = ret.astype(f32)
    df[EXIT_OFFSET] = exit_off.astype(f32)
    df[FWD_RET] = fwd.astype(f32)
    pct = df.groupby("Date")[FWD_RET].rank(pct=True)
    rel = np.where(pct >= REL_TOP, "TOP", np.where(pct <= REL_BOT, "BOT", "MID")).astype(object)
    rel[pct.isna().to_numpy()] = np.nan
    df[REL_LABEL] = rel
    return df


def add_label_history_features(df, h=HOLD_SESSIONS):
    """The stock's own hit rate of +5%-first over its last 60 resolved trades (known on the signal day)."""
    up = (df[LABEL] == "UP").astype(float).where(df[LABEL].notna())
    df["Past_UP_Rate_60"] = up.groupby(df["Stock"]).transform(
        lambda s: s.shift(h + 1).rolling(60, min_periods=20).mean()).astype(f32)
    return df


# -------------------------------------------------------------
# 5. MAIN PIPELINE
# -------------------------------------------------------------
def build_tft_feature_pipeline(file_path, holidays_path=None, prev_close_path=None):
    print("[1/6] Loading and cleaning raw price data...")
    df = load_and_clean_data(file_path, official_path=prev_close_path)
    df, events = adjust_corporate_actions(df, prev_close_path)
    n_off = int((events["Source"] == "official previous close").sum())
    last = events.attrs.get("official_last_date")
    print(f"  -> Price resets adjusted: {len(events)} ({int((events.Factor < 1).sum())} downward, e.g. bonus/right); "
          f"{n_off} from NEPSE's official previous close"
          + (f" (data to {pd.Timestamp(last).date()})" if last is not None else " (file not found: gap rule only)")
          + f", {len(events) - n_off} from open gaps beyond the daily band")

    # Market session calendar from ALL trading dates (before filtering stocks)
    sessions = pd.DatetimeIndex(sorted(df["Date"].unique()))
    cal = nc.calendar_features(sessions, next_session_after_last=nc.next_sessions(
        sessions, 1, nc.load_holidays(holidays_path))[0])
    df = df.merge(cal, left_on="Date", right_index=True, how="left")

    df = df.groupby("Stock").filter(lambda x: len(x) >= MIN_ROWS_PER_STOCK)
    df = df.sort_values(["Stock", "Date"]).reset_index(drop=True)
    print(f"  -> {df['Stock'].nunique()} stocks, {len(sessions)} sessions "
          f"({sessions[0].date()} .. {sessions[-1].date()}), active weekdays now: "
          f"{[pd.Timestamp(2024, 1, 1 + d).day_name()[:3] for d in nc.active_weekdays(sessions)]}")

    print("[2/6] Stock price, volatility, momentum, volume features...")
    df = add_stock_features(df)

    print("[3/6] Market, sector and cross-sectional rank features...")
    df = add_context_features(df)

    print(f"[4/6] Labels: +{TARGET_PCT:.0%} before -{STOP_PCT:.0%}, entry next open, "
          f"sell window T+{SETTLEMENT_SESSIONS} .. {HOLD_SESSIONS} sessions; relative label by day")
    df = compute_trade_labels(df, n_sessions=len(sessions))
    df["Signal_Date"] = df.groupby("Stock")["Date"].shift(1)

    print("[5/6] Label-history features...")
    df = add_label_history_features(df)

    print("[6/6] Final cleanup...")
    feature_cols = FEATURE_SPEC["time_varying_unknown_reals"] + FEATURE_SPEC["time_varying_known_reals"]
    df = df.replace([np.inf, -np.inf], np.nan)
    df["Past_UP_Rate_60"] = df["Past_UP_Rate_60"].fillna(df["Past_UP_Rate_60"].median())  # new listings
    df = df.dropna(subset=feature_cols).reset_index(drop=True)   # labels may stay NaN (latest rows)
    for col in (FEATURE_SPEC["static_categoricals"] + FEATURE_SPEC["time_varying_unknown_categoricals"]
                + FEATURE_SPEC["time_varying_known_categoricals"]):
        df[col] = df[col].astype(str)

    keep = (["Date", "Signal_Date", "Session_Idx", "Open", "High", "Low", "Close", "Raw_Close", "Volume"]
            + FEATURE_SPEC["static_categoricals"]
            + FEATURE_SPEC["time_varying_known_categoricals"] + FEATURE_SPEC["time_varying_known_reals"]
            + FEATURE_SPEC["time_varying_unknown_categoricals"] + FEATURE_SPEC["time_varying_unknown_reals"]
            + [c for c in MARKET_PANEL if c not in FEATURE_SPEC["time_varying_unknown_reals"]]
            + [LABEL, REL_LABEL, TRADE_RET, FWD_RET, EXIT_OFFSET])
    return df[keep]


def label_report(df):
    lab = df[(df["Date"] >= pd.Timestamp(LABEL_START)) & df[LABEL].notna()]
    vc, rc = lab[LABEL].value_counts(normalize=True), lab[REL_LABEL].value_counts(normalize=True)
    return (f"  -> {LABEL}: " + "  ".join(f"{c}={vc.get(c, 0):.3f}" for c in LABEL_CLASSES)
            + f"  (labelled rows {len(lab):,})\n  -> {REL_LABEL}: "
            + "  ".join(f"{c}={rc.get(c, 0):.3f}" for c in REL_CLASSES)
            + f"\n  -> model inputs: {len(FEATURE_SPEC['time_varying_unknown_reals'])} time-varying reals, "
              f"market-level inputs {'ON' if USE_MARKET_INPUTS else 'OFF'}")


if __name__ == "__main__":
    out = build_tft_feature_pipeline("transactions.csv")
    out.to_csv("tft_features_v5.csv", index=False)
    print(f"\n[+] {len(out):,} rows / {out['Stock'].nunique()} stocks -> tft_features_v5.csv")
    print(label_report(out))

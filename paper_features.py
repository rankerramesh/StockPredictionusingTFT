"""
Model inputs for the TFT paper (feature set v6). Built from the same adjusted prices as v5; the live random-forest
system keeps using tft_features_v5.csv, which this script does not touch.

Changes from v5, each from the input review of 2026-12-07 (training years only) or the cut-off look-ahead audit:
  1. Calendar inputs describe the SCHEDULED next session (weekly pattern known on the signal day). v5 used the
     realised date of the next session, which includes closures not announced in advance.
  2. No stock filter that uses the whole sample (v5 kept stocks with >= 120 rows in the full file, so whether a
     stock entered a day's ranks depended on its future).
  3. Past-only fills (v5 filled the past hit rate with the median of the whole sample).
  4. Consistent OHLC (High >= Open, Close >= Low); candle ratios only when the day's range is at least 0.1% of the
     close (v5 divided by ranges near zero: kurtosis up to 63,000); NR7 on rounded ranges (no float ties).
  5. Inputs whose yearly median drifts by more than 0.45 SD over the training years are replaced by their daily
     rank among all stocks (NATR, RVol_10, Log_Turnover, Amihud_20, Dist_High_250, past hit rate).
  6. Positive heavy-tailed inputs are log-transformed; one input of each pair with |Spearman| >= 0.9 is dropped.
     The moving-average distance inputs (near-copies of PPO) are left to the momentum block, so the two TFT
     variants see the same trend information, once in rupees (MACD) and once in percent (PPO).
  7. Added: MFI_14, the trading-week type (Sun-Thu / Mon-Fri, announced in advance), the MACD block (in each day's
     own rupees, so a later bonus does not change it) and the PPO block.
  8. Targets for the paper's trade: +8% before -5% within 20 sessions from T+2 (as rf_breakout.py, but exact
     ties at a barrier count as hits), and the relative target (the trade's return in the top / middle /
     bottom 30% of all stocks bought that day).
  9. Every threshold and rank is computed with a 1e-9 tolerance or on rounded values, so a later bonus,
     which rescales old prices by a hair, cannot flip an exact tie (found by the audit).

Run:   py -3.12 paper_features.py                 -> tft_features_v6.csv.gz
       py -3.12 paper_features.py --audit         -> also rebuilds from data cut at 2023-06-30 and checks that no
                                                     input of an earlier day changes (look-ahead test)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import nepse_calendar as nc
import rf_breakout as rb
import short_term_data_prep as dp
from paper_feature_lists import (BASE_REALS, EVAL_COLS, KNOWN_CATS, KNOWN_REALS, MACD_BLOCK, OUT_NAME,
                                 PPO_BLOCK, REL_TARGET, STATIC_CATS, TARGET, UNKNOWN_CATS)
from pipeline_config import PipelineConfig

f32 = np.float32
REL_TOP, REL_BOT = 0.70, 0.30
EPS = 1e-9          # tolerance for exact ties (a later bonus rescales old prices by a hair)


def week_start(d):
    return d - pd.Timedelta(days=(d.dayofweek + 1) % 7)            # Sunday-anchored week, as in nepse_calendar


def next_weekday(d, weekdays):
    s = d + pd.Timedelta(days=1)
    while s.dayofweek not in weekdays:
        s += pd.Timedelta(days=1)
    return s


def scheduled_calendar(sessions):
    """
    Calendar inputs of each session as SCHEDULED from the previous session: the next weekday of the weekly pattern
    seen over the last 20 sessions. Everything here is known after the close of the previous session.
    """
    sessions = pd.DatetimeIndex(sessions)
    real_pos = nc.calendar_features(sessions)["Week_Position"].to_numpy()
    rows = []
    for i, d in enumerate(sessions):
        wd = set(nc.active_weekdays(sessions[:max(i, 1)]))
        if i == 0:
            prev, sched, pos = d - pd.Timedelta(days=1), d, 1
        else:
            prev = sessions[i - 1]
            sched = next_weekday(prev, wd)
            pos = int(real_pos[i - 1]) + 1 if week_start(sched) == week_start(prev) else 1
        after = next_weekday(sched, wd)
        rows.append((d, sched, (sched - prev).days, (after - sched).days, int(week_start(after) != week_start(sched)),
                     min(pos, 6), "SunThu" if 6 in wd else "MonFri"))
    cal = pd.DataFrame(rows, columns=["Date", "Sched_Date", "Sched_Gap_Prev_Days", "Sched_Gap_Next_Days",
                                      "Sched_Is_Week_Last", "Sched_Week_Position", "Week_Regime"])
    sd = pd.DatetimeIndex(cal["Sched_Date"])
    bsm = nc.bs_month(sd)
    cal["BS_Month"], cal["Fiscal_Quarter"] = bsm, nc.fiscal_quarter(bsm)
    cal["BS_Month_Sin"] = np.sin(2 * np.pi * (bsm - 1) / 12)
    cal["BS_Month_Cos"] = np.cos(2 * np.pi * (bsm - 1) / 12)
    ends = nc._fq_end_dates(sd.min().year, sd.max().year)
    pos = np.searchsorted(ends.values, sd.values, side="left")
    cal["Days_To_FQ_End"] = (ends.values[pos] - sd.values).astype("timedelta64[D]").astype(float)
    cal["Days_Since_FQ_End"] = (sd.values - ends.values[np.maximum(pos - 1, 0)]).astype("timedelta64[D]").astype(float)
    cal["Session_Idx"] = np.arange(len(sessions), dtype=np.int64)
    return cal


def trade_outcomes(df, n_sess):
    """
    rf_breakout.trade_outcomes (+8% / -5% from T+2, exit at the close of buy+20, stops on lower-circuit days fill at
    that close), with every barrier compared within a relative tolerance of 1e-9, so exact ties do not flip when a
    later bonus rescales the prices.
    """
    T, S_, settle, hold = rb.TARGET, rb.STOP, rb.SETTLE, rb.HOLD
    codes, b, e = df["code"].to_numpy(), df["Session_Idx"].to_numpy(), df["Open"].to_numpy(float)
    S, W = codes.max() + 1, n_sess + hold + 2

    def dense(col):
        m = np.full((S, W), np.nan)
        m[codes, b] = df[col].to_numpy(float)
        return m
    O, Hh, Ll, Cc = dense("Open"), dense("High"), dense("Low"), dense("Close")
    Cf = pd.DataFrame(Cc).ffill(axis=1).to_numpy()
    Pc = np.concatenate([np.full((S, 1), np.nan), Cf[:, :-1]], axis=1)
    n = len(df)
    up_t, dn_t = e * (1 + T) * (1 - EPS), e * (1 - S_) * (1 + EPS)
    lab = np.full(n, "NONE", dtype=object)
    alive, ret, xoff = np.ones(n, bool), np.full(n, np.nan), np.full(n, float(hold))
    for k in range(settle, hold + 1):
        o, h, l, c, pc = (M[codes, b + k] for M in (O, Hh, Ll, Cc, Pc))
        with np.errstate(invalid="ignore", divide="ignore"):
            circ = (c / pc - 1) <= -0.09 + EPS
            hu, hd, gu, gd = h >= up_t, l <= dn_t, o >= up_t, o <= dn_t
        nu = alive & ((hu & ~hd) | (hu & hd & gu))
        nd = alive & ((hd & ~hu) | (hu & hd & ~gu))
        ret[nu] = np.where(gu[nu], o[nu] / e[nu] - 1, T)
        ret[nd] = np.where(gd[nd], o[nd] / e[nd] - 1, np.where(circ[nd], np.minimum(c[nd] / e[nd] - 1, -S_), -S_))
        lab[nu], lab[nd] = "UP", "DOWN"
        xoff[nu | nd] = k
        alive &= ~(nu | nd)
    ret[alive] = Cf[codes, b + hold][alive] / e[alive] - 1
    incomplete = (b + hold) >= n_sess
    ret[incomplete], xoff[incomplete] = np.nan, np.nan
    lab[incomplete] = None
    return lab, ret, xoff


def build(tx_path, official_path, verbose=True):
    t0 = time.time()
    log = (lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)) if verbose else (lambda *a: None)
    df = dp.load_and_clean_data(tx_path, official_path=official_path)
    df, events = dp.adjust_corporate_actions(df, official_path)
    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    sessions = pd.DatetimeIndex(sorted(df["Date"].unique()))
    df = df.merge(scheduled_calendar(sessions), on="Date", how="left")
    df = df.sort_values(["Stock", "Date"]).reset_index(drop=True)     # no stock filter (see point 2)
    log(f"prices: {df['Stock'].nunique()} stocks, {len(sessions)} sessions, {len(events)} price resets adjusted")

    df = dp.add_stock_features(df)
    k = df["Stock"]
    c, o, h, l = df["Close"], df["Open"], df["High"], df["Low"]
    rng = h - l
    ok = rng >= 0.001 * c
    safe = rng.where(ok, 1.0)
    df["Body_Ratio"] = np.where(ok, (c - o).abs() / safe, 0.0).clip(0, 1).astype(f32)
    df["Upper_Shadow_Ratio"] = np.where(ok, (h - np.maximum(o, c)) / safe, 0.0).clip(0, 1).astype(f32)
    df["Lower_Shadow_Ratio"] = np.where(ok, (np.minimum(o, c) - l) / safe, 0.0).clip(0, 1).astype(f32)
    df["Close_Location"] = np.where(ok, (c - l) / safe, 0.5).clip(0, 1).astype(f32)
    rr = (rng / c).round(6)
    df["NR7"] = (rr <= dp._roll(rr, k, 7, "min")).astype(f32)
    # threshold flags as ratios with a tolerance (v5 compared rescaled prices, so exact ties could flip)
    sret = c / df["Prev_Close"] - 1
    df["Upper_Circuit"] = (sret >= dp.CIRCUIT_PCT - EPS).astype(f32)
    df["Lower_Circuit"] = (sret <= -dp.CIRCUIT_PCT + EPS).astype(f32)
    df["Upper_Circuits_10"] = dp._roll(df["Upper_Circuit"], k, 10, "sum").astype(f32)
    max20c, min20c = dp._roll(c, k, 20, "max", min_periods=5), dp._roll(c, k, 20, "min", min_periods=5)
    df["At_Low_20"] = (c / min20c <= 1.01 + EPS).astype(f32)
    df["New_High_20"] = (c / max20c >= 0.999 - EPS).astype(f32)
    df["New_Highs_5"] = dp._roll(df["New_High_20"], k, 5, "sum").astype(f32)
    df["Trend_Regime"] = (c / dp._roll(c, k, 50, "mean") - 1 > EPS).astype(int).astype(str)
    bbw = (dp._roll(c, k, 20, "std") / dp._roll(c, k, 20, "mean")).round(10)
    df["BB_Width_Rank_120"] = dp._roll(bbw, k, 120, "rank", min_periods=40, pct=True).astype(f32)
    df = dp.add_context_features(df)
    k = df["Stock"]
    g = df.groupby("Stock", sort=False)

    # phase 2 indicators
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    mf = tp * df["Volume"]
    d_tp = tp / tp.groupby(k, sort=False).shift(1) - 1          # relative change: a zero change stays zero
    pos = dp._roll(mf.where(d_tp > EPS, 0.0), k, 14, "sum")
    neg = dp._roll(mf.where(d_tp < -EPS, 0.0), k, 14, "sum")
    df["MFI_14"] = np.where(neg > 0, 100 - 100 / (1 + pos / neg.where(neg > 0, 1.0)), 100.0).astype(f32)
    df.loc[pos.isna() | neg.isna(), "MFI_14"] = np.nan
    e12 = g["Close"].transform(lambda x: x.ewm(span=12, adjust=False, min_periods=12).mean())
    e26 = g["Close"].transform(lambda x: x.ewm(span=26, adjust=False, min_periods=26).mean())
    macd = e12 - e26
    macd_sig = macd.groupby(k, sort=False).transform(lambda x: x.ewm(span=9, adjust=False, min_periods=9).mean())
    hist = macd - macd_sig
    asof = df["Raw_Close"] / df["Close"]       # adjusted rupees -> that day's own rupees (no later bonus inside)
    df["MACD_Line"] = (macd * asof).astype(f32)
    df["MACD_Hist"] = (hist * asof).astype(f32)
    df["MACD_Hist_Slope"] = (hist.groupby(k, sort=False).diff() * asof).astype(f32)
    ppo = 100 * macd / e26
    ppo_sig = ppo.groupby(k, sort=False).transform(lambda x: x.ewm(span=9, adjust=False, min_periods=9).mean())
    df["PPO_Line"] = ppo.astype(f32)
    df["PPO_Hist"] = (ppo - ppo_sig).astype(f32)
    df["PPO_Hist_Slope"] = (ppo - ppo_sig).groupby(k, sort=False).diff().astype(f32)

    # transforms
    df["Log_Volume_Spike"] = np.log(df["Volume_Spike"].clip(lower=1e-3)).astype(f32)
    df["Log_Dist_Low_60"] = np.log1p(df["Dist_Low_60"]).astype(f32)
    df["Log_Up_From_Low_10"] = np.log1p(df["Up_From_Low_10"]).astype(f32)
    df["Log_Sessions_Since_Prev_Trade"] = np.log(df["Sessions_Since_Prev_Trade"].fillna(1).clip(1, 250)).astype(f32)
    for col in ("ROC_5", "ROC_20", "ROC_60", "NATR", "Volume_Spike", "Log_Turnover", "Dist_High_60", "RSI_14",
                "Volume_Ratio_5_60", "DD_Close_20", "RVol_10", "Amihud_20", "Dist_High_250"):
        df[f"R_{col}"] = df[col].round(9).groupby(df["Date"]).rank(pct=True).astype(f32)   # rounded: no float ties
    df["R_ROC_20_In_Sector"] = df["ROC_20"].round(9).groupby([df["Date"], df["Sector"]]).rank(pct=True).astype(f32)

    # targets (identical to rf_breakout.py) and the stock's own past record on them
    df["code"] = pd.factorize(df["Stock"])[0]
    lab, ret, xoff = trade_outcomes(df, len(sessions))
    df[TARGET], df["Trade_Ret"], df["Exit_Offset"] = lab, ret, xoff
    df["Net_Ret"] = rb.netf(df["Trade_Ret"].to_numpy(float))
    pr = df["Trade_Ret"].round(9).groupby(df["Session_Idx"]).rank(pct=True)
    df[REL_TARGET] = np.where(df["Trade_Ret"].isna(), None, np.where(pr >= REL_TOP, "TOP",
                                                                     np.where(pr <= REL_BOT, "BOT", "MID")))
    up = (df[TARGET] == "UP").astype(float).where(df[TARGET].notna())
    hit = up.groupby(k, sort=False).transform(lambda s: s.shift(rb.HOLD + 1).rolling(60, min_periods=20).mean())
    hit = hit.fillna(hit.groupby(df["Date"]).transform("median"))   # same-day median of other stocks: known then
    df["R_Past_Hit_Rate"] = hit.round(9).groupby(df["Date"]).rank(pct=True).fillna(0.5).astype(f32)

    inputs = KNOWN_REALS + BASE_REALS + MACD_BLOCK + PPO_BLOCK
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=inputs).copy()
    df["Signal_Date"] = df.groupby("Stock")["Date"].shift(1)
    for col in STATIC_CATS + KNOWN_CATS + UNKNOWN_CATS:
        df[col] = df[col].astype(str)
    keep = (["Date", "Signal_Date", "Session_Idx", "Stock", "Open", "High", "Low", "Close", "Volume"]
            + STATIC_CATS + KNOWN_CATS + KNOWN_REALS + UNKNOWN_CATS + BASE_REALS + MACD_BLOCK + PPO_BLOCK
            + [TARGET, REL_TARGET] + EVAL_COLS)
    df = df[keep].reset_index(drop=True)
    log(f"features: {len(df):,} rows, {df['Stock'].nunique()} stocks, {len(BASE_REALS)} base inputs "
        f"+ 3 MACD / 3 PPO, {len(KNOWN_REALS)} + {len(KNOWN_CATS)} known, labelled {df[TARGET].notna().sum():,}")
    return df


def audit(full, tx_path, official_path, cut="2023-06-30", work=None):
    """Rebuild from data cut at `cut`; every input of a day at least 25 sessions before the cut must be unchanged."""
    cut = pd.Timestamp(cut)
    work = Path(work or ".")
    tx = pd.read_csv(tx_path, sep=None, thousands=",", engine="python")
    tx.columns = tx.columns.str.strip().str.replace(" ", "")
    tx[pd.to_datetime(tx["Date"], errors="coerce") <= cut].to_csv(work / "_tx_cut.csv", index=False)
    off = pd.read_csv(official_path)
    off[pd.to_datetime(off["published_date"]) <= cut].to_csv(work / "_official_cut.csv", index=False)
    part = build(str(work / "_tx_cut.csv"), str(work / "_official_cut.csv"), verbose=False)
    for f in ("_tx_cut.csv", "_official_cut.csv"):
        (work / f).unlink()
    m = full[full["Date"] <= cut].merge(part, on=["Stock", "Date"], suffixes=("", "__cut"))
    sess = np.sort(m["Date"].unique())
    m = m[m["Date"] <= sess[-26]]
    rows = []
    for col in KNOWN_REALS + KNOWN_CATS + UNKNOWN_CATS + BASE_REALS + MACD_BLOCK + PPO_BLOCK + [TARGET, REL_TARGET,
                                                                                          "Trade_Ret"]:
        a, b = m[col], m[col + "__cut"]
        if not pd.api.types.is_numeric_dtype(a):
            diff = a.astype(str) != b.astype(str)
        else:
            diff = ~(np.isclose(a.astype(float), b.astype(float), rtol=1e-4, atol=1e-6) | (a.isna() & b.isna()))
        rows.append((col, 100 * diff.mean()))
    res = pd.DataFrame(rows, columns=["Input", "Rows that change %"]).sort_values("Rows that change %", ascending=False)
    print(f"look-ahead audit: {len(m):,} rows compared (cut {cut.date()}, rows at least 25 sessions earlier)")
    print(res[res["Rows that change %"] > 0].to_string(index=False) if (res["Rows that change %"] > 0).any()
          else "  no input changes: every input uses only data up to its own day")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--audit-only", action="store_true", help="audit the saved file, no rebuild")
    a = ap.parse_args()
    cfg = PipelineConfig()
    tx, off = str(cfg.data_dir / "transactions.csv"), str(cfg.prev_close_csv)
    out = cfg.data_dir / OUT_NAME
    if a.audit_only:
        feats = pd.read_csv(out, parse_dates=["Date", "Signal_Date"], low_memory=False,
                            dtype={c: str for c in STATIC_CATS + KNOWN_CATS + UNKNOWN_CATS})
    else:
        feats = build(tx, off)
        feats.to_csv(out, index=False, compression="gzip")
        print(f"[+] {out} ({out.stat().st_size / 1e6:.0f} MB)")
    if a.audit or a.audit_only:
        audit(feats, tx, off, work=cfg.data_dir).to_csv(cfg.data_dir / "paper_stats" / "feature_audit_v6.csv", index=False)

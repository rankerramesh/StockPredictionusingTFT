"""
NEPSE breakout + random-forest filter: scanner and backtester (design validated 2026-11-16).

SIGNAL (after the close of session D)
  1. Liquid    : the stock's turnover on D is in the top half of all stocks that traded.
  2. Breakout  : D's close is a 20-session closing high AND D's volume >= 1.5x its 20-session average.
  3. Filter    : random forest (same inputs as the v5 pipeline) -> calibrated expected profit of the trade below,
                 after costs (0.7% round trip) and 7.5% CGT, must be > 1%.
TRADE
  Buy at the next session's open (skip if it opens >= +9%: upper circuit, cannot be filled).
  Sell at +8% (limit) or -5% (stop), never before T+2; otherwise sell at the close of the 20th session after buying.
  At most 10 positions, equal size; when there are more signals than free slots, take the highest expected profit
  (ties between equal calibrated values broken by the raw model score).

VALIDATION (walk-forward, half-year folds, 2019-07 .. 2026-10, costs + CGT, realistic stops on lower-circuit days)
  +8.2%/yr, worst fall -13%, ~420 trades. With ties broken in arbitrary orders the result ranged +6.1% .. +8.7%/yr,
  so treat the exact figure as noisy. Buy-and-hold over the same period: +9.4%/yr, worst fall -48%.
  It FAILED the multiple-testing checks (deflated Sharpe 0.03, probability of backtest overfitting 0.57 after
  ~60 tried designs): the edge is NOT proven. Paper trade or use small amounts only.

USAGE (refresh data first:  py -3.12 run_pipeline.py prep)
  py -3.12 rf_breakout.py train                        walk-forward record + production model (~10-15 min, CPU)
  py -3.12 rf_breakout.py scan [--date YYYY-MM-DD]     signals after that day's close (default: latest data);
                                                       past dates also show what happened to each trade
  py -3.12 rf_breakout.py backtest [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--positions 10] [--ev-min 0.01]
                                   [--capital 1000000] [--cash-rate 0.0]
Retrain monthly (at least every 6 months) so the production model and the out-of-sample record stay current.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import nepse_calendar as nc
from baseline_gbm import CAT_FEATURES, FEATURES as _ALL_FEATURES, tabular_frame
from pipeline_config import PipelineConfig
from short_term_data_prep import FEATURE_SPEC
from short_term_train_tft import load_features

# ---------------- validated settings (changing them means the validation no longer applies)
TARGET, STOP, SETTLE, HOLD = 0.08, 0.05, 2, 20
COST, CGT = 0.0070, 0.075
EV_MIN, POSITIONS, BREAKOUT_VOL, MAX_OPEN_GAP = 0.01, 10, 1.5, 0.09
LABEL_START, FOLD0, VALID_FROM = "2017-07-17", "2018-07-16", "2019-07-16"
RF_PARAMS = dict(n_estimators=150, min_samples_leaf=100, max_features="sqrt", max_samples=0.3, random_state=42)
# Built from the realised date of the NEXT session, which is not known on the signal day (look-ahead in backtests).
# Removed 2026-12-07; removing them changed the 2019-26 walk-forward from +7.46% to +7.54%/yr (paper_leak_check.py).
LOOK_AHEAD = ["Gap_Next_Days", "Is_Week_Last"]
FEATURES = [f for f in _ALL_FEATURES if f not in LOOK_AHEAD]
NUM = [f for f in FEATURES if f not in CAT_FEATURES]
KNOWN_REALS = FEATURE_SPEC["time_varying_known_reals"]
KNOWN_CATS = FEATURE_SPEC["time_varying_known_categoricals"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def netf(r):
    """Net return of one trade after round-trip costs and 7.5% capital gains tax on profits."""
    return r - COST - CGT * np.maximum(r - COST, 0)


def art_dir(cfg):
    d = Path(cfg.data_dir) / "rf_breakout"
    d.mkdir(exist_ok=True)
    return d


# =====================================================================================================
# Data: trade outcomes and model frame
# =====================================================================================================
def trade_outcomes(df, n_sess):
    """+8% / -5% from T+2, time exit at the close of buy+20. Stops on lower-circuit days fill at that close."""
    codes, b, e = df["code"].to_numpy(), df["Session_Idx"].to_numpy(), df["Open"].to_numpy(float)
    S, W = codes.max() + 1, n_sess + HOLD + 2

    def dense(col):
        m = np.full((S, W), np.nan)
        m[codes, b] = df[col].to_numpy(float)
        return m
    O, Hh, Ll, Cc = dense("Open"), dense("High"), dense("Low"), dense("Close")
    Cf = pd.DataFrame(Cc).ffill(axis=1).to_numpy()
    Pc = np.concatenate([np.full((S, 1), np.nan), Cf[:, :-1]], axis=1)
    n = len(df)
    up_l, dn_l = e * (1 + TARGET), e * (1 - STOP)
    lab = np.full(n, "NONE", dtype=object)
    alive, ret, xoff = np.ones(n, bool), np.full(n, np.nan), np.full(n, float(HOLD))
    for k in range(SETTLE, HOLD + 1):
        o, h, l, c, pc = (M[codes, b + k] for M in (O, Hh, Ll, Cc, Pc))
        with np.errstate(invalid="ignore", divide="ignore"):
            circ = (c / pc - 1) <= -0.09
            hu, hd, gu, gd = h >= up_l, l <= dn_l, o >= up_l, o <= dn_l
        nu = alive & ((hu & ~hd) | (hu & hd & gu))
        nd = alive & ((hd & ~hu) | (hu & hd & ~gu))
        ret[nu] = np.where(gu[nu], o[nu] / e[nu] - 1, TARGET)
        ret[nd] = np.where(gd[nd], o[nd] / e[nd] - 1, np.where(circ[nd], np.minimum(c[nd] / e[nd] - 1, -STOP), -STOP))
        lab[nu], lab[nd] = "UP", "DOWN"
        xoff[nu | nd] = k
        alive &= ~(nu | nd)
    ret[alive] = Cf[codes, b + HOLD][alive] / e[alive] - 1
    incomplete = (b + HOLD) >= n_sess
    ret[incomplete], xoff[incomplete] = np.nan, np.nan
    lab[incomplete] = None
    return lab, ret, xoff, Cf[:, :n_sess]


def build_frame(cfg, live=False):
    """
    Model frame: one row per stock per BUY session; inputs are signal-day values (+ buy-day calendar).
    live=True appends a projected next-session buy row for every stock that traded on the last data day.
    """
    df = load_features(cfg.features_csv)
    n_sess = int(df["Session_Idx"].max()) + 1
    df["code"] = pd.factorize(df["Stock"])[0]
    lab, ret, xoff, Cf = trade_outcomes(df, n_sess)
    df["label"], df["ret"], df["xoff"] = lab, ret, xoff
    df["Raw_Open"] = df["Open"] * (df["Raw_Close"] / df["Close"])
    df["Sig_Raw_Close"] = df.groupby("Stock")["Raw_Close"].shift(1)
    sessions = df.groupby("Session_Idx")["Date"].first().sort_index()
    future = None
    if live:
        last_date = sessions.iloc[-1]
        future = nc.next_sessions(pd.DatetimeIndex(sessions.to_numpy()), HOLD + 1, nc.load_holidays(cfg.holidays_csv))
        cal = nc.calendar_features(pd.DatetimeIndex(sessions.to_numpy()).append(future[:-1]),
                                   next_session_after_last=future[-1])
        bc = cal.loc[future[0]]
        syn = df[df["Date"] == last_date].copy()
        syn["Sig_Raw_Close"] = syn["Raw_Close"]
        blank = (FEATURE_SPEC["time_varying_unknown_reals"] + ["Open", "High", "Low", "Close", "Raw_Close", "Volume",
                 "Gap_Return", "ret", "xoff", "Raw_Open"])
        for c in blank:
            syn[c] = np.nan
        syn["label"] = None
        syn["Date"], syn["Session_Idx"], syn["Signal_Date"] = future[0], n_sess, last_date
        for c in KNOWN_REALS:
            syn[c] = np.float32(bc[c])
        for c in KNOWN_CATS:
            syn[c] = str(int(bc[c]))
        df = pd.concat([df, syn], ignore_index=True).sort_values(["Stock", "Date"]).reset_index(drop=True)
    tab = tabular_frame(df)
    tab = tab[tab["Date"] >= LABEL_START].copy()
    tab["liq"] = tab.groupby("Date")["Log_Turnover"].rank(pct=True) >= 0.5         # signal-day turnover
    tab["can_buy"] = tab["Buy_Gap"] < MAX_OPEN_GAP
    tab["breakout"] = (tab["New_High_20"] >= 1) & (tab["Volume_Spike"] >= BREAKOUT_VOL)
    return tab, Cf, sessions, future


def make_rf(n_jobs=-1):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OrdinalEncoder
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUM),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES)])
    return make_pipeline(pre, RandomForestClassifier(n_jobs=n_jobs, **RF_PARAMS))


def score_of(model, X):
    P = model.predict_proba(X)
    cls = list(model.classes_)
    return P[:, cls.index("UP")], P[:, cls.index("UP")] - P[:, cls.index("DOWN")]


# =====================================================================================================
# Portfolio simulation (identical to the validation)
# =====================================================================================================
def simulate(cand, s0, s1, Cf, sessions, positions=POSITIONS, cash_rate=0.0):
    # highest expected profit first; equal (step-calibrated) values are broken by the raw model score
    by_day = {s: g for s, g in cand[(cand["Session_Idx"] >= s0) & (cand["Session_Idx"] <= s1)]
              .sort_values(["EV", "score"], ascending=False).groupby("Session_Idx")}
    dc = (1 + cash_rate) ** (1 / 240) - 1
    cash, equity, pos, trades, curve, inv = 1.0, 1.0, [], [], {}, {}
    for s in range(s0, s1 + 1):
        cash *= 1 + dc
        free = positions - len(pos)
        if free > 0 and s in by_day:
            held = {q["Stock"] for q in pos}
            for row in by_day[s].itertuples(index=False):
                if free == 0:
                    break
                if row.Stock in held:
                    continue
                alloc = min(equity / positions, cash)
                if alloc <= 1e-9:
                    break
                cash -= alloc
                pos.append(dict(Stock=row.Stock, Sector=row.Sector, code=row.code, entry=row.Open, alloc=alloc,
                                exit=s + int(row.xoff), net=float(netf(row.ret)), gross=float(row.ret),
                                Signal_Date=row.Signal_Date, Buy_Date=row.Date, Sessions_Held=int(row.xoff),
                                Result={"UP": "TARGET +8%", "DOWN": "STOP -5%"}.get(row.label, "TIME (20 sessions)"),
                                EV=float(row.EV)))
                held.add(row.Stock)
                free -= 1
        keep = []
        for q in pos:
            if q["exit"] <= s:
                cash += q["alloc"] * (1 + q["net"])
                trades.append(q)
            else:
                keep.append(q)
        pos = keep
        mv = sum(q["alloc"] * (Cf[q["code"], s] / q["entry"] - 0.0035) for q in pos)
        equity = cash + mv
        curve[s], inv[s] = equity, (mv / equity if equity > 0 else 0.0)
    trades += pos
    c = pd.Series(curve)
    c.index = pd.to_datetime(sessions.loc[c.index].to_numpy())
    t = pd.DataFrame(trades)
    if len(t):
        t["Exit_Date"] = [sessions.get(int(x), pd.NaT) for x in t["exit"]]
    return c, t, float(np.mean(list(inv.values()))) if inv else 0.0


def perf(c):
    yrs = max((c.index[-1] - c.index[0]).days / 365.25, 1e-9)
    m = c.resample("ME").last()
    mr = m.pct_change().fillna(m.iloc[0] - 1.0)
    sh = mr.mean() / mr.std(ddof=1) * np.sqrt(12) if mr.std(ddof=1) > 0 else np.nan
    return c.iloc[-1] ** (1 / yrs) - 1, (c / c.cummax() - 1).min(), sh


def fy_label(ix):
    y = np.where(ix.strftime("%m-%d") >= "07-16", ix.year, ix.year - 1)
    return pd.Index([f"{a}/{str(a + 1)[-2:]}" for a in y])


def fy_returns(c):
    ends = c.groupby(fy_label(c.index)).last()
    return ends / ends.shift(1).fillna(1.0) - 1


def buy_hold(rec, Cf, sessions, s0, s1):
    b = rec[(rec["Session_Idx"] == s0) & rec["liq"]]
    v = np.nanmean(Cf[b["code"].to_numpy()][:, s0:s1 + 1] / b["Open"].to_numpy()[:, None], axis=0)
    return pd.Series(v, index=pd.to_datetime(sessions.loc[s0:s1].to_numpy()))


def candidates(rec, ev_min=EV_MIN):
    return rec[rec["liq"] & rec["can_buy"] & rec["breakout"] & (rec["EV"] > ev_min)]


# =====================================================================================================
# train
# =====================================================================================================
def train(cfg, n_jobs=-1):
    import joblib
    from sklearn.isotonic import IsotonicRegression
    log("Loading features and computing trade outcomes...")
    tab, Cf, sessions, _ = build_frame(cfg)
    lab = tab[tab["label"].notna()].copy()
    lab["label"] = lab["label"].astype(str)
    starts = [pd.Timestamp(f"{y}-{md}") for y in range(2018, 2100) for md in ("01-15", "07-16")]
    starts = [s for s in starts if pd.Timestamp(FOLD0) <= s <= lab["Date"].max()]
    def first(d): return int(lab.loc[lab["Date"] >= d, "Session_Idx"].min())
    plans = [(s, first(s), first(starts[i + 1]) if i + 1 < len(starts) else int(lab["Session_Idx"].max()) + 1)
             for i, s in enumerate(starts)]
    log(f"{len(lab):,} labelled rows ({lab['Date'].min().date()} .. {lab['Date'].max().date()}); {len(plans)} folds")
    outs = []
    for s, lo, hi in plans:
        tr = lab[lab["Session_Idx"] < lo - HOLD]
        te = lab[(lab["Session_Idx"] >= lo) & (lab["Session_Idx"] < hi)].copy()
        m = make_rf(n_jobs).fit(tr[FEATURES], tr["label"])
        te["P_UP"], te["score"] = score_of(m, te[FEATURES])
        te["Fold"] = s.date()
        outs.append(te)
        log(f"  fold {s.date()}: trained on {len(tr):,} rows to {tr['Date'].max().date()}, predicted {len(te):,}")
    keep = ["Stock", "Sector", "code", "Date", "Signal_Date", "Session_Idx", "Open", "Raw_Open", "Sig_Raw_Close",
            "Volume_Spike", "Log_Turnover", "Buy_Gap", "liq", "can_buy", "breakout", "label", "ret", "xoff",
            "P_UP", "score", "Fold"]
    rec = pd.concat(outs)[keep].reset_index(drop=True)
    rec["Sector"] = rec["Sector"].astype(str)
    rec["net"] = netf(rec["ret"].to_numpy(float))
    rec["EV"] = np.nan
    ok = rec["liq"] & rec["can_buy"]
    for f, g in rec.groupby("Fold"):                       # calibration from earlier folds only (no look-ahead)
        lo = int(g["Session_Idx"].min())
        cal = rec[ok & (rec["Session_Idx"] < lo - HOLD)]
        if len(cal) >= 5000:
            iso = IsotonicRegression(out_of_bounds="clip").fit(cal["score"], cal["net"])
            rec.loc[g.index, "EV"] = iso.predict(g["score"])
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(rec.loc[ok, "score"], rec.loc[ok, "net"])
    log("Training the production model on all labelled rows...")
    prod = make_rf(n_jobs).fit(lab[FEATURES], lab["label"])

    d = art_dir(cfg)
    rec.to_pickle(d / "oos_record.pkl")
    np.save(d / "close_ffill.npy", Cf)
    sessions.to_pickle(d / "sessions.pkl")
    joblib.dump(prod, d / "production_model.joblib", compress=3)
    joblib.dump(calibrator, d / "calibrator.joblib")
    s0 = int(rec.loc[rec["Date"] >= VALID_FROM, "Session_Idx"].min()); s1 = int(rec["Session_Idx"].max())
    c, t, inv = simulate(candidates(rec), s0, s1, Cf, sessions)
    g, dd, sh = perf(c)
    bh = perf(buy_hold(rec, Cf, sessions, s0, s1))
    meta = dict(created=datetime.now().isoformat(timespec="seconds"), data_end=str(sessions.iloc[-1].date()),
                last_labelled_buy_date=str(lab["Date"].max().date()),
                record_signal_dates=[str(rec["Signal_Date"].min().date()), str(rec["Signal_Date"].max().date())],
                folds=len(plans), settings=dict(target=TARGET, stop=STOP, hold=HOLD, ev_min=EV_MIN, positions=POSITIONS,
                                                breakout_volume=BREAKOUT_VOL, cost=COST, cgt=CGT),
                validation=dict(period=f"{VALID_FROM} .. {sessions.loc[s1].date()}", cagr=round(100 * g, 2),
                                max_drawdown=round(100 * dd, 1), sharpe=round(sh, 2), trades=len(t),
                                buy_hold_cagr=round(100 * bh[0], 2), buy_hold_max_drawdown=round(100 * bh[1], 1)))
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Saved to {d}")
    log(f"Validation check ({meta['validation']['period']}, {POSITIONS} positions): {100 * g:+.1f}%/yr, "
        f"worst fall {100 * dd:.0f}%, Sharpe {sh:.2f}, {len(t)} trades | buy-and-hold {100 * bh[0]:+.1f}%/yr, "
        f"worst fall {100 * bh[1]:.0f}%")


def load_artifacts(cfg):
    import joblib
    d = art_dir(cfg)
    if not (d / "meta.json").exists():
        raise SystemExit(f"No trained model in {d}. Run:  py -3.12 rf_breakout.py train")
    return dict(meta=json.loads((d / "meta.json").read_text()), rec=pd.read_pickle(d / "oos_record.pkl"),
                Cf=np.load(d / "close_ffill.npy"), sessions=pd.read_pickle(d / "sessions.pkl"),
                model=joblib.load(d / "production_model.joblib"), calibrator=joblib.load(d / "calibrator.joblib"))


# =====================================================================================================
# scan
# =====================================================================================================
def scan(cfg, date=None, show_rejected=5):
    A = load_artifacts(cfg)
    rec, sess_rec, meta = A["rec"], A["sessions"], A["meta"]
    want = pd.Timestamp(date) if date else None
    in_record = want is not None and want <= rec["Signal_Date"].max()
    future = None
    if in_record:
        D = rec.loc[rec["Signal_Date"] <= want, "Signal_Date"].max()
        if pd.isna(D):
            raise SystemExit(f"{want.date()} is before the out-of-sample record, which starts at signal date "
                             f"{rec['Signal_Date'].min().date()}.")
        rows = rec[rec["Signal_Date"] == D].copy()
        mode = "BACKTEST (walk-forward model trained before this date; validated out-of-sample record)"
        sess = sess_rec
    else:
        log("Loading latest data...")
        tab, _, sess, future = build_frame(cfg, live=True)
        last = sess.iloc[-1]
        D = last if want is None or want >= last else sess[sess <= want].iloc[-1]
        rows = tab[tab["Signal_Date"] == D].copy()
        if rows.empty:
            raise SystemExit(f"No data for signal date {D.date()}")
        rows["P_UP"], rows["score"] = score_of(A["model"], rows[FEATURES])
        rows["EV"] = A["calibrator"].predict(rows["score"])
        rows["net"] = netf(rows["ret"].to_numpy(float))
        if D == last:
            rows["can_buy"] = True
            mode = "LIVE (production model)"
        else:
            mode = ("RECENT PAST (production model; NOT a clean out-of-sample test - the model was trained with "
                    "some data after this date)")
    all_sessions = pd.DatetimeIndex(sess.to_numpy())
    after = all_sessions[all_sessions > D]
    if future is not None and len(after) == 0:
        after = future
    elif len(after) < HOLD + 1:
        after = after.append(nc.next_sessions(all_sessions[all_sessions <= D].append(after), HOLD + 1 - len(after),
                                              nc.load_holidays(cfg.holidays_csv)))
    buy, earliest, exit_by = after[0], after[SETTLE], after[HOLD]

    brk = rows[rows["liq"] & rows["breakout"]].copy()
    sig = brk[brk["EV"] > EV_MIN].sort_values(["EV", "score"], ascending=False).copy()
    print("=" * 118)
    print(f" NEPSE BREAKOUT + RANDOM-FOREST FILTER | signal session {D.date()} | buy at open {buy.date()} | {mode}")
    print("=" * 118)
    print(f" Model trained {meta['created'][:10]} on data to {meta['data_end']}. Validation {meta['validation']['period']}: "
          f"{meta['validation']['cagr']:+.1f}%/yr, worst fall {meta['validation']['max_drawdown']:.0f}% "
          f"(buy-and-hold {meta['validation']['buy_hold_cagr']:+.1f}%, {meta['validation']['buy_hold_max_drawdown']:.0f}%).")
    print(" Edge NOT statistically proven (deflated Sharpe 0.03): paper trade or small size only.")
    if D < pd.Timestamp(VALID_FROM):
        print(f" Note: {D.date()} is before the validated period ({VALID_FROM}).")
    stale = (pd.Timestamp.now() - pd.Timestamp(meta["created"])).days
    if stale > 45 and mode.startswith("LIVE"):
        print(f" WARNING: model is {stale} days old - retrain (py -3.12 rf_breakout.py train).")
    print(f" Liquid stocks {int(rows['liq'].sum())} | breakouts (20-session high on >= {BREAKOUT_VOL}x volume) {len(brk)} | "
          f"BUY signals (expected net > {100 * EV_MIN:.0f}%) {len(sig)}")
    print("-" * 118)
    if sig.empty:
        print(" No BUY signals today.")
    else:
        out = pd.DataFrame({
            "Rank": np.arange(1, len(sig) + 1), "Stock": sig["Stock"].to_numpy(), "Sector": sig["Sector"].astype(str).to_numpy(),
            "Close": sig["Sig_Raw_Close"].round(1).to_numpy(), "Vol_x_avg": sig["Volume_Spike"].round(1).to_numpy(),
            "Turnover_lakh": (np.expm1(sig["Log_Turnover"].astype(float)) / 1e5).round(1).to_numpy(),
            "P_8pct_first_%": (100 * sig["P_UP"]).round(0).to_numpy(), "Exp_net_%": (100 * sig["EV"]).round(2).to_numpy(),
            "Ref_Target": (sig["Sig_Raw_Close"] * (1 + TARGET)).round(1).to_numpy(),
            "Ref_Stop": (sig["Sig_Raw_Close"] * (1 - STOP)).round(1).to_numpy(),
            "Score": sig["score"].round(3).to_numpy()})
        if not mode.startswith("LIVE"):
            done = sig["label"].notna().to_numpy()
            gap = np.expm1(sig["Buy_Gap"].astype(float).to_numpy())
            out["Open"] = sig["Raw_Open"].round(1).to_numpy()
            out["Gap_%"] = np.round(100 * gap, 1)
            out["Bought"] = np.where(sig["can_buy"].to_numpy(), "yes", "SKIP (gap)")
            res = sig["label"].map({"UP": "TARGET", "DOWN": "STOP", "NONE": "TIME"}).fillna("pending").to_numpy()
            out["Result"] = res
            ex = (sig["Session_Idx"] + sig["xoff"].fillna(-10 ** 6)).astype(int).to_numpy()
            out["Exit_Date"] = [str(sess.loc[i].date()) if d and i in sess.index else "" for i, d in zip(ex, done)]
            out["Net_%"] = np.where(done, np.round(100 * sig["net"].to_numpy(float), 2), np.nan)
        print(out.to_string(index=False))
        print("-" * 118)
        print(f" Plan: buy at the open of {buy.date()} (skip any stock that opens >= +{100 * MAX_OPEN_GAP:.0f}%); set target "
              f"+{100 * TARGET:.0f}% and stop -{100 * STOP:.0f}% from YOUR buy price (Ref_* use today's close).")
        print(f"       Shares sellable from {earliest.date()} (T+2); exit at the close of {exit_by.date()} if neither is hit.")
        print(f"       Max {POSITIONS} positions of equal size; with more signals than free slots, take the highest Exp_net first.")
        if not mode.startswith("LIVE") and sig["label"].notna().any():
            fin = sig[sig["label"].notna() & sig["can_buy"]]
            if len(fin):
                print(f" Outcome of this day's signals: {len(fin)} bought, {int((fin['net'] > 0).sum())} profitable, "
                      f"average {100 * fin['net'].mean():+.2f}% after costs and tax.")
    if show_rejected and len(brk) > len(sig):
        rej = brk[~brk.index.isin(sig.index)].sort_values("EV", ascending=False).head(show_rejected)
        print(f" Breakouts rejected by the filter (top {len(rej)} of {len(brk) - len(sig)} by expected net): " +
              ", ".join(f"{s} {100 * e:+.1f}%" for s, e in zip(rej["Stock"], rej["EV"])))
    print("=" * 118)
    scans = Path(cfg.scans_dir); scans.mkdir(exist_ok=True)
    path = scans / f"rfscan_{D.date()}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    (out if not sig.empty else pd.DataFrame()).to_csv(path, index=False)
    print(f"[+] Saved -> {path}")


# =====================================================================================================
# backtest
# =====================================================================================================
def backtest(cfg, start=None, end=None, positions=POSITIONS, ev_min=EV_MIN, capital=1_000_000, cash_rate=0.0):
    A = load_artifacts(cfg)
    rec, Cf, sessions = A["rec"], A["Cf"], A["sessions"]
    start = pd.Timestamp(start or VALID_FROM); end = pd.Timestamp(end) if end else rec["Date"].max()
    span = rec[(rec["Date"] >= start) & (rec["Date"] <= end) & rec["EV"].notna()]
    if span.empty:
        raise SystemExit("No out-of-sample predictions in that range "
                         f"(record covers buy dates {rec['Date'].min().date()} .. {rec['Date'].max().date()}).")
    s0, s1 = int(span["Session_Idx"].min()), int(span["Session_Idx"].max())
    c, t, inv = simulate(candidates(rec, ev_min), s0, s1, Cf, sessions, positions, cash_rate)
    g, dd, sh = perf(c)
    bhc = buy_hold(rec, Cf, sessions, s0, s1); bg, bdd, bsh = perf(bhc)
    yrs = (c.index[-1] - c.index[0]).days / 365.25
    print("=" * 100)
    print(f" BACKTEST {c.index[0].date()} .. {c.index[-1].date()} | {positions} positions | expected net > "
          f"{100 * ev_min:.1f}% | capital Rs {capital:,.0f} | idle cash {100 * cash_rate:.1f}%/yr")
    print("=" * 100)
    if len(t):
        print(f" Trades {len(t)} ({len(t) / yrs:.0f}/yr) | won {100 * (t['net'] > 0).mean():.0f}% | average net "
              f"{100 * t['net'].mean():+.2f}% | average hold {t['Sessions_Held'].mean():.1f} sessions | invested "
              f"{100 * inv:.0f}% of the time")
        print(" Results: " + ", ".join(f"{k} {v}" for k, v in t["Result"].value_counts().items()))
    print(f" Strategy    : {100 * g:+.1f}%/yr | worst fall {100 * dd:.0f}% | Sharpe {sh:.2f} | "
          f"Rs {capital:,.0f} -> Rs {capital * c.iloc[-1]:,.0f}")
    print(f" Buy & hold  : {100 * bg:+.1f}%/yr | worst fall {100 * bdd:.0f}% | Sharpe {bsh:.2f} "
          f"(liquid stocks bought at the start, no costs)")
    fy = pd.DataFrame({"Strategy %": (100 * fy_returns(c)).round(1), "Buy & hold %": (100 * fy_returns(bhc)).round(1)})
    print(" By fiscal year (first/last may be partial):")
    print(fy.T.to_string())
    out = Path(cfg.scans_dir); out.mkdir(exist_ok=True)
    tag = f"{c.index[0].date()}_{c.index[-1].date()}_{positions}pos"
    if len(t):
        tt = t.drop(columns=["code", "exit", "alloc", "entry"]).copy()
        tt["Gross_%"], tt["Net_%"], tt["EV_%"] = (100 * tt.pop("gross")).round(2), (100 * tt.pop("net")).round(2), \
            (100 * tt.pop("EV")).round(2)
        tt.to_csv(out / f"rfbacktest_trades_{tag}.csv", index=False)
    pd.DataFrame({"Equity_Rs": (capital * c).round(0), "BuyHold_Rs": (capital * bhc.reindex(c.index)).round(0)}) \
        .to_csv(out / f"rfbacktest_equity_{tag}.csv")
    print(f"[+] Trades and equity curve -> {out}")
    print(" Reminder: the edge failed the multiple-testing checks; treat these numbers as optimistic.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--jobs", type=int, default=-1)
    s = sub.add_parser("scan"); s.add_argument("--date"); s.add_argument("--show-rejected", type=int, default=5)
    b = sub.add_parser("backtest")
    b.add_argument("--start"); b.add_argument("--end")
    b.add_argument("--positions", type=int, default=POSITIONS); b.add_argument("--ev-min", type=float, default=EV_MIN)
    b.add_argument("--capital", type=float, default=1_000_000); b.add_argument("--cash-rate", type=float, default=0.0)
    a = ap.parse_args(argv)
    cfg = PipelineConfig()
    if a.cmd == "train":
        train(cfg, a.jobs)
    elif a.cmd == "scan":
        scan(cfg, a.date, a.show_rejected)
    else:
        backtest(cfg, a.start, a.end, a.positions, a.ev_min, a.capital, a.cash_rate)


if __name__ == "__main__":
    main()

"""
Evaluation for the TFT paper (phase 2 design) from the Kaggle GPU predictions of paper_tft_train.py.

Input:   paper_tft_out/preds/<model>__<run>__s<seed>.csv.gz and paper_tft_out/runs.jsonl
         (unzip tft_paper_results.zip into the project folder), plus tft_features_v6.csv.gz
Output:  paper_stats/tft/tables/*.csv and paper_stats/tft/report.md

Sets (buy dates): validation 2022-07-17 .. 2024-06-16, test 2024-07-16 .. last labelled session. Both come from the
'split' run, so no model saw them in training; validation is used for calibration and cut-offs, test is used once.
Scores: s = P(UP) - P(DOWN) from the trade head; r = Q(TOP) - Q(BOT) from the relative head.
Main tables use each architecture's seed-averaged probabilities; tF3 gives the spread over seeds.
A random forest on the same v6 inputs and split is computed here as a reference (drop with --no-rf).

Run:  py -3.12 paper_tft_stats.py [--preds paper_tft_out] [--no-rf]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

import paper_feature_lists as pf
import paper_revision as pr          # session tests and random picks (sets ps.OUT; unused here)
import paper_stats as ps
import rf_breakout as rb

T0 = time.time()
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_stats" / "tft"
VAL = ("2022-07-17", "2024-06-16")
TEST_FROM = "2024-07-16"
TRAIN_END = "2022-06-21"                 # last training buy day of the split (20-session gap before 2022-07-17)
NAMES = {"lstm": "LSTM", "transformer": "Transformer", "tft_macd": "TFT with MACD", "tft_ppo": "TFT with PPO",
         "rf_ref": "Random forest (reference)"}
ORDER = ["tft_ppo", "tft_macd", "lstm", "transformer", "rf_ref"]
COVER = 0.10                             # equal coverage: top 10% of breakouts by each model's own score
SHORT_HOLD = 15                          # sensitivity check of the 20-session limit (same signals, earlier exit)
TAX_HIGH = 0.10                          # sensitivity check: short-term capital-gains tax of the May 2026 budget
TABLES = {}


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def table(name, df, caption):
    df = df.reset_index(drop=True)
    TABLES[name] = (df, caption)
    df.to_csv(OUT / "tables" / f"{name}.csv", index=False)
    return df


def rnd(df, d=4):
    return df.round(d)


# ------------------------------------------------------------------------------------------------ data
def frame():
    """Buy rows with signal-day flags, the close matrix for the portfolio simulation, and the session dates."""
    cats = pf.STATIC_CATS + pf.KNOWN_CATS + pf.UNKNOWN_CATS
    df = pd.read_csv(ROOT / pf.OUT_NAME, parse_dates=["Date", "Signal_Date"], dtype={c: str for c in cats},
                     low_memory=False).sort_values(["Stock", "Date"]).reset_index(drop=True)
    df["code"] = pd.factorize(df["Stock"])[0]
    n_sess = int(df["Session_Idx"].max()) + 1
    C = np.full((df["code"].max() + 1, n_sess + rb.HOLD + 2), np.nan)
    C[df["code"].to_numpy(), df["Session_Idx"].to_numpy()] = df["Close"].to_numpy(float)
    Cf = pd.DataFrame(C).ffill(axis=1).to_numpy()
    sessions = df.groupby("Session_Idx")["Date"].first().sort_index()
    # sensitivity: the same trade with a 15-session limit instead of 20 (same entry, barriers and T+2 rule)
    import paper_features as pfeat
    hold0, rb.HOLD = rb.HOLD, SHORT_HOLD
    try:
        lab_s, ret_s, _ = pfeat.trade_outcomes(df, n_sess)
    finally:
        rb.HOLD = hold0
    df["label_short"] = lab_s
    df["net_short"] = ret_s - rb.COST - rb.CGT * np.maximum(ret_s - rb.COST, 0)
    g = df.groupby("Stock", sort=False)
    buy_gap = df["Gap_Return"].copy()
    sig = {c: g[c].shift(1) for c in ["Log_Turnover", "New_High_20", "Volume_Spike"]}
    df["Buy_Gap"] = buy_gap
    df["liq"] = pd.Series(sig["Log_Turnover"]).groupby(df["Date"]).rank(pct=True) >= 0.5
    df["can_buy"] = df["Buy_Gap"] < rb.MAX_OPEN_GAP
    df["breakout"] = (sig["New_High_20"] >= 1) & (sig["Volume_Spike"] >= rb.BREAKOUT_VOL)
    df = df[(df["Date"] >= rb.LABEL_START) & df[pf.TARGET].notna()].copy()
    df["label"], df["ret"], df["xoff"], df["net"] = df[pf.TARGET], df["Trade_Ret"], df["Exit_Offset"], df["Net_Ret"]
    return df, Cf, sessions


def rf_reference(df_all):
    """Random forest (tuned setting of the RF study) on the v6 inputs + PPO block, trained like the 'split' run."""
    cats = pf.STATIC_CATS + pf.KNOWN_CATS + pf.UNKNOWN_CATS
    d = pd.read_csv(ROOT / pf.OUT_NAME, parse_dates=["Date"], dtype={c: str for c in cats},
                    low_memory=False).sort_values(["Stock", "Date"]).reset_index(drop=True)
    g = d.groupby("Stock", sort=False)
    for c in pf.BASE_REALS + pf.PPO_BLOCK + pf.UNKNOWN_CATS:
        d[c] = g[c].shift(1)                                     # signal-day values
    d = d[(d["Date"] >= rb.LABEL_START) & d[pf.TARGET].notna()].dropna(subset=pf.BASE_REALS + pf.PPO_BLOCK)
    num, cat = pf.KNOWN_REALS + pf.BASE_REALS + pf.PPO_BLOCK, cats
    tr = d[d["Date"] <= TRAIN_END]
    te = d[d["Date"] >= VAL[0]]
    m = ps.make_model("rf", num=num, cat=cat, min_samples_leaf=400, max_features="sqrt")
    m.fit(tr[num + cat], tr[pf.TARGET].astype(str))
    P = m.predict_proba(te[num + cat])
    cls = list(m.classes_)
    out = te[["Stock", "Date", "Session_Idx"]].copy()
    for c in ("DOWN", "NONE", "UP"):
        out[f"P_{c}"] = P[:, cls.index(c)]
    out["Q_BOT"], out["Q_MID"], out["Q_TOP"] = np.nan, np.nan, np.nan
    out["Model"], out["Run"], out["Seed"] = "rf_ref", "split", 0
    return out


def load_preds(folder):
    files = sorted(Path(folder, "preds").glob("*.csv.gz"))
    if not files:
        raise SystemExit(f"No prediction files in {folder}/preds. Unzip tft_paper_results.zip into the project folder.")
    p = pd.concat([pd.read_csv(f, parse_dates=["Date"]) for f in files], ignore_index=True)
    log(f"{len(files)} prediction files: " + ", ".join(sorted({f'{m}/{r}' for m, r in zip(p.Model, p.Run)})))
    return p


def seed_mean(p):
    cols = ["P_DOWN", "P_NONE", "P_UP", "Q_BOT", "Q_MID", "Q_TOP"]
    return p.groupby(["Model", "Run", "Stock", "Date"], as_index=False)[cols].mean()


def scored(df, p):
    p = p.drop(columns=[c for c in ("Session_Idx", "Seed") if c in p.columns])
    out = df.merge(p, on=["Stock", "Date"], how="inner")
    out["s"] = out["P_UP"] - out["P_DOWN"]
    out["r"] = out["Q_TOP"] - out["Q_BOT"]
    return out


NW_LAG = 20                              # trades overlap for up to 20 sessions -> Newey-West lag


def nw_test(x, lag=NW_LAG):
    """Newey-West (Bartlett) t-value and two-sided normal p-value for the mean of a daily series."""
    x = np.asarray(pd.Series(x).dropna(), float)
    n = len(x)
    if n < 3:
        return np.nan, np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    t = x.mean() / np.sqrt(s / n)
    return t, 2 * stats.norm.sf(abs(t))


def ic_stats(sess, score, net):
    ic = ps.daily_ic(sess, score, net)
    if len(ic) < 3:
        return np.nan, np.nan, len(ic)
    return ic.mean(), ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)), len(ic)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="paper_tft_out")
    ap.add_argument("--no-rf", action="store_true")
    ap.add_argument("--out", default=None, help="output folder (default paper_stats/tft)")
    a = ap.parse_args()
    global OUT
    OUT = Path(a.out) if a.out else OUT
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(ps.SEED)
    df, Cf, sessions = frame()
    log(f"frame: {len(df):,} labelled buy rows")
    raw = load_preds(a.preds)
    if not a.no_rf:
        raw = pd.concat([raw, rf_reference(df)], ignore_index=True)
        log("random-forest reference predictions added")
    runs_file = Path(a.preds, "runs.jsonl")
    if runs_file.exists():
        rl = pd.DataFrame([json.loads(x) for x in runs_file.read_text().splitlines() if x.strip()])
        rl = rl.drop_duplicates(["model", "run", "seed"], keep="last")
        table("tF0_training_runs", rnd(rl.assign(Model=rl["model"].map(NAMES))[
            ["Model", "run", "seed", "epochs", "best_val_loss", "minutes", "rows"]], 3),
              "Training runs (Kaggle GPU): epochs until early stopping, best early-stopping loss (sum of the two "
              "heads' cross-entropy), minutes")
    split = raw[raw["Run"] == "split"]
    models = [m for m in ORDER if m in set(split["Model"])]
    prior = df.loc[df["Date"] <= TRAIN_END, pf.TARGET].value_counts(normalize=True).reindex(ps.CLASSES).to_numpy()
    S = scored(df, seed_mean(split))
    val = S[(S["Date"] >= VAL[0]) & (S["Date"] <= VAL[1])]
    tst = S[S["Date"] >= TEST_FROM]

    # ---------------------------------------------------------------- classification and ranking
    rows = []
    for setname, d in (("Validation", val), ("Test", tst)):
        for m in models:
            x = d[d["Model"] == m]
            P = x[["P_DOWN", "P_NONE", "P_UP"]].to_numpy()
            met = ps.clf_metrics(x[pf.TARGET].to_numpy(), P, prior)
            trd = x[x["liq"] & x["can_buy"]]
            brk = trd[trd["breakout"]]
            ic_t, t_t, n_t = ic_stats(trd["Session_Idx"], trd["s"], trd["net"])
            ic_b, t_b, n_b = ic_stats(brk["Session_Idx"], brk["s"], brk["net"])
            ic_r, t_r, _ = ic_stats(trd["Session_Idx"], trd["r"], trd["net"]) if trd["r"].notna().any() else (np.nan,) * 3
            rows.append({"Set": setname, "Model": NAMES[m], **{k: met[k] for k in (
                "N", "Log-loss", "Log-loss skill %", "Balanced accuracy", "Macro F1", "AUC macro OvR", "AUC UP", "ECE UP")},
                "AUC UP (tradable)": roc_auc_score(trd[pf.TARGET] == "UP", trd["P_UP"]),
                "IC (tradable)": ic_t, "t IC": t_t,
                "t IC (NW)": nw_test(ps.daily_ic(trd["Session_Idx"], trd["s"], trd["net"]))[0],
                "IC (breakouts)": ic_b, "t IC breakouts": t_b,
                "IC relative head (tradable)": ic_r, "t IC relative": t_r})
    table("tF1_classification", rnd(pd.DataFrame(rows)),
          "Classification and ranking (seed-averaged probabilities). IC: mean daily Spearman correlation between "
          "the score and the net return of the trade, across stocks within a session")
    figd = OUT / "figdata"
    figd.mkdir(parents=True, exist_ok=True)
    rel, ics_t, ics_r = [], {}, {}
    for m in models:
        x = tst[tst["Model"] == m].copy()
        x["bin"] = pd.qcut(x["P_UP"].rank(method="first"), 10, labels=False)
        g = x.groupby("bin")
        rel.append(pd.DataFrame({"Model": NAMES[m], "Predicted P(UP)": g["P_UP"].mean(),
                                 "Observed UP share": g[pf.TARGET].apply(lambda v: (v == "UP").mean()), "N": g.size()}))
        trd = x[x["liq"] & x["can_buy"]]
        ics_t[NAMES[m]] = ps.daily_ic(trd["Session_Idx"], trd["s"], trd["net"])
        if trd["r"].notna().any():
            ics_r[NAMES[m]] = ps.daily_ic(trd["Session_Idx"], trd["r"], trd["net"])
    pd.concat(rel).to_csv(figd / "reliability_test.csv", index=False)
    pd.DataFrame(ics_t).to_csv(figd / "daily_ic_trade_head_test.csv", index_label="Session_Idx")
    pd.DataFrame(ics_r).to_csv(figd / "daily_ic_relative_head_test.csv", index_label="Session_Idx")
    log("classification done")

    # ---------------------------------------------------------------- paired comparisons (test, tradable rows)
    rows = []
    for setname, d in (("Validation", val), ("Test", tst)):
        trd = d[d["liq"] & d["can_buy"]]
        wide = trd.pivot_table(index=["Stock", "Date"], columns="Model", values=["s", "P_UP"])
        keep = wide.dropna()
        meta = trd.drop_duplicates(["Stock", "Date"]).set_index(["Stock", "Date"]).loc[keep.index]
        y = (meta[pf.TARGET] == "UP").to_numpy()
        days = meta["Session_Idx"].to_numpy()
        net = meta["net"].to_numpy(float)
        base = models[0]
        order = [base] + [m for m in models if m != base]
        ci, dci = ps.boot_auc(y, {m: keep[("P_UP", m)].to_numpy() for m in order}, days, rng)
        ics = {m: ps.daily_ic(days, keep[("s", m)].to_numpy(), net) for m in order}
        for m in order[1:]:
            dd = (ics[base] - ics[m]).dropna()
            rows.append({"Set": setname, "Comparison": f"{NAMES[base]} - {NAMES[m]}",
                         "AUC difference": roc_auc_score(y, keep[("P_UP", base)]) - roc_auc_score(y, keep[("P_UP", m)]),
                         "AUC diff 95% CI low": dci[m][0], "AUC diff 95% CI high": dci[m][1], "p AUC (session bootstrap)": dci[m][2],
                         "IC difference": dd.mean(), "t IC diff (sessions)": dd.mean() / dd.std(ddof=1) * np.sqrt(len(dd)),
                         "t IC diff (NW)": nw_test(dd)[0], "p IC diff (NW)": nw_test(dd)[1],
                         "p IC diff": stats.ttest_1samp(dd, 0).pvalue, "Wilcoxon p": stats.wilcoxon(dd).pvalue,
                         "Sessions": len(dd)})
    table("tF2_paired_comparisons", rnd(pd.DataFrame(rows)),
          f"Paired comparisons with {NAMES[models[0]]} on tradable rows (same rows for every model). AUC: session "
          "bootstrap; IC: t-test and Wilcoxon test over daily IC differences")
    log("paired comparisons done")

    # ---------------------------------------------------------------- spread over seeds
    rows = []
    for (m, seed), x in split.groupby(["Model", "Seed"]):
        xs = scored(df, x)
        for setname, d in (("Validation", xs[(xs["Date"] >= VAL[0]) & (xs["Date"] <= VAL[1])]),
                           ("Test", xs[xs["Date"] >= TEST_FROM])):
            P = d[["P_DOWN", "P_NONE", "P_UP"]].to_numpy()
            met = ps.clf_metrics(d[pf.TARGET].to_numpy(), P, prior)
            trd = d[d["liq"] & d["can_buy"]]
            ic_t, _, _ = ic_stats(trd["Session_Idx"], trd["s"], trd["net"])
            rows.append({"Model": NAMES[m], "Seed": seed, "Set": setname, "Log-loss": met["Log-loss"],
                         "AUC UP": met["AUC UP"], "IC (tradable)": ic_t})
    sd = pd.DataFrame(rows)
    agg = sd.groupby(["Set", "Model"]).agg(Seeds=("Seed", "nunique"), **{
        f"{k} {f}": (k, f) for k in ("Log-loss", "AUC UP", "IC (tradable)") for f in ("mean", "std")}).reset_index()
    table("tF3_seed_spread", rnd(agg), "Spread over training seeds (single split); SD is blank with one seed")
    log("seed spread done")

    # ---------------------------------------------------------------- trading on the test set
    s0 = int(tst["Session_Idx"].min())
    s1 = int(tst["Session_Idx"].max())
    sig_rows, port_rows, sess_rows, cand_sets, curves = [], [], [], {}, {}
    pool_test = tst[(tst["Model"] == models[0]) & tst["liq"] & tst["can_buy"] & tst["breakout"]]
    for m in models:
        v, t = val[val["Model"] == m], tst[tst["Model"] == m].copy()
        vt = v[v["liq"] & v["can_buy"]]
        iso = IsotonicRegression(out_of_bounds="clip").fit(vt["s"], vt["net"])
        t["EV"], t["score"] = iso.predict(t["s"]), t["s"]
        tb = t[t["liq"] & t["can_buy"] & t["breakout"]]
        thr = np.quantile(v.loc[v["liq"] & v["can_buy"] & v["breakout"], "s"], 1 - COVER)
        designs = {"EV > 1%": tb[tb["EV"] > rb.EV_MIN],
                   f"Top {COVER:.0%} of breakouts": tb[tb["s"] >= thr].assign(EV=lambda x: x["s"])}
        for dname, cand in designs.items():
            cand_sets[(m, dname)] = cand
            sig_rows.append({"Model": NAMES[m], "Signals": dname, **{k: v_ for k, v_ in ps.ret_stats(cand, "", rng).items()
                                                                     if k != "Group"}})
            sess_rows.append({"Model": NAMES[m], "Signals": dname,
                              **{k: v_ for k, v_ in pr.session_tests("", cand, pool_test, rng).items()
                                 if k != "Signal set"}})
            if len(cand):
                c, tr_, inv = rb.simulate(cand, s0, s1, Cf, sessions)
                curves[f"{NAMES[m]} | {dname}"] = c
                port_rows.append({"Model": NAMES[m], **ps.port_stats(dname, "test", c, tr_, inv)})
    sig_rows.append({"Model": "Breakout rule (no model)", "Signals": "all breakouts",
                     **{k: v_ for k, v_ in ps.ret_stats(pool_test, "", rng).items() if k != "Group"}})
    c, tr_, inv = rb.simulate(pool_test.assign(EV=1.0, score=pool_test["Volume_Spike"]), s0, s1, Cf, sessions)
    port_rows.append({"Model": "Breakout rule (no model)", **ps.port_stats("all breakouts", "test", c, tr_, inv)})
    curves["Breakout rule (no model)"] = c
    bh = rb.buy_hold(df, Cf, sessions, s0, s1)
    curves["Buy and hold (no costs)"] = bh
    port_rows.append({"Model": "Buy and hold (no costs)", **ps.port_stats("liquid stocks", "test", bh)})
    pd.DataFrame(curves).to_csv(OUT / "figdata" / "equity_test.csv", index_label="Date")
    table("tF4_test_signals", rnd(pd.DataFrame(sig_rows), 3),
          "Test-set signals per trade (calibrator and cut-offs fitted on the validation predictions). CIs resample sessions")
    table("tF5_test_sessions", rnd(pd.DataFrame(sess_rows), 4),
          "Test-set signals with the session as the unit; excess = signal mean minus all breakouts of the same session")
    table("tF6_test_portfolio", rnd(pd.DataFrame(port_rows), 3),
          "Test-set portfolios: ten equal positions, net of costs and tax (buy and hold: no costs)")
    # same test signals, trade closed after 15 instead of 20 sessions (the models are not retrained)
    hold_rows = []
    sets = [(NAMES[m], d, c) for (m, d), c in cand_sets.items() if len(c) and d.startswith("Top")]
    sets.append(("Breakout rule (no model)", "all breakouts", pool_test))
    for name, dname, c in sets:
        row = {"Model": name, "Signals": dname, "N": len(c)}
        for lim, lab, net in ((rb.HOLD, pf.TARGET, "net"), (SHORT_HOLD, "label_short", "net_short")):
            x = c[c[net].notna()]
            day = x.groupby("Session_Idx")[net].mean()
            row.update({f"UP % ({lim})": 100 * (x[lab] == "UP").mean(), f"NONE % ({lim})": 100 * (x[lab] == "NONE").mean(),
                        f"Mean net % ({lim})": 100 * x[net].mean(),
                        f"p days ({lim})": stats.ttest_1samp(day, 0).pvalue if len(day) > 2 else np.nan})
        x = c[c["ret"].notna()]
        n10 = x["ret"] - rb.COST - TAX_HIGH * np.maximum(x["ret"] - rb.COST, 0)
        d10 = n10.groupby(x["Session_Idx"]).mean()
        row.update({"Mean net % (20, tax 10%)": 100 * n10.mean(),
                    "p days (20, tax 10%)": stats.ttest_1samp(d10, 0).pvalue if len(d10) > 2 else np.nan})
        hold_rows.append(row)
    table("tF12_holding_limit", rnd(pd.DataFrame(hold_rows), 3),
          f"Test-set signals with the trade closed after {rb.HOLD} (as trained) or {SHORT_HOLD} sessions; "
          "same signals, same +8% / -5% barriers and T+2 rule; p: t-test over signal-day means")
    log("test-set trading done")

    # ---------------------------------------------------------------- walk-forward (half-year retraining)
    wf = raw[raw["Run"].str.startswith("wf_")]
    if len(wf):
        W = scored(df, seed_mean(wf))
        # calibrate each walk-forward fold on earlier predictions of the SAME seed(s): seed-averaged split scores are
        # less spread out than single-seed scores, so their 10% cut-off and isotonic map would not fit
        Sx = scored(df, seed_mean(split[split["Seed"].isin(set(wf["Seed"]))]))
        rows, prow, mrows, wsig = [], [], [], []
        w0 = int(W.loc[W["Date"] >= TEST_FROM, "Session_Idx"].min())
        w1 = int(W["Session_Idx"].max())
        pool_w = None
        wf_models = [x for x in models if x in set(W["Model"])]
        for m in wf_models:
            x = W[W["Model"] == m].copy()
            earlier = Sx[Sx["Model"] == m]
            x["EV"], x["THR"] = np.nan, np.nan
            for run, g in x.groupby("Run"):
                lo = int(g["Session_Idx"].min())
                cal = pd.concat([earlier[earlier["Session_Idx"] < lo - rb.HOLD],
                                 x[(x["Run"] != run) & (x["Session_Idx"] < lo - rb.HOLD)]])
                cal = cal[cal["liq"] & cal["can_buy"]].drop_duplicates(["Stock", "Date"], keep="last")
                if len(cal) >= 5000:
                    x.loc[g.index, "EV"] = IsotonicRegression(out_of_bounds="clip").fit(cal["s"], cal["net"]).predict(g["s"])
                    x.loc[g.index, "THR"] = np.quantile(cal.loc[cal["breakout"], "s"], 1 - COVER)
            x["score"] = x["s"]
            tb = x[x["liq"] & x["can_buy"] & x["breakout"] & (x["Session_Idx"] >= w0)]
            pool = tb
            pool_w = pool if pool_w is None else pool_w
            designs = {"EV > 1%": tb[tb["EV"] > rb.EV_MIN],
                       f"Top {COVER:.0%} of breakouts": tb[tb["s"] >= tb["THR"]].assign(EV=lambda z: z["s"])}
            for dname, cand in designs.items():
                wsig.append({"Model": NAMES[m], "Signals": dname, "Last signal day": cand["Date"].max() if len(cand) else None,
                             "Share of breakouts %": 100 * len(cand) / max(len(pool), 1),
                             "Mean net % (tax 10%)": 100 * (cand["ret"] - rb.COST - TAX_HIGH * np.maximum(cand["ret"] - rb.COST, 0)).mean() if len(cand) else np.nan,
                             **{k: v_ for k, v_ in ps.ret_stats(cand, "", rng).items() if k != "Group"}})
                rows.append({"Model": NAMES[m], "Signals": dname,
                             **{k: v_ for k, v_ in pr.session_tests("", cand, pool, rng).items() if k != "Signal set"}})
                if len(cand):
                    c, tr_, inv = rb.simulate(cand, w0, w1, Cf, sessions)
                    prow.append({"Model": NAMES[m], **ps.port_stats(f"walk-forward, {dname}", "test window", c, tr_, inv)})
                    dr = pr.random_picks(cand, pool, rng)
                    mrows.append({"Model": NAMES[m], "Signals": dname, "N": len(cand),
                                  "Model mean net %": 100 * cand["net"].mean(),
                                  "Random picks mean %": dr.mean(), "Random 2.5%": np.percentile(dr, 2.5),
                                  "Random 97.5%": np.percentile(dr, 97.5),
                                  "p (random >= model)": (1 + (dr >= 100 * cand["net"].mean()).sum()) / (1 + len(dr)),
                                  "All breakouts %": 100 * pool["net"].mean(),
                                  "Timing part (pp)": dr.mean() - 100 * pool["net"].mean(),
                                  "Selection part (pp)": 100 * cand["net"].mean() - dr.mean()})

        # ranking per half-year fold (every fold is out-of-sample for its model), and paired IC over all folds
        rk = []
        for m in wf_models:
            for run, g in W[W["Model"] == m].groupby("Run"):
                lo = int(g["Session_Idx"].min())
                prior_f = df.loc[df["Session_Idx"] < lo - rb.HOLD, pf.TARGET].value_counts(normalize=True)
                met = ps.clf_metrics(g[pf.TARGET].to_numpy(), g[["P_DOWN", "P_NONE", "P_UP"]].to_numpy(),
                                     prior_f.reindex(ps.CLASSES).to_numpy())
                trd = g[g["liq"] & g["can_buy"]]
                ic_t, t_t, n_t = ic_stats(trd["Session_Idx"], trd["s"], trd["net"])
                rk.append({"Model": NAMES[m], "Fold": run.replace("wf_", ""), "N": met["N"], "Log-loss": met["Log-loss"],
                           "Log-loss skill %": met["Log-loss skill %"], "AUC UP": met["AUC UP"],
                           "IC (tradable)": ic_t, "t IC": t_t,
                           "t IC (NW)": nw_test(ps.daily_ic(trd["Session_Idx"], trd["s"], trd["net"]))[0], "Sessions": n_t})
        rk = pd.DataFrame(rk).sort_values(["Fold", "Model"])
        table("tF10_walkforward_ranking", rnd(rk),
              "Half-year walk-forward, ranking skill per fold (each fold predicted by a model trained only on earlier data)")
        trd = W[W["liq"] & W["can_buy"]]
        wide = trd.pivot_table(index=["Stock", "Date"], columns="Model", values="s").dropna()
        meta = trd.drop_duplicates(["Stock", "Date"]).set_index(["Stock", "Date"]).loc[wide.index]
        days, net = meta["Session_Idx"].to_numpy(), meta["net"].to_numpy(float)
        ics = {m: ps.daily_ic(days, wide[m].to_numpy(), net) for m in wf_models}
        base = wf_models[0]
        prs = []
        for m in wf_models:
            ic = ics[m].dropna()
            row = {"Model": NAMES[m], "IC (tradable), all folds": ic.mean(), "t IC (NW)": nw_test(ic)[0],
                   "t IC": ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)), "Sessions": len(ic)}
            if m != base:
                dd = (ics[base] - ics[m]).dropna()
                row.update({f"IC difference ({NAMES[base]} minus model)": dd.mean(),
                            "p IC diff": stats.ttest_1samp(dd, 0).pvalue, "Wilcoxon p": stats.wilcoxon(dd).pvalue,
                            "t IC diff (NW)": nw_test(dd)[0], "p IC diff (NW)": nw_test(dd)[1]})
            prs.append(row)
        table("tF11_walkforward_ic_paired", rnd(pd.DataFrame(prs)),
              f"Half-year walk-forward, all folds pooled: daily IC and paired difference with {NAMES[base]} (same rows)")
        # ranking is not profit: net return per daily score decile, and IC among all stocks vs among breakouts
        drows = []
        for m in wf_models:
            x = W[(W["Model"] == m) & (W["Session_Idx"] >= w0) & W["liq"] & W["can_buy"]].copy()
            x["dec"] = x.groupby("Session_Idx")["s"].rank(pct=True).mul(10).clip(upper=9.999).astype(int) + 1
            row = {"Model": NAMES[m], "Rows": len(x)}
            row.update({f"D{d} net %": 100 * v for d, v in x.groupby("dec")["net"].mean().items()})
            b = x[x["breakout"]]
            row.update({"All stocks net %": 100 * x["net"].mean(),
                        "IC, all tradable": ps.daily_ic(x["Session_Idx"], x["s"], x["net"]).mean(),
                        "IC, among breakouts": ps.daily_ic(b["Session_Idx"], b["s"], b["net"], min_n=3).mean(),
                        "Breakouts net %": 100 * b["net"].mean(), "Last day": x["Date"].max()})
            drows.append(row)
        table("tF14_walkforward_deciles", rnd(pd.DataFrame(drows), 3),
              "Half-year walk-forward from 16 July 2024: mean net return per trade by daily score decile "
              "(D1 lowest, D10 highest score), all tradable stocks; IC among all tradable stocks and among breakouts")
        if pool_w is not None:
            c, tr_, inv = rb.simulate(pool_w.assign(EV=1.0, score=pool_w["Volume_Spike"]), w0, w1, Cf, sessions)
            prow.append({"Model": "Breakout rule (no model)", **ps.port_stats("all breakouts", "test window", c, tr_, inv)})
            prow.append({"Model": "Buy and hold (no costs)",
                         **ps.port_stats("liquid stocks", "test window", rb.buy_hold(df, Cf, sessions, w0, w1))})
        if pool_w is not None:
            wsig.append({"Model": "Breakout rule (no model)", "Signals": "all breakouts", "Last signal day": pool_w["Date"].max(),
                         **{k: v_ for k, v_ in ps.ret_stats(pool_w, "", rng).items() if k != "Group"}})
        table("tF13_walkforward_signals", rnd(pd.DataFrame(wsig), 3),
              "Half-year walk-forward signals per trade, from 16 July 2024 (CIs resample sessions)")
        table("tF7_walkforward_sessions", rnd(pd.DataFrame(rows)),
              "Half-year walk-forward (each model retrained every half year; calibrator from earlier out-of-sample "
              "predictions of the same model): signal sessions from 16 July 2024")
        table("tF8_walkforward_portfolio", rnd(pd.DataFrame(prow), 3), "Half-year walk-forward portfolios, test window")
        table("tF9_walkforward_random_picks", rnd(pd.DataFrame(mrows)),
              "Timing or selection? Random picks among breakouts on the model's signal sessions (2,000 draws)")
        log("walk-forward done")

    # ---------------------------------------------------------------- report
    rep = ["# TFT paper: evaluation of the phase 2 models\n",
           f"Generated by `paper_tft_stats.py` from `{a.preds}`. Validation {VAL[0]} .. {VAL[1]}, test {TEST_FROM} .. end.\n"]
    for n, (d, cap) in TABLES.items():
        rep.append(f"**{cap}** (`tables/{n}.csv`)\n\n{ps.md(d)}\n")
    (OUT / "report.md").write_text("\n".join(rep), encoding="utf-8")
    log(f"done -> {OUT}")


if __name__ == "__main__":
    main()

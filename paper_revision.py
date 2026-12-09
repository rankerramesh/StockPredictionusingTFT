"""
Extra analyses for the reviewer's major points on the NEPSE breakout + random-forest paper.
(M6, tuned baselines, and the look-ahead fix are in paper_stats.py; run that first.)

M1  The design is chosen WITHOUT the test set. 63 documented designs = 7 label settings (target / stop / holding
    sessions) x 3 expected-return cut-offs x 3 breakout-volume thresholds. Each design is scored on the validation
    set only, with a cross-fitted calibrator (each validation year is calibrated on the other year). The best
    validation Sharpe is tested once. Deflated Sharpe ratio and probability of backtest overfitting (CSCV) are
    computed on the same grid.
M5  More evidence than ~30 test sessions: a leak-free walk-forward from 2018-07-16 that retrains every half year
    (15 Jan / 16 Jul, as the live system has done from the start), a nested version where each half-year's design is
    chosen only from earlier data, session-level tests, dose-response over all breakouts, and a power analysis.
    --folds year gives the yearly-retraining sensitivity check (output in paper_stats/revision_yearly/).
M2  Timing or selection? Random picks among breakouts on the same sessions, a calendar-only model, seasonal rules
    (no model), and how stable the seasonal pattern is from year to year.

All models leave out Gap_Next_Days and Is_Week_Last (built from the realised next-session date = look-ahead).
Random-forest settings are the ones paper_stats.py selected on validation (summary.json).

Run:     py -3.12 paper_revision.py        (about 40 min on a CPU; --folds year about 30 min)
Output:  paper_stats/revision/  report.md, paper_tables.xlsx, tables.tex, tables/*.csv, figures/*.png, summary.json
"""
import itertools
import json
import sys
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

import paper_stats as ps
import rf_breakout as rb
from paper_stats import (C, CALENDAR, CAT_FEATURES, FEATS, NUM_F, SEED, boot_mean, daily_ic, log, make_model, md,
                         port_stats, proba, ret_stats, rnd, save, table)
from pipeline_config import PipelineConfig
from short_term_train_tft import load_features

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

SUMMARY_IN = ps.OUT / "summary.json"
REV = ps.OUT / "revision"
ps.OUT = REV                                   # table(), save(), write_excel(), write_latex() now write here

LABELS = [(0.08, 0.05, 20), (0.06, 0.05, 20), (0.10, 0.05, 20), (0.08, 0.04, 20), (0.08, 0.06, 20),
          (0.08, 0.05, 10), (0.08, 0.05, 30)]       # (target, stop, holding sessions); first = deployed
EVS = (0.005, 0.01, 0.015)                          # expected net return cut-off
VOLS = (1.25, 1.5, 2.0)                             # breakout volume >= x times the 20-session average
DEF = LABELS[0]
DEPLOYED = (DEF, rb.EV_MIN, rb.BREAKOUT_VOL)
DESIGNS = [(L, ev, v) for L in LABELS for ev in EVS for v in VOLS]
MIN_TRADES = 20                                     # a design needs this many trades to be eligible
FOLD_MD = {"half": ("01-15", "07-16"), "year": ("07-16",)}  # retraining dates, as in rf_breakout.py train
FOLDS = "half"
WF_FROM, NEST_FROM, VAL_MID = "2019-07-16", "2021-07-16", "2023-07-16"
B_MC = 2000
BSM_NAMES = {1: "Baisakh", 2: "Jestha", 3: "Asar", 4: "Shrawan", 5: "Bhadra", 6: "Asoj", 7: "Kartik",
             8: "Mangsir", 9: "Poush", 10: "Magh", 11: "Falgun", 12: "Chaitra"}
FISCAL_ORDER = [4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]
DIV = LinearSegmentedColormap.from_list("div", [C["neg"], "#f2f2f2", C["pos"]])
SERIES = {"Random forest, fixed deployed design": C["rf"], "Breakout rule, no model": C["gbm"],
          "Seasonal rule (BS month), no model": C["lr"], "Random forest, nested design choice": C["mlp"],
          "Buy & hold (liquid stocks, no costs)": C["base"]}


# =================================================================================================================
# helpers
# =================================================================================================================
def lab_name(L):
    return f"+{100 * L[0]:g}%/-{100 * L[1]:g}%/{L[2]}"


def design_name(d):
    L, ev, v = d
    return f"{lab_name(L)}, EV>{100 * ev:g}%, vol>={v:g}x"


def iso_fit(x, y):
    return IsotonicRegression(out_of_bounds="clip").fit(np.asarray(x, float), np.asarray(y, float))


def monthly(c):
    c = c.dropna()
    m = c.resample("ME").last()
    return m.pct_change().fillna(m.iloc[0] - 1.0)


def daily(c):
    c = c.dropna()
    return c.pct_change().fillna(c.iloc[0] - 1.0)


def sharpe_ann(c):
    mr = monthly(c)
    sd = mr.std(ddof=1)
    return mr.mean() / sd * np.sqrt(12) if len(mr) > 2 and sd > 0 else np.nan


def deflated_sharpe(sr, sr_trials, n_trials, T, skew, kurt):
    """Bailey & Lopez de Prado (2014). sr and sr_trials are per-period (monthly, not annualised)."""
    g = 0.5772156649
    sd = np.nanstd(sr_trials, ddof=1)
    sr0 = sd * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    den = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    return sr0, stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(den)) if den > 0 else np.nan


def pbo_cscv(R, S=16):
    """Probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey et al. 2017).
    R: T x N matrix of per-period returns of N designs. Sharpe of a design with no variance = 0."""
    R = np.asarray(R, float)
    T, N = R.shape
    edges = np.linspace(0, T, S + 1).astype(int)
    cnt = np.diff(edges).astype(float)
    s1, s2 = np.add.reduceat(R, edges[:-1], axis=0), np.add.reduceat(R ** 2, edges[:-1], axis=0)
    combos = np.array(list(itertools.combinations(range(S), S // 2)))
    M = np.zeros((len(combos), S))
    M[np.arange(len(combos))[:, None], combos] = 1

    def sr(W):
        n = W @ cnt
        mu = (W @ s1) / n[:, None]
        var = (W @ s2) / n[:, None] - mu ** 2
        return np.where(var > 1e-14, mu / np.sqrt(np.maximum(var, 1e-14)), 0.0)
    IS, OOS = sr(M), sr(1 - M)
    best = IS.argmax(1)
    ob = OOS[np.arange(len(best)), best]
    rank = (OOS < ob[:, None]).sum(1) + 0.5 * ((OOS == ob[:, None]).sum(1) - 1) + 1
    w = rank / (N + 1)
    lam = np.log(w / (1 - w))
    ib = IS[np.arange(len(best)), best]
    return {"Blocks": S, "Combinations": len(combos), "PBO": float((lam <= 0).mean()),
            "Median logit": float(np.median(lam)), "P(OOS Sharpe of IS-best < 0)": float((ob < 0).mean()),
            "Slope OOS on IS Sharpe": float(np.polyfit(ib, ob, 1)[0])}


def cluster_slope(x, y, g):
    """OLS slope of y on x with standard errors clustered by g (sessions)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc, yc = x - x.mean(), y - y.mean()
    sxx = xc @ xc
    b = (xc @ yc) / sxx
    s = pd.Series(xc * (yc - b * xc)).groupby(np.asarray(g)).sum().to_numpy()
    G = len(s)
    se = np.sqrt((s ** 2).sum() * G / (G - 1)) / sxx
    t = b / se
    return b, se, t, 2 * stats.t.sf(abs(t), G - 1)


def session_tests(name, sig, pool, rng):
    """Inference with the SESSION as the unit (trades on one session share the market move)."""
    if len(sig) < 2:
        return {"Signal set": name, "Signals": len(sig)}
    sm = sig.groupby("Session_Idx")["net"].mean() * 100
    bm = pool.groupby("Session_Idx")["net"].mean().reindex(sm.index) * 100
    ex = sm - bm
    n, mu, sd = len(sm), sm.mean(), sm.std(ddof=1)
    month = pd.DatetimeIndex(sig["Date"]).to_period("M").astype(str)
    lo, hi, pm = boot_mean(100 * sig["net"].to_numpy(float), month, rng)
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    need = int(np.ceil((z * sd / mu) ** 2)) if mu > 0 else np.nan
    years = max((sig["Date"].max() - sig["Date"].min()).days / 365.25, 0.25)
    per_year = n / years
    return {"Signal set": name, "Signals": len(sig), "Sessions": n,
            "Mean net per signal %": 100 * sig["net"].mean(), "Mean of session means %": mu,
            "SD of session means %": sd, "t (sessions)": stats.ttest_1samp(sm, 0).statistic,
            "p (sessions)": stats.ttest_1samp(sm, 0).pvalue,
            "Wilcoxon p": stats.wilcoxon(sm).pvalue if n >= 6 else np.nan,
            "Sessions > 0 %": 100 * (sm > 0).mean(),
            "Per-signal mean: 95% CI low (month blocks)": lo, "Per-signal mean: 95% CI high (month blocks)": hi,
            "Per-signal mean: p (month blocks)": pm,
            "Excess over same-session breakouts (pp)": ex.mean(),
            "p excess (sessions)": stats.ttest_1samp(ex, 0).pvalue if n > 2 else np.nan,
            "Power at observed mean": stats.norm.cdf(mu * np.sqrt(n) / sd - stats.norm.ppf(0.975)) if sd > 0 else np.nan,
            "Smallest detectable mean, 80% power (pp)": z * sd / np.sqrt(n),
            "Sessions needed for 80% power": need, "Signal sessions per year": per_year,
            "Years needed at this rate": need / per_year if mu > 0 else np.nan}


def random_picks(sig, pool, rng, B=B_MC):
    """On every session with k signals, pick k breakouts at random from that session's breakouts."""
    pools = {s: g.to_numpy(float) for s, g in pool.groupby("Session_Idx")["net"]}
    tot, k_all = np.zeros(B), 0
    for s, k in sig.groupby("Session_Idx").size().items():
        p = pools[s]
        idx = np.argsort(rng.random((B, len(p))), axis=1)[:, :k]
        tot += p[idx].sum(1)
        k_all += k
    return 100 * tot / k_all


def dose_rows(name, br, ev_col, sc_col, rng):
    rows, trend = [], []
    ev_bins = pd.cut(br[ev_col], [-np.inf, 0, 0.005, 0.01, 0.02, np.inf],
                     labels=["<= 0%", "0 to 0.5%", "0.5 to 1%", "1 to 2%", "> 2%"])
    q = pd.qcut(br[sc_col].rank(method="first"), 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    for binning, b in (("Expected net return (calibrated)", ev_bins), ("Model score quintile", q)):
        codes = b.cat.codes.to_numpy() + 1
        for lvl, g in br.groupby(b, observed=True):
            lo, hi, p = boot_mean(100 * g["net"].to_numpy(float), g["Session_Idx"], rng)
            rows.append({"Set": name, "Binning": binning, "Bin": str(lvl), "N": len(g),
                         "Sessions": g["Session_Idx"].nunique(), "UP %": 100 * (g["label"] == "UP").mean(),
                         "Mean net %": 100 * g["net"].mean(), "95% CI low": lo, "95% CI high": hi,
                         "p (mean = 0)": p})
        ok = codes > 0
        bb, se, t, p = cluster_slope(codes[ok], 100 * br["net"].to_numpy(float)[ok],
                                     br["Session_Idx"].to_numpy()[ok])
        trend.append({"Set": name, "Binning": binning, "Rows": int(ok.sum()),
                      "Sessions": br["Session_Idx"].nunique(), "Slope (pp per bin)": bb,
                      "SE (clustered by session)": se, "t": t, "p": p})
    return rows, trend


# =================================================================================================================
# main
# =================================================================================================================
def main():
    global LABELS, EVS, VOLS, DESIGNS, B_MC, FOLDS, REV
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 label settings, 4 designs, 30 trees")
    ap.add_argument("--folds", choices=("half", "year"), default="half",
                    help="retrain every half year (the method; default) or every year (sensitivity check)")
    a = ap.parse_args()
    FOLDS = a.folds
    if FOLDS == "year":
        REV = REV.parent / "revision_yearly"
        ps.OUT = REV
    if a.quick:
        LABELS, EVS, VOLS, B_MC = LABELS[:2], (0.01,), (1.5, 2.0), 200
        DESIGNS = [(L, ev, v) for L in LABELS for ev in EVS for v in VOLS]
    for sub in ("tables", "figures"):
        (REV / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summ_in = json.loads(SUMMARY_IN.read_text()) if SUMMARY_IN.exists() else {}
    RFG = (summ_in.get("selected_settings") or {}).get("rf") or dict(ps.DEPLOYED_RF)
    if summ_in.get("quick", True):
        log("WARNING: paper_stats.py has not been run in full mode; using the deployed forest settings")
        RFG = dict(ps.DEPLOYED_RF)
    out = {"created": pd.Timestamp.now().isoformat(timespec="seconds"), "rf_settings": RFG,
           "dropped_inputs": ps.LEAKY}
    if a.quick:
        RFG = {**RFG, "n_estimators": 30}
    log(f"Random-forest settings: {RFG}")

    # ---------------------------------------------------------------- data and labels for every label setting
    cfg = PipelineConfig()
    tab, Cf, sessions, _ = rb.build_frame(cfg)
    sid = tab["Session_Idx"].to_numpy()
    trad = (tab["liq"] & tab["can_buy"]).to_numpy(bool)
    tab["nh"] = (tab["New_High_20"] >= 1).to_numpy()
    tab["BSM"] = pd.to_numeric(tab["BS_Month"].astype(str)).astype(int)
    dates = pd.DatetimeIndex(tab["Date"])
    tab["FY"] = np.asarray(rb.fy_label(dates))
    fy0 = np.where(dates.strftime("%m-%d") >= "07-16", dates.year, dates.year - 1)
    fy_start = pd.to_datetime(pd.DataFrame({"year": fy0, "month": 7, "day": 16}))
    tab["FW"] = np.minimum((dates - pd.DatetimeIndex(fy_start)).days // 7 + 1, 52)

    df = load_features(cfg.features_csv)
    n_sess = int(df["Session_Idx"].max()) + 1
    df["code"] = pd.factorize(df["Stock"])[0]
    LAB, saved = {}, (rb.TARGET, rb.STOP, rb.HOLD)
    for L in LABELS:
        rb.TARGET, rb.STOP, rb.HOLD = L
        lb, ret, xoff, _ = rb.trade_outcomes(df, n_sess)
        f = pd.DataFrame({"label": lb, "ret": ret, "xoff": xoff}, index=df.index).reindex(tab.index)
        f["net"] = rb.netf(f["ret"].to_numpy(float))
        LAB[L] = f
    rb.TARGET, rb.STOP, rb.HOLD = saved
    del df
    if not np.allclose(LAB[DEF]["ret"].to_numpy(float), tab["ret"].to_numpy(float), equal_nan=True):
        raise RuntimeError("label recomputation does not reproduce rf_breakout.py labels")
    log(f"Labels for {len(LABELS)} settings computed; deployed setting reproduces rf_breakout.py exactly")

    def first(d):
        return int(sessions.index[sessions >= pd.Timestamp(d)].min())
    v0, v_mid, t0 = first(ps.VAL_FROM), first(VAL_MID), first(ps.TEST_FROM)
    s_last = {L: int(sid[LAB[L]["label"].notna().to_numpy()].max()) for L in LABELS}
    S_END = s_last[DEF]
    starts = sorted(pd.Timestamp(f"{y}-{md}") for y in range(2018, 2100) for md in FOLD_MD[FOLDS])
    starts = [d for d in starts if pd.Timestamp(rb.FOLD0) <= d <= sessions.iloc[-1]]
    folds = []
    for i, d in enumerate(starts):
        hi = first(starts[i + 1]) if i + 1 < len(starts) else int(sid.max()) + 1
        fy = str(rb.fy_label(pd.DatetimeIndex([d]))[0])
        name = fy if FOLDS == "year" else f"{fy} {'H1' if d.month == 7 else 'H2'}"
        folds.append((name, first(d), hi))
    if v0 not in [f[1] for f in folds]:
        raise RuntimeError("no fold starts at the validation boundary; M1 needs that fold's model")
    log(f"Folds ({'every half year' if FOLDS == 'half' else 'every year'}): " + ", ".join(f[0] for f in folds))

    # ---------------------------------------------------------------- fit: 7 label settings x walk-forward folds
    # The fold that starts at the validation boundary is the paper's training split: its model also scores the
    # validation and test sets for M1.
    X = tab[FEATS]
    WF = {L: np.full(len(tab), np.nan) for L in LABELS}
    M1 = {L: np.full(len(tab), np.nan) for L in LABELS}
    extra = {}
    t_fit = time.time()
    for L in LABELS:
        hold = L[2]
        y = LAB[L]["label"]
        lbl = y.notna().to_numpy()
        yv = y.to_numpy(object)
        for name, lo, hi in folds:
            m1 = lo == v0
            trn = lbl & (sid < lo - hold)
            pr = lbl & trad & (sid >= lo) & ((sid < hi) | m1)
            if not pr.any() or trn.sum() < 1000:
                continue
            t_ = time.time()
            m = make_model("rf", **RFG).fit(X[trn], yv[trn].astype(str))
            P = proba(m, X[pr])
            sc = P[:, 2] - P[:, 0]
            ix = np.flatnonzero(pr)
            inside = sid[ix] < hi
            WF[L][ix[inside]] = sc[inside]
            if m1:
                M1[L][ix] = sc
                if L == DEF:
                    extra["full"] = (ix, P[:, 2], sc)
                    for k, num, cat in (("nocal", [f for f in NUM_F if f not in CALENDAR],
                                         [c for c in CAT_FEATURES if c not in CALENDAR]),
                                        ("cal", [f for f in NUM_F if f in CALENDAR],
                                         [c for c in CAT_FEATURES if c in CALENDAR])):
                        mk = make_model("rf", num=num, cat=cat, **RFG).fit(X[trn], yv[trn].astype(str))
                        Pk = proba(mk, X[pr])
                        extra[k] = (ix, Pk[:, 2], Pk[:, 2] - Pk[:, 0])
                        del mk
            del m
            log(f"  {lab_name(L)} fold {name}: trained on {trn.sum():,} rows, scored {pr.sum():,} "
                f"({time.time() - t_:.0f}s)")
    log(f"All fits done ({(time.time() - t_fit) / 60:.1f} min)")
    del X

    META = ["Stock", "Sector", "code", "Date", "Signal_Date", "Session_Idx", "Open", "Volume_Spike", "nh", "BSM",
            "FY", "FW"]

    def rows_for(L):
        m = trad & LAB[L]["label"].notna().to_numpy()
        d = tab.loc[m, META].copy()
        f = LAB[L].loc[m]
        d["label"], d["ret"], d["xoff"], d["net"] = f["label"].astype(str), f["ret"], f["xoff"], f["net"]
        d["wf"], d["m1"] = WF[L][m], M1[L][m]
        return d
    RR = {L: rows_for(L) for L in LABELS}

    def sim(cand, s0, s1):
        return rb.simulate(cand, s0, s1, Cf, sessions)

    def brk(d, vol):
        return d[d["nh"] & (d["Volume_Spike"] >= vol)]

    # ================================================================ M1: choose the design on validation only
    log("M1: 63 designs on validation (cross-fitted calibrator), then test")
    VT, m1_rows, cval, ctest = {}, [], {}, {}
    for L in LABELS:
        hold, R = L[2], RR[L]
        val = R[(R["Session_Idx"] >= v0) & (R["Session_Idx"] < t0 - hold)].copy()
        tst = R[R["Session_Idx"] >= t0].copy()
        A = val[val["Session_Idx"] < v_mid - hold]
        Bh = val[val["Session_Idx"] >= v_mid + hold]
        isoA, isoB = iso_fit(A["m1"], A["net"]), iso_fit(Bh["m1"], Bh["net"])
        val["EV"] = np.where(val["Session_Idx"] < v_mid, isoB.predict(val["m1"]), isoA.predict(val["m1"]))
        tst["EV"] = iso_fit(val["m1"], val["net"]).predict(tst["m1"])
        val["score"], tst["score"] = val["m1"], tst["m1"]
        VT[L] = (val, tst)
        for ev in EVS:
            for vol in VOLS:
                d = (L, ev, vol)
                cv, ct = brk(val, vol), brk(tst, vol)
                cv, ct = cv[cv["EV"] > ev], ct[ct["EV"] > ev]
                c1, tr1, i1 = sim(cv, v0, t0 - 1)
                c2, tr2, i2 = sim(ct, t0, s_last[L])
                cval[d], ctest[d] = c1, c2
                a, b = port_stats("", "", c1, tr1, i1), port_stats("", "", c2, tr2, i2)
                m1_rows.append({"Design": design_name(d), "Target %": 100 * L[0], "Stop %": 100 * L[1],
                                "Hold (sessions)": L[2], "EV cut-off %": 100 * ev, "Volume x": vol,
                                "Val trades": a["Trades"], "Val Sharpe": a["Sharpe"], "Val CAGR %": a["CAGR %"],
                                "Val max DD %": a["Max drawdown %"], "Test trades": b["Trades"],
                                "Test signal sessions": ct["Session_Idx"].nunique(), "Test Sharpe": b["Sharpe"],
                                "Test CAGR %": b["CAGR %"], "Test max DD %": b["Max drawdown %"],
                                "Test PSR": b["PSR (SR>0)"], "Deployed": d == DEPLOYED})
    g63 = pd.DataFrame(m1_rows)
    elig = (g63["Val trades"] >= MIN_TRADES) & g63["Val Sharpe"].notna()
    if not elig.any():
        log(f"  WARNING: no design has >= {MIN_TRADES} validation trades; choosing among all designs")
        elig = g63["Val Sharpe"].notna()
    ci = g63.loc[elig, "Val Sharpe"].idxmax()
    chosen = DESIGNS[ci]
    di = DESIGNS.index(DEPLOYED)
    g63["Chosen on validation"] = g63.index == ci
    g63["Val rank"] = g63["Val Sharpe"].rank(ascending=False, method="min")
    g63["Test rank"] = g63["Test Sharpe"].rank(ascending=False, method="min")
    rho = stats.spearmanr(g63["Val Sharpe"], g63["Test Sharpe"], nan_policy="omit")
    log(f"  chosen: {design_name(chosen)} (val Sharpe {g63.loc[ci, 'Val Sharpe']:.2f}, "
        f"test Sharpe {g63.loc[ci, 'Test Sharpe']:.2f}); deployed test CAGR {g63.loc[di, 'Test CAGR %']:.2f}%")
    chk = ps.OUT.parent / "tables" / "t13_portfolio.csv"
    if chk.exists():
        t13 = pd.read_csv(chk)
        r = t13[(t13["Set"] == "Test") & (t13["Strategy"] == "Random forest signals")]
        if len(r):
            log(f"  check vs paper_stats t13 (test, RF signals): CAGR {r['CAGR %'].iloc[0]:.3f}% there, "
                f"{g63.loc[di, 'Test CAGR %']:.3f}% here")

    bh_v = port_stats("", "", rb.buy_hold(tab, Cf, sessions, v0, t0 - 1))
    bh_t = port_stats("", "", rb.buy_hold(tab, Cf, sessions, t0, S_END))
    cols = ["Val trades", "Val Sharpe", "Val CAGR %", "Test trades", "Test signal sessions", "Test Sharpe",
            "Test CAGR %", "Test max DD %", "Test PSR"]
    s1 = [{"Strategy": "Design chosen on validation: " + design_name(chosen), **g63.loc[ci, cols].to_dict()},
          {"Strategy": "Deployed design: " + design_name(DEPLOYED), **g63.loc[di, cols].to_dict()},
          {"Strategy": f"Median of all {len(DESIGNS)} designs", **g63[cols].median().to_dict()},
          {"Strategy": "Buy & hold (liquid stocks, no costs)", "Val Sharpe": bh_v["Sharpe"],
           "Val CAGR %": bh_v["CAGR %"], "Test Sharpe": bh_t["Sharpe"], "Test CAGR %": bh_t["CAGR %"],
           "Test max DD %": bh_t["Max drawdown %"], "Test PSR": bh_t["PSR (SR>0)"]}]
    table("tR1_design_selection", rnd(pd.DataFrame(s1), 3),
          f"M1. Design chosen with the validation set only (highest validation Sharpe, >= {MIN_TRADES} trades), then "
          "tested once. Validation uses a cross-fitted calibrator; test uses the calibrator fitted on all validation "
          "data. Sharpe from monthly returns")
    table("tR2_design_grid", rnd(g63.sort_values("Val Sharpe", ascending=False), 3),
          f"M1. All {len(DESIGNS)} designs: label setting (target/stop/holding sessions) x expected-return cut-off x "
          "breakout volume, sorted by validation Sharpe")

    # multiple-testing checks on the documented grid
    srm = {d: monthly(cval[d]) for d in DESIGNS}
    sr_tr = np.array([m.mean() / m.std(ddof=1) if m.std(ddof=1) > 0 else np.nan for m in srm.values()])
    mc = srm[chosen]
    sr_c = mc.mean() / mc.std(ddof=1)
    sr0, dsr = deflated_sharpe(sr_c, sr_tr, len(DESIGNS), len(mc), stats.skew(mc), stats.kurtosis(mc, fisher=False))
    Rm = pd.DataFrame({i: pd.concat([daily(cval[d]), daily(ctest[d])]) for i, d in enumerate(DESIGNS)}).dropna()
    pbo = pbo_cscv(Rm.to_numpy(), 16)
    mt = [("Designs tried (documented grid)", len(DESIGNS)),
          ("Designs with >= 20 validation trades", int(elig.sum())),
          ("Validation months", len(mc)),
          ("Chosen design, monthly Sharpe (validation)", sr_c),
          ("Expected best monthly Sharpe under no skill (SR0)", sr0),
          ("Deflated Sharpe ratio (validation, probability true SR > SR0)", dsr),
          ("Test PSR of chosen design (one test, no selection)", g63.loc[ci, "Test PSR"]),
          ("Spearman rho, validation vs test Sharpe (all designs)", rho.statistic),
          ("p-value of that rho", rho.pvalue),
          ("Test Sharpe > 0, share of designs %", 100 * (g63["Test Sharpe"] > 0).mean()),
          ("Rank of chosen design on test", f"{int(g63.loc[ci, 'Test rank'])} of {len(DESIGNS)}"),
          ("CSCV period (validation + test sessions)", f"{Rm.index[0].date()} .. {Rm.index[-1].date()}, "
                                                        f"{len(Rm)} sessions"),
          *[(f"CSCV: {k}", v) for k, v in pbo.items()]]
    table("tR3_multiple_testing", pd.DataFrame([(a, b if isinstance(b, str) else round(float(b), 4))
                                                for a, b in mt], columns=["Item", "Value"]),
          "M1. Multiple-testing checks on the documented 63-design grid. DSR: Bailey & Lopez de Prado. PBO: "
          "combinatorially symmetric cross-validation on daily returns, 16 blocks")
    out["M1"] = {"chosen": design_name(chosen), "dsr": dsr, "pbo": pbo["PBO"], "rho_val_test": rho.statistic}

    # ================================================================ M5: walk-forward, nested choice
    unit = "half year" if FOLDS == "half" else "year"
    log(f"M5: leak-free walk-forward for all designs (retrained every {unit})")
    for L in LABELS:
        R, hold = RR[L], L[2]
        R["EV"] = np.nan
        for name, lo, hi in folds:
            cal = R[(R["Session_Idx"] < lo - hold) & R["wf"].notna()]
            g = (R["Session_Idx"] >= lo) & (R["Session_Idx"] < hi) & R["wf"].notna()
            if len(cal) >= 5000 and g.any():
                R.loc[g, "EV"] = iso_fit(cal["wf"], cal["net"]).predict(R.loc[g, "wf"])
        R["score"] = R["wf"]
    s_wf, s_nest = first(WF_FROM), first(NEST_FROM)
    wfc = {}
    for d in DESIGNS:
        L, ev, vol = d
        cand = brk(RR[L], vol)
        cand = cand[cand["EV"] > ev]
        wfc[d] = (cand, *sim(cand, s_wf, S_END))
    picks, parts, pools = [], [], []
    for name, lo, hi in folds:
        if lo < s_nest or lo > S_END:
            continue
        when = sessions[lo]
        scores = {}
        for d in DESIGNS:
            _, c, t, _ = wfc[d]
            n_tr = int((pd.to_datetime(t["Buy_Date"]) < when).sum()) if len(t) else 0
            if n_tr >= MIN_TRADES:
                scores[d] = sharpe_ann(c[c.index < when])
        scores = {d: v for d, v in scores.items() if np.isfinite(v)}
        best = max(scores, key=scores.get) if scores else DEPLOYED
        order = sorted(scores, key=scores.get, reverse=True)
        picks.append({"Period": name, "Design chosen from earlier data": design_name(best),
                      "Its Sharpe on earlier data": scores.get(best, np.nan),
                      "Rank of deployed design": order.index(DEPLOYED) + 1 if DEPLOYED in scores else np.nan,
                      "Eligible designs": len(scores)})
        cand = wfc[best][0]
        parts.append(cand[(cand["Session_Idx"] >= lo) & (cand["Session_Idx"] < hi)])
        pb = brk(RR[best[0]], best[2])
        pools.append(pb[(pb["Session_Idx"] >= lo) & (pb["Session_Idx"] < hi)])
    nest_cand, nest_pool = pd.concat(parts), pd.concat(pools)
    curves = {"nest": {"Random forest, nested design choice": sim(nest_cand, s_nest, S_END)}}
    rd = RR[DEF]
    rule = brk(rd, rb.BREAKOUT_VOL).assign(EV=1.0, score=lambda x: x["Volume_Spike"])
    bd = brk(rd, rb.BREAKOUT_VOL)
    seas = pd.Series(np.nan, index=bd.index)
    for name, lo, hi in folds:                          # seasonal rule, refitted at every fold on earlier data
        pre = bd[bd["Session_Idx"] < lo - rb.HOLD]
        g = (bd["Session_Idx"] >= lo) & (bd["Session_Idx"] < hi)
        if len(pre) >= 200 and g.any():
            seas[g] = bd.loc[g, "BSM"].map(pre.groupby("BSM")["net"].mean())
    seas_wf = bd.assign(EV=seas, score=bd["Volume_Spike"])
    seas_wf = seas_wf[seas_wf["EV"] > rb.EV_MIN]
    for key, s0 in (("wf", s_wf), ("nest", s_nest)):
        cv = curves.setdefault(key, {})
        cv["Random forest, fixed deployed design"] = sim(wfc[DEPLOYED][0], s0, S_END)
        cv["Seasonal rule (BS month), no model"] = sim(seas_wf, s0, S_END)
        cv["Breakout rule, no model"] = sim(rule, s0, S_END)
        cv["Buy & hold (liquid stocks, no costs)"] = (rb.buy_hold(tab, Cf, sessions, s0, S_END), None, None)
    prow, yrow = [], []
    for key, label in (("wf", f"Walk-forward {sessions[s_wf].date()} .. {sessions[S_END].date()}"),
                       ("nest", f"Nested walk-forward {sessions[s_nest].date()} .. {sessions[S_END].date()}")):
        per = label.split(" ", 2)[-1] if key == "wf" else label.split(" ", 2)[-1]
        for nm, (c, t, inv) in curves[key].items():
            prow.append({"Set": label, **port_stats(nm, per, c, t, inv),
                         "Signal sessions": t["Buy_Date"].nunique() if t is not None and len(t) else np.nan})
    # fixed strategies from the long walk-forward window; the nested strategy only exists in its own window
    by_year = {**curves["wf"], "Random forest, nested design choice": curves["nest"]["Random forest, nested design choice"]}
    for nm, (c, _, _) in by_year.items():
        for fy, r in rb.fy_returns(c).items():
            yrow.append({"Fiscal year": fy, "Strategy": nm, "Return %": 100 * r})
    pcols = ["Set", "Strategy", "Period", "Trades", "Signal sessions", "Win %", "Avg net/trade %", "Profit factor",
             "Time invested %", "Total return %", "CAGR %", "Ann. volatility %", "Sharpe", "Max drawdown %",
             "PSR (SR>0)", "Positive months %"]
    table("tR4_walkforward_portfolio", rnd(pd.DataFrame(prow).reindex(columns=pcols), 3),
          f"M5. Leak-free walk-forward portfolios, retrained every {unit}. Each period is predicted by a forest "
          "trained only on earlier data "
          f"({rb.HOLD}-session purge, or the holding period of the label setting); the calibrator uses earlier "
          "periods' out-of-sample rows only. Nested: at each retraining, the design is the best of the 63 on all "
          "earlier data "
          f"(>= {MIN_TRADES} trades). Seasonal rule: breakouts in Nepali months whose earlier mean breakout net "
          "return was > 1%")
    table("tR5_nested_choices", rnd(pd.DataFrame(picks), 3),
          f"M5. Design chosen at each retraining (every {unit}) by the nested walk-forward, from earlier data only")
    yt = pd.DataFrame(yrow).drop_duplicates(["Fiscal year", "Strategy"], keep="first")
    yt = yt.pivot(index="Fiscal year", columns="Strategy", values="Return %").reindex(columns=list(SERIES))
    table("tR6_walkforward_by_year", rnd(yt.reset_index(), 2),
          "M5. Return by Nepali fiscal year (first and last years partial; nested starts in "
          f"{folds[[f[1] for f in folds].index(s_nest)][0]})")

    # session-level inference and power
    val_d, tst_d = VT[DEF]
    sig_test = brk(tst_d, rb.BREAKOUT_VOL)
    sig_test = sig_test[sig_test["EV"] > rb.EV_MIN]
    ch_val, ch_tst = VT[chosen[0]]
    sig_ch = brk(ch_tst, chosen[2])
    sig_ch = sig_ch[sig_ch["EV"] > chosen[1]]
    wf_sig = wfc[DEPLOYED][0]
    wf_sig = wf_sig[wf_sig["Session_Idx"] >= s_wf]
    wf_pool = bd[bd["Session_Idx"] >= s_wf]
    nest_sig = nest_cand[nest_cand["Session_Idx"] >= s_nest]
    sets = [("Test, deployed design (paper's main result)", sig_test, brk(tst_d, rb.BREAKOUT_VOL)),
            ("Test, design chosen on validation", sig_ch, brk(ch_tst, chosen[2])),
            (f"Walk-forward from {sessions[s_wf].date()}, deployed design", wf_sig, wf_pool),
            (f"Nested walk-forward from {sessions[s_nest].date()}", nest_sig, nest_pool)]
    st = pd.DataFrame([session_tests(n, s, p, rng) for n, s, p in sets])
    table("tR7_session_level_tests", rnd(st, 4),
          "M5. Inference with the session as the unit (every qualifying signal, equal weight, before portfolio "
          "limits). Excess = signal mean minus the mean of all breakouts on the same session (stock selection with "
          "timing held fixed). Power: two-sided 5% test of the mean of session means")
    out["M5_sessions"] = st.set_index("Signal set")[["Sessions", "Mean of session means %", "p (sessions)",
                                                    "Sessions needed for 80% power"]].to_dict("index")

    # dose-response
    dr, trn_rows = [], []
    for name, br, evc, scc in (("Test (single model)", brk(tst_d, rb.BREAKOUT_VOL), "EV", "score"),
                               (f"Walk-forward from {sessions[s_wf].date()}",
                                wf_pool[wf_pool["EV"].notna()].assign(EV_wf=lambda x: rd.loc[x.index, "EV"],
                                                                     sc_wf=lambda x: rd.loc[x.index, "wf"]),
                                "EV_wf", "sc_wf")):
        a, b = dose_rows(name, br, evc, scc, rng)
        dr += a
        trn_rows += b
    dr = pd.DataFrame(dr)
    table("tR8_dose_response", rnd(dr, 3),
          "M5. Dose-response: every tradable breakout (not only signals), grouped by the model's calibrated expected "
          "net return or by score quintile. CIs resample whole sessions")
    table("tR9_dose_trend", rnd(pd.DataFrame(trn_rows), 4),
          "M5. Linear trend of net return across the groups of Table tR8 (OLS, standard errors clustered by session)")

    # ================================================================ M2: timing or selection?
    log("M2: random picks, calendar-only model, seasonal rules, persistence")
    mc_rows, draws = [], {}
    for name, s, p in (sets[0], sets[2]):
        dr_ = random_picks(s, p, rng)
        draws[name] = (dr_, 100 * s["net"].mean(), 100 * p["net"].mean())
        same = 100 * p[p["Session_Idx"].isin(s["Session_Idx"])]["net"].mean()
        mc_rows.append({"Signal set": name, "Signals": len(s), "Sessions": s["Session_Idx"].nunique(),
                        "Model signals mean net %": 100 * s["net"].mean(),
                        "Random picks, same sessions: mean %": dr_.mean(),
                        "Random picks 2.5%": np.percentile(dr_, 2.5), "Random picks 97.5%": np.percentile(dr_, 97.5),
                        "p (random >= model)": (1 + (dr_ >= 100 * s["net"].mean()).sum()) / (1 + len(dr_)),
                        "All breakouts on those sessions %": same,
                        "All breakouts, all sessions %": 100 * p["net"].mean(),
                        "Timing part (pp)": dr_.mean() - 100 * p["net"].mean(),
                        "Selection part (pp)": 100 * s["net"].mean() - dr_.mean()})
    table("tR10_random_picks", rnd(pd.DataFrame(mc_rows), 3),
          f"M2. Same sessions, random stocks: on each session with k model signals, k breakouts are drawn at random "
          f"({B_MC:,} draws). Timing part = random picks on the signal sessions minus all breakouts; selection part = "
          "model signals minus random picks on the same sessions")

    rows = []
    for k, nm in (("full", "Random forest, all inputs"), ("nocal", "Random forest, no calendar inputs"),
                  ("cal", f"Random forest, calendar inputs only ({len(CALENDAR)})")):
        ix, pu, sc = extra[k]
        s_ = pd.Series(sc, index=tab.index[ix])
        p_ = pd.Series(pu, index=tab.index[ix])
        v = val_d.assign(sc=s_.reindex(val_d.index))
        te = tst_d.assign(sc=s_.reindex(tst_d.index), pu=p_.reindex(tst_d.index))
        te["EV"], te["score"] = iso_fit(v["sc"], v["net"]).predict(te["sc"]), te["sc"]
        ic = daily_ic(te["Session_Idx"], te["sc"], te["net"])
        sg = brk(te, rb.BREAKOUT_VOL)
        sg = sg[sg["EV"] > rb.EV_MIN]
        c, t, inv = sim(sg, t0, S_END)
        rows.append({"Strategy": nm, "AUC UP (tradable)": roc_auc_score(te["label"] == "UP", te["pu"]),
                     "Mean daily IC": ic.mean() if len(ic) else np.nan,
                     **{k2: v2 for k2, v2 in ret_stats(sg, nm, rng).items() if k2 != "Group"},
                     **{k2: v2 for k2, v2 in port_stats(nm, "", c, t, inv).items() if k2 in
                        ("Trades", "CAGR %", "Sharpe", "Max drawdown %")}})
    pre = bd[bd["Session_Idx"] < t0 - rb.HOLD]
    mm = pre.groupby("BSM")["net"].mean()
    wk = pre.groupby("FW")["net"].agg(["mean", "size"])
    tb = brk(tst_d, rb.BREAKOUT_VOL)
    ev_m = tb["BSM"].map(mm)
    ev_w = tb["FW"].map(wk["mean"].where(wk["size"] >= 30)).fillna(ev_m)
    for nm, ev in (("Seasonal rule: BS month, no model", ev_m), ("Seasonal rule: fiscal week, no model", ev_w)):
        sg = tb.assign(EV=ev, score=tb["Volume_Spike"])
        sg = sg[sg["EV"] > rb.EV_MIN]
        c, t, inv = sim(sg, t0, S_END)
        rows.append({"Strategy": nm, **{k2: v2 for k2, v2 in ret_stats(sg, nm, rng).items() if k2 != "Group"},
                     **{k2: v2 for k2, v2 in port_stats(nm, "", c, t, inv).items() if k2 in
                        ("Trades", "CAGR %", "Sharpe", "Max drawdown %")}})
    c, t, inv = sim(tb.assign(EV=1.0, score=tb["Volume_Spike"]), t0, S_END)
    rows.append({"Strategy": "Breakout rule, no model",
                 **{k2: v2 for k2, v2 in ret_stats(tb, "", rng).items() if k2 != "Group"},
                 **{k2: v2 for k2, v2 in port_stats("", "", c, t, inv).items() if k2 in
                    ("Trades", "CAGR %", "Sharpe", "Max drawdown %")}})
    rows.append({"Strategy": "Buy & hold (liquid stocks, no costs)",
                 **{k2: v2 for k2, v2 in bh_t.items() if k2 in ("CAGR %", "Sharpe", "Max drawdown %")}})
    tv = pd.DataFrame(rows).rename(columns={"N": "Signals", "Sessions": "Signal sessions"})
    keep = ["Strategy", "AUC UP (tradable)", "Mean daily IC", "Signals", "Signal sessions", "UP %", "Mean net %",
            "95% CI low", "95% CI high", "p (session bootstrap)", "Trades", "CAGR %", "Sharpe", "Max drawdown %"]
    table("tR11_timing_vs_selection_test", rnd(tv.reindex(columns=keep), 4),
          "M2. Test set: is the skill timing or stock selection? Models trained on the training split and "
          "calibrated on validation; seasonal rules use the mean breakout net return per Nepali month (or fiscal "
          "week, >= 30 breakouts, else month) in all pre-test data. Signals = breakouts with expected net > 1%. "
          "A calendar-only score is the same for every stock on a session, so its daily IC is undefined")

    # persistence of the seasonal pattern
    pr_rows, sm_rows = [], []
    for uname, U in (("All tradable stock-days", rd), ("Breakouts", bd)):
        for pname, key, min_ok, min_n, min_s in (("BS month", "BSM", 6, 20, 5), ("Fiscal week", "FW", 26, 10, 3)):
            gk = U.groupby(["FY", key])
            P = gk["net"].mean().unstack() * 100
            P = P.where((gk.size().unstack() >= min_n) & (gk["Session_Idx"].nunique().unstack() >= min_s))
            yrs = list(P.index)
            rr = []
            for i in range(1, len(yrs)):
                prev, cur = P.loc[yrs[:i]].mean(), P.loc[yrs[i]]
                ok = cur.notna() & prev.notna()
                if ok.sum() < min_ok:
                    continue
                r = stats.spearmanr(cur[ok], prev[ok])
                rr.append(r.statistic)
                pr_rows.append({"Universe": uname, "Profile": pname, "Fiscal year": yrs[i],
                                "Cells compared": int(ok.sum()), "Spearman rho with earlier years": r.statistic,
                                "p": r.pvalue})
            rr = np.array(rr)
            sm_rows.append({"Universe": uname, "Profile": pname, "Years tested": len(rr),
                            "Mean rho": rr.mean(), "Years with rho > 0": int((rr > 0).sum()),
                            "t (mean rho = 0)": stats.ttest_1samp(rr, 0).statistic if len(rr) > 2 else np.nan,
                            "p": stats.ttest_1samp(rr, 0).pvalue if len(rr) > 2 else np.nan})
    table("tR12_seasonal_persistence", rnd(pd.DataFrame(sm_rows), 4),
          "M2. Does the seasonal pattern repeat? Each fiscal year's profile of mean net return (by Nepali month or "
          "fiscal week) is correlated with the average profile of all earlier years")
    table("tR13_seasonal_persistence_by_year", rnd(pd.DataFrame(pr_rows), 4),
          "M2. Year-by-year detail of Table tR12")
    hn = rd.groupby(["FY", "BSM"])["Session_Idx"].nunique().unstack().reindex(columns=FISCAL_ORDER)
    hm = (rd.groupby(["FY", "BSM"])["net"].mean().unstack().reindex(columns=FISCAL_ORDER) * 100).where(hn >= 5)
    hmt = hm.round(2)
    hmt.columns = [BSM_NAMES[c] for c in hmt.columns]
    table("tR14_month_by_year", hmt.reset_index(),
          "M2. Mean net return % of all tradable stock-days by fiscal year and Nepali month (buy-day month); "
          "cells with fewer than 5 sessions left blank")

    # ---------------------------------------------------------------- figures
    log("Drawing figures...")
    fig_designs(g63, ci, di, rho.statistic)
    fig_walkforward(curves)
    fig_dose(dr)
    fig_random(draws)
    fig_heatmap(hm, hn)

    # ---------------------------------------------------------------- outputs
    out["M2_random_picks"] = pd.DataFrame(mc_rows).round(4).to_dict("records")
    out["folds"] = FOLDS
    for n, cap_ in (("tR15_leak_decomposition", "Live record vs this walk-forward, one change at a time: look-ahead "
                     "inputs, leaf size, retraining schedule (paper_leak_check.py)"),
                    ("tR16_schedule_split", "Retraining schedule split into forest refit and calibrator refit; "
                     "clean inputs, leaf 400 (paper_schedule_check.py)"),
                    ("tR17_schedule_by_year", "Return by fiscal year for the four refit schedules of Table tR16 "
                     "(paper_schedule_check.py)"),
                    ("tR18_walkforward_sessions_by_year", "Session-level tests of the half-year walk-forward signals "
                     "by fiscal year and without the 2020/21 boom (paper_wf_by_year.py)")):
        f = REV / "tables" / f"{n}.csv"
        if f.exists():                                  # written by the two check scripts, not by this one
            table(n, pd.read_csv(f), cap_)
    (REV / "summary.json").write_text(json.dumps(out, indent=2, default=str))
    ps.write_excel()
    ps.write_latex()
    write_report()
    log(f"Done. Output in {REV}")


# =================================================================================================================
# figures
# =================================================================================================================
def fig_designs(g, ci, di, rho):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ok = g["Val trades"] >= MIN_TRADES
    ax.axhline(0, color=C["text2"], lw=0.6)
    ax.axvline(0, color=C["text2"], lw=0.6)
    ax.scatter(g.loc[ok, "Val Sharpe"], g.loc[ok, "Test Sharpe"], s=24, color=C["base"], alpha=0.8,
               edgecolor="white", lw=0.6, label=f"Design ({ok.sum()} with >= {MIN_TRADES} validation trades)")
    if (~ok).any():
        ax.scatter(g.loc[~ok, "Val Sharpe"], g.loc[~ok, "Test Sharpe"], s=24, facecolor="none",
                   edgecolor=C["base"], lw=0.8, label="Too few validation trades")
    marks = [(ci, C["rf"], "Chosen on validation")] if ci != di else [(ci, C["rf"], "Chosen = deployed")]
    if ci != di:
        marks.append((di, C["gbm"], "Deployed design"))
    for i, col, txt in marks:
        ax.scatter([g.loc[i, "Val Sharpe"]], [g.loc[i, "Test Sharpe"]], s=70, color=col, edgecolor="white", lw=1.2,
                   zorder=3, label=txt)
    v = g[["Val Sharpe", "Test Sharpe"]].to_numpy(float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color=C["base"])
    ax.text(0.02, 0.98, f"Spearman rho = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xlabel("Validation Sharpe (FY2022/23 to FY2023/24)")
    ax.set_ylabel("Test Sharpe (FY2024/25 to latest)")
    ax.set_title(f"{len(g)} designs: validation vs test")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "figR1_design_val_vs_test")


def fig_walkforward(curves):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, key, title in ((axes[0], "wf", "(a) Walk-forward, fixed designs"),
                           (axes[1], "nest", "(b) Nested: design re-chosen at each retraining")):
        lo, hi = np.inf, 0
        for nm, col in SERIES.items():
            if nm not in curves[key]:
                continue
            c = curves[key][nm][0].dropna()
            ax.plot(c.index, c.to_numpy(), color=col, lw=1.2 if "Buy" in nm else 1.7, label=nm)
            lo, hi = min(lo, c.min()), max(hi, c.max())
        ax.axhline(1, color=C["text2"], lw=0.6)
        ax.set_yscale("log")
        ticks = [t for t in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 2, 2.5, 3, 4) if lo * 0.95 <= t <= hi * 1.05]
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("Portfolio value (start = 1)")
    h, l_ = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l_:
                h.append(hh)
                l_.append(ll)
    fig.legend(h, l_, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "figR2_walkforward_equity")


def fig_dose(dr):
    d = dr[dr["Binning"] == "Model score quintile"]
    sets = list(dict.fromkeys(d["Set"]))
    fig, axes = plt.subplots(1, len(sets), figsize=(7.2, 3.0), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, sets):
        g = d[d["Set"] == s].reset_index(drop=True)
        x = np.arange(len(g))
        cols = [C["pos"] if m >= 0 else C["neg"] for m in g["Mean net %"]]
        ax.bar(x, g["Mean net %"], color=cols, width=0.62, edgecolor="white", linewidth=2)
        ax.errorbar(x, g["Mean net %"], yerr=[g["Mean net %"] - g["95% CI low"], g["95% CI high"] - g["Mean net %"]],
                    fmt="none", ecolor=C["text"], elinewidth=1, capsize=3)
        ax.axhline(0, color=C["text2"], lw=0.6)
        ax.set_xticks(x, [b.split(" ")[0] + "\n" + f"n={n:,}" for b, n in zip(g["Bin"], g["N"])], fontsize=7)
        ax.set_title(s)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean net return per trade (%)")
    fig.supxlabel("Model score quintile among breakouts (Q5 = highest); 95% CIs resample sessions", fontsize=8)
    save(fig, "figR3_dose_response")


def fig_random(draws):
    fig, axes = plt.subplots(1, len(draws), figsize=(7.2, 2.8), layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, (nm, (d, actual, allb)) in zip(axes, draws.items()):
        ax.hist(d, bins=40, color=C["base"], alpha=0.6, edgecolor="white", linewidth=0.5)
        ax.axvline(actual, color=C["rf"], lw=2)
        ax.axvline(allb, color=C["gbm"], lw=1.5, ls="--")
        top = ax.get_ylim()[1]
        x0, x1 = ax.get_xlim()
        for xv, txt, yy in ((actual, "model signals", 0.95), (allb, "all breakouts", 0.80)):
            right = xv > x0 + 0.6 * (x1 - x0)
            ax.text(xv, top * yy, (txt + " ") if right else (" " + txt), color=C["text"], fontsize=7, va="top",
                    ha="right" if right else "left")
        ax.set_title(nm.split(",")[0] if len(nm) > 40 else nm, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Number of draws")
    fig.supxlabel("Mean net return of random picks among breakouts on the model's signal sessions (%)", fontsize=8)
    save(fig, "figR4_random_picks")


def fig_heatmap(hm, hn):
    M = hm.to_numpy(float)
    v = np.nanpercentile(np.abs(M), 95)
    cmap = DIV.copy()
    cmap.set_bad("#ffffff")
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(hm) + 1.2))
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-v, vmax=v, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.8,
                        color="white" if abs(M[i, j]) > 0.6 * v else C["text"])
    ax.set_xticks(range(M.shape[1]), [BSM_NAMES[c] for c in hm.columns], rotation=30)
    ax.set_yticks(range(M.shape[0]), hm.index)
    ax.grid(False)
    ax.set_title("Mean net return of a trade (%) by fiscal year and Nepali month, all tradable stock-days")
    save(fig, "figR5_month_by_year")


# =================================================================================================================
# report
# =================================================================================================================
def write_report():
    T = {n: df for n, (df, _) in ps.TABLES.items()}
    cap = {n: c for n, (_, c) in ps.TABLES.items()}

    def sec(n):
        return f"**{cap[n]}** (`tables/{n}.csv`)\n\n{md(T[n])}\n"
    top = T["tR2_design_grid"].head(15)
    rep = ["# Revision analyses for the reviewer's major points\n",
           "Generated by `paper_revision.py`. Inputs Gap_Next_Days and Is_Week_Last are left out of every model "
           "(look-ahead). Tables are also in `paper_tables.xlsx` and `tables.tex`.\n",
           "## M1. Design chosen without the test set\n", sec("tR1_design_selection"),
           f"**Top 15 of {len(T['tR2_design_grid'])} designs by validation Sharpe** (full list: "
           "`tables/tR2_design_grid.csv`)\n\n" + md(top) + "\n", sec("tR3_multiple_testing"),
           "Figure: `figR1_design_val_vs_test.png`.\n",
           "## M5. Evidence beyond the 29 test sessions\n", sec("tR4_walkforward_portfolio"),
           sec("tR5_nested_choices"), sec("tR6_walkforward_by_year"), "Figure: `figR2_walkforward_equity.png`.\n",
           sec("tR7_session_level_tests"), sec("tR8_dose_response"), sec("tR9_dose_trend"),
           "Figure: `figR3_dose_response.png`.\n",
           "## M2. Timing or stock selection?\n", sec("tR10_random_picks"), "Figure: `figR4_random_picks.png`.\n",
           sec("tR11_timing_vs_selection_test"), sec("tR12_seasonal_persistence"),
           sec("tR14_month_by_year"), "Figure: `figR5_month_by_year.png`. Detail: `tables/tR13_*.csv`.\n",
           *(["## Look-ahead inputs and the retraining schedule\n",
              *[sec(n) for n in ("tR15_leak_decomposition", "tR16_schedule_split", "tR17_schedule_by_year",
                                   "tR18_walkforward_sessions_by_year")
                if n in T]] if "tR15_leak_decomposition" in T else []),
           "## Notes\n",
           "- The 63-design grid is documented here, but the deployed design came from earlier research on "
           "2019-2026 data. That history cannot be undone; the validation-only choice in M1 is the clean test.\n",
           f"- The walk-forward here retrains every {'half year' if FOLDS == 'half' else 'year'}. It leaves out "
           "the look-ahead inputs and uses the validation-selected leaf size, so it differs from the production "
           "record in `rf_breakout/` (half-year folds, all inputs, leaf 100). paper_leak_check.py shows that "
           "these two differences change the 2019-26 CAGR by less than 0.3 points; the retraining schedule is "
           "what matters (paper_schedule_check.py).\n",
           "- Forest settings were selected on the 2022-24 validation set; walk-forward years before 2022/23 use "
           "them too (a mild look-ahead in hyper-parameters only).\n"]
    (REV / "report.md").write_text("\n".join(rep), encoding="utf-8")


if __name__ == "__main__":
    main()

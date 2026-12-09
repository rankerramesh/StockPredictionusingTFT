"""
Statistics for a paper on the NEPSE breakout + random-forest model (rf_breakout.py).

Chronological train / validation / test split. A label looks up to 20 sessions ahead, so the last 20 sessions
before each boundary are dropped (purge): no label of one set overlaps the next set.

  TRAIN       FY2017/18 .. FY2021/22   fit the models
  VALIDATION  FY2022/23 .. FY2023/24   choose hyper-parameters, fit the expected-profit calibrator
  TEST        FY2024/25 .. latest      used once, for the final numbers

Also reported: benchmark models (no-skill prior, logistic regression, gradient boosting, the breakout rule without a
model), a neural network (MLP), the 17-fold walk-forward record saved by `rf_breakout.py train`, feature importance, and figures.
Data, labels, costs and trading rules are imported from rf_breakout.py, so they are identical to the live system.

Run:   py -3.12 paper_stats.py            (about 15-25 min on a CPU)
       py -3.12 paper_stats.py --quick    (no hyper-parameter search, no single-feature permutation importance)
Output: paper_stats/  report.md, paper_tables.xlsx, tables.tex, tables/*.csv, figures/*.png, summary.json
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,  # noqa: E402
                             cohen_kappa_score, confusion_matrix, f1_score, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

import rf_breakout as rb  # noqa: E402
from baseline_gbm import CAT_FEATURES, FEATURES  # noqa: E402
from pipeline_config import PipelineConfig  # noqa: E402
from short_term_data_prep import FEATURE_SPEC, RANK_INPUTS, SECTOR_INPUTS  # noqa: E402

warnings.filterwarnings("ignore")

CLASSES = ["DOWN", "NONE", "UP"]
SPLITS = ["Train", "Validation", "Test"]
VAL_FROM, TEST_FROM = "2022-07-16", "2024-07-16"
H = rb.HOLD
SEED = 42
B_MEAN, B_AUC = 2000, 200          # day-block bootstrap replications (means / AUC)
PERM_ROWS, PERM_REPEATS = 40_000, 5
OUT = Path(__file__).resolve().parent / "paper_stats"
MODELS = {"rf": "Random forest", "gbm": "Gradient boosting", "lr": "Logistic regression",
          "mlp": "Neural network (MLP)", "rfnc": "Random forest, no calendar inputs", "prior": "No-skill prior"}
BENCH = ("rf", "gbm", "lr", "mlp", "rfnc")    # models in the tables
FIGM = ("rf", "gbm", "lr", "mlp")             # models in the figures
# These two calendar inputs are built from the ACTUAL date of the next session, which includes closures that were
# not announced in advance (look-ahead). They are left out of every model in the paper.
LEAKY = ["Gap_Next_Days", "Is_Week_Last"]
FEATS = [f for f in FEATURES if f not in LEAKY]
NUM_F = [f for f in rb.NUM if f not in LEAKY]
CALENDAR = [c for c in FEATURE_SPEC["time_varying_known_reals"] + FEATURE_SPEC["time_varying_known_categoricals"]
            if c not in LEAKY]
# equal search budget for every model: 8 settings each, chosen by validation log-loss
GRIDS = {
    "rf": [dict(min_samples_leaf=l, max_features=f) for f in ("sqrt", 0.25) for l in (50, 100, 200, 400)],
    "gbm": [dict(learning_rate=r, max_leaf_nodes=n, min_samples_leaf=m)
            for r in (0.02, 0.05) for n in (15, 31) for m in (200, 1000)],
    "lr": [dict(C=c) for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)],
    "mlp": [dict(hidden_layer_sizes=h, alpha=al, learning_rate_init=r)
            for h in ((64,), (128, 64)) for al in (1e-4, 1e-2) for r in (1e-3, 3e-4)],
}
DEPLOYED_RF = dict(min_samples_leaf=100, max_features="sqrt")

# ---- chart style (reference palette, light mode) ----------------------------------------------------------------
C = dict(rf="#257de0", gbm="#f47230", lr="#00b894", mlp="#f2a600", base="#8c8c8c", text="#191919", text2="#666666",
         grid="#e6e6e6", up="#257de0", none="#c4c4c4", down="#ec4647", pos="#257de0", neg="#ec4647",
         Train="#257de0", Validation="#f47230", Test="#00b894")
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 8.5, "font.family": "DejaVu Sans",
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "axes.labelcolor": C["text"], "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlecolor": C["text"], "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": C["grid"], "grid.linewidth": 0.6, "xtick.color": C["text2"], "ytick.color": C["text2"],
    "xtick.labelcolor": C["text2"], "ytick.labelcolor": C["text2"], "legend.frameon": False,
    "lines.linewidth": 2, "text.color": C["text"]})

TABLES = {}


def log(*a):
    rb.log(*a)


# =================================================================================================================
# helpers
# =================================================================================================================
def table(name, df, caption):
    df = df.reset_index(drop=True)
    TABLES[name] = (df, caption)
    df.to_csv(OUT / "tables" / f"{name}.csv", index=False)
    return df


def save(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ycode(y):
    return np.asarray(pd.Categorical(y, categories=CLASSES).codes, dtype=int)


def proba(m, X):
    P = m.predict_proba(X)
    cls = list(m.classes_)
    return P[:, [cls.index(c) for c in CLASSES]]


def make_model(kind, num=None, cat=None, **kw):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
    num, cat = num or NUM_F, cat or CAT_FEATURES
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                                 ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)])
        return make_pipeline(pre, RandomForestClassifier(n_jobs=-1, **{**rb.RF_PARAMS, **kw}))
    if kind in ("lr", "mlp"):
        pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        if kind == "lr":
            from sklearn.linear_model import LogisticRegression
            return make_pipeline(pre, LogisticRegression(max_iter=2000, **{"C": 0.1, **kw}))
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(pre, MLPClassifier(batch_size=512, max_iter=30, early_stopping=False, random_state=SEED,
                                                **{"hidden_layer_sizes": (64,), **kw}))
    if kind == "gbm":                                   # defaults = baseline_gbm.py settings
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**{**dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                        min_samples_leaf=200, l2_regularization=1.0,
                                                        categorical_features="from_dtype", early_stopping=False,
                                                        random_state=SEED), **kw})
    raise ValueError(kind)


def fmt_params(g):
    return ", ".join(f"{k}={v}" for k, v in g.items())


def nw_t(x, lag=H):
    """t-statistic of the mean with Newey-West (Bartlett) standard error; outcomes overlap for up to 20 sessions."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


def day_blocks(days):
    codes, _ = pd.factorize(np.asarray(days))
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    return order, starts, counts


def boot_mean(values, days, rng, B=B_MEAN):
    """Mean with a 95% CI and two-sided p-value (H0: mean = 0) from a bootstrap that resamples whole sessions."""
    v = pd.Series(np.asarray(values, float)).groupby(np.asarray(days))
    S, N = v.sum().to_numpy(), v.count().to_numpy()
    k = len(S)
    if k < 2:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, k, (B, k))
    m = S[idx].sum(1) / N[idx].sum(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return lo, hi, min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))


def boot_auc(y, scores, days, rng, B=B_AUC):
    """95% CIs of AUC for several score vectors plus paired CIs of (first - other), resampling whole sessions."""
    order, starts, counts = day_blocks(days)
    names = list(scores)
    res = {n: [] for n in names}
    diff = {n: [] for n in names[1:]}
    for _ in range(B):
        pick = rng.integers(0, len(counts), len(counts))
        idx = np.concatenate([order[starts[j]:starts[j] + counts[j]] for j in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        a = {n: roc_auc_score(yy, scores[n][idx]) for n in names}
        for n in names:
            res[n].append(a[n])
        for n in names[1:]:
            diff[n].append(a[names[0]] - a[n])
    ci = {n: tuple(np.percentile(v, [2.5, 97.5])) for n, v in res.items()}
    dci = {n: (*np.percentile(v, [2.5, 97.5]), 2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0)))
           for n, v in diff.items()}
    return ci, dci


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / g["n"].sum())


def clf_metrics(y, P, prior):
    yi = ycode(y)
    pred = P.argmax(1)
    up = (yi == 2).astype(int)
    ll = log_loss(yi, P, labels=[0, 1, 2])
    ll0 = log_loss(yi, np.tile(prior, (len(yi), 1)), labels=[0, 1, 2])
    return {
        "N": len(yi), "UP base rate %": 100 * up.mean(),
        "Accuracy": accuracy_score(yi, pred), "Balanced accuracy": balanced_accuracy_score(yi, pred),
        "Macro F1": f1_score(yi, pred, average="macro", labels=[0, 1, 2]),
        "Cohen kappa": cohen_kappa_score(yi, pred), "MCC": matthews_corrcoef(yi, pred),
        "Log-loss": ll, "Log-loss skill %": 100 * (1 - ll / ll0),
        "Brier (3-class)": float(np.mean(((P - np.eye(3)[yi]) ** 2).sum(1))),
        "AUC macro OvR": roc_auc_score(yi, P, multi_class="ovr", average="macro", labels=[0, 1, 2]),
        "AUC UP": roc_auc_score(up, P[:, 2]), "PR-AUC UP": average_precision_score(up, P[:, 2]),
        "ECE UP": ece(up, P[:, 2]),
    }


def daily_ic(sess, score, ret, min_n=10):
    """Spearman correlation between score and realised net return, computed across stocks within each session."""
    df = pd.DataFrame({"s": np.asarray(sess), "a": np.asarray(score, float), "b": np.asarray(ret, float)}).dropna()
    g = df.groupby("s")
    df["a"], df["b"] = g["a"].rank(), g["b"].rank()
    g = df.groupby("s")
    da, db = df["a"] - g["a"].transform("mean"), df["b"] - g["b"].transform("mean")
    cov, va, vb = (da * db).groupby(df["s"]).sum(), (da ** 2).groupby(df["s"]).sum(), (db ** 2).groupby(df["s"]).sum()
    n = g.size()
    ok = (n >= min_n) & (va > 0) & (vb > 0)
    return (cov[ok] / np.sqrt(va[ok] * vb[ok])).sort_index()


def ic_stats(ic):
    return {"Sessions": len(ic), "Mean IC": ic.mean(), "SD IC": ic.std(), "IC IR": ic.mean() / ic.std(),
            "t (Newey-West)": nw_t(ic.to_numpy()), "Sessions IC>0 %": 100 * (ic > 0).mean()}


def ret_stats(d, name, rng):
    if len(d) == 0:
        return {"Group": name, "N": 0}
    net = 100 * d["net"].to_numpy(float)
    lo, hi, p = boot_mean(net, d["Session_Idx"], rng)
    lab = d["label"]
    return {"Group": name, "N": len(d), "Sessions": d["Session_Idx"].nunique(),
            "UP %": 100 * (lab == "UP").mean(), "NONE %": 100 * (lab == "NONE").mean(),
            "DOWN %": 100 * (lab == "DOWN").mean(), "Win %": 100 * (net > 0).mean(),
            "Mean net %": net.mean(), "Median net %": np.median(net), "SD net %": net.std(ddof=1) if len(net) > 1 else np.nan,
            "t (iid)": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 1 else np.nan,
            "95% CI low": lo, "95% CI high": hi, "p (session bootstrap)": p,
            "Avg sessions held": d["xoff"].mean()}


def port_stats(name, period, c, t=None, inv=None):
    c = c.dropna()
    yrs = max((c.index[-1] - c.index[0]).days / 365.25, 1e-9)
    m = c.resample("ME").last()
    mr = m.pct_change().fillna(m.iloc[0] - 1.0)
    sd = mr.std(ddof=1)
    sr = mr.mean() / sd if sd > 0 else np.nan
    sk, ku = stats.skew(mr), stats.kurtosis(mr, fisher=False)
    den = 1 - sk * sr + (ku - 1) / 4 * sr ** 2 if sd > 0 else np.nan
    psr = stats.norm.cdf(sr * np.sqrt(len(mr) - 1) / np.sqrt(den)) if sd > 0 and den > 0 else np.nan
    down = np.sqrt(np.mean(np.minimum(mr, 0) ** 2))
    peak = np.maximum.accumulate(np.r_[1.0, c.to_numpy()])
    dd = (np.r_[1.0, c.to_numpy()] / peak - 1).min()
    cagr = c.iloc[-1] ** (1 / yrs) - 1
    row = {"Strategy": name, "Period": period, "Total return %": 100 * (c.iloc[-1] - 1), "CAGR %": 100 * cagr,
           "Ann. volatility %": 100 * sd * np.sqrt(12), "Sharpe": sr * np.sqrt(12) if sd > 0 else np.nan,
           "Sortino": mr.mean() * 12 / (down * np.sqrt(12)) if down > 0 else np.nan, "Max drawdown %": 100 * dd,
           "Calmar": cagr / abs(dd) if dd < 0 else np.nan, "PSR (SR>0)": psr,
           "Positive months %": 100 * (mr > 0).mean()}
    if t is not None:
        n = len(t)
        net = 100 * t["net"].to_numpy(float) if n else np.array([])
        gains, losses = net[net > 0].sum(), -net[net < 0].sum()
        row.update({"Trades": n, "Win %": 100 * (net > 0).mean() if n else np.nan,
                    "Avg net/trade %": net.mean() if n else np.nan,
                    "Profit factor": gains / losses if losses > 0 else np.nan,
                    "Avg sessions held": t["Sessions_Held"].mean() if n else np.nan,
                    "Time invested %": 100 * inv if inv is not None else np.nan})
    return row


def day_deciles(d, col, q=10):
    r = d.groupby("Session_Idx")[col].rank(pct=True, method="first")
    return np.ceil(r * q).clip(1, q).astype(int)


def decile_table(d, col):
    d = d.assign(Decile=day_deciles(d, col).to_numpy())
    t = d.groupby("Decile").agg(N=("net", "size"), mean_score=(col, "mean"),
                                up=("label", lambda s: 100 * (s == "UP").mean()),
                                down=("label", lambda s: 100 * (s == "DOWN").mean()),
                                win=("net", lambda s: 100 * (s > 0).mean()),
                                mean=("net", lambda s: 100 * s.mean()), med=("net", lambda s: 100 * s.median()))
    t.columns = ["N", "Mean score", "UP %", "DOWN %", "Win %", "Mean net %", "Median net %"]
    daily = d.groupby(["Session_Idx", "Decile"])["net"].mean().unstack()
    spread = (daily[10] - daily[1]).dropna() * 100
    return t.reset_index(), {"Top-bottom spread % (mean of sessions)": spread.mean(),
                             "t (Newey-West)": nw_t(spread.to_numpy()), "Sessions": len(spread)}


def rnd(df, d=3):
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(d)
    return out


# =================================================================================================================
# main
# =================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--save-models", action="store_true", help="save fitted models to paper_stats/models.joblib")
    a = ap.parse_args()
    for sub in ("tables", "figures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = {"created": pd.Timestamp.now().isoformat(timespec="seconds"), "quick": a.quick}

    # ---------------------------------------------------------------- data + split
    cfg = PipelineConfig()
    log("Loading features and computing trade outcomes (same code as rf_breakout.py)...")
    tab, Cf, sessions, _ = rb.build_frame(cfg)
    unlabelled = tab[tab["label"].isna()]
    lab = tab[tab["label"].notna()].copy()
    lab["label"] = lab["label"].astype(str)
    lab["net"] = rb.netf(lab["ret"].to_numpy(float))

    def first(d):
        return int(lab.loc[lab["Date"] >= d, "Session_Idx"].min())
    v0, t0, s_last = first(VAL_FROM), first(TEST_FROM), int(lab["Session_Idx"].max())
    sid = lab["Session_Idx"]
    lab["Split"] = np.select([sid < v0 - H, (sid >= v0) & (sid < t0 - H), sid >= t0], SPLITS, default="Purged")
    D = {}
    for s in SPLITS:
        d = lab[lab["Split"] == s].reset_index(drop=True)
        d["trad"] = (d["liq"] & d["can_buy"]).to_numpy(bool)
        d["brk"] = d["trad"].to_numpy() & d["breakout"].to_numpy(bool)
        D[s] = d

    def dt(i):
        return sessions.loc[i].date()
    spans = [("Train", dt(int(lab["Session_Idx"].min())), dt(v0 - H - 1)), ("Purge", dt(v0 - H), dt(v0 - 1)),
             ("Validation", dt(v0), dt(t0 - H - 1)), ("Purge", dt(t0 - H), dt(t0 - 1)), ("Test", dt(t0), dt(s_last))]
    log("Split: " + " | ".join(f"{n} {x}..{y}" for n, x, y in spans))

    # ---------------------------------------------------------------- Table 1-2: design + data
    settings = [
        ("Data", "NEPSE official daily prices (raw export only after the official file ends), back-adjusted for "
                 "bonus/right/merger resets with NEPSE's official previous close"),
        ("Data end", str(sessions.iloc[-1].date())),
        ("Unit of observation", "one stock on one buy session (signal after the previous close, buy at the open)"),
        ("Label UP", f"+{rb.TARGET:.0%} reached before -{rb.STOP:.0%}, from T+{rb.SETTLE} to {H} sessions after buying"),
        ("Label DOWN", f"-{rb.STOP:.0%} reached first (lower-circuit days fill at that close)"),
        ("Label NONE", f"neither within {H} sessions; trade closed at the close of session {H}"),
        ("Net return", f"gross - {rb.COST:.1%} round-trip cost - {rb.CGT:.1%} tax on profit"),
        ("Inputs", f"{len(FEATS)} ({len(NUM_F)} numeric, {len(CAT_FEATURES)} categorical); market-level inputs off; "
                   f"{', '.join(LEAKY)} removed (built from realised next-session dates)"),
        ("Tradable universe", "top half of stocks by signal-day turnover; buy-day open gap < +9%"),
        ("Breakout", f"close at a 20-session high on >= {rb.BREAKOUT_VOL}x the 20-session average volume"),
        ("Signal", f"breakout AND calibrated expected net return > {rb.EV_MIN:.0%}"),
        ("Portfolio", f"max {rb.POSITIONS} equal positions; highest expected return first"),
        ("Train", f"{spans[0][1]} .. {spans[0][2]}"),
        ("Purge 1", f"{spans[1][1]} .. {spans[1][2]} ({H} sessions dropped)"),
        ("Validation", f"{spans[2][1]} .. {spans[2][2]}"),
        ("Purge 2", f"{spans[3][1]} .. {spans[3][2]} ({H} sessions dropped)"),
        ("Test", f"{spans[4][1]} .. {spans[4][2]}"),
        ("Random forest (deployed)", ", ".join(f"{k}={v}" for k, v in rb.RF_PARAMS.items())),
        ("Model tuning", "8 settings per model (random forest, gradient boosting, logistic regression, MLP); "
                         "lowest validation log-loss wins; see Table 3"),
        ("Gradient boosting", "HistGradientBoosting: 300 iterations, L2 1.0; grid over learning rate, leaves, min leaf"),
        ("Logistic regression", "multinomial, standardised numeric inputs, one-hot categories; grid over C"),
        ("Neural network", "MLP, ReLU, Adam, batch 512, 30 epochs; grid over layers, L2 alpha, learning rate"),
        ("Ablation", f"random forest refitted without the {len(CALENDAR)} calendar inputs (same settings)"),
        ("Calibrator", "isotonic regression of net return on score = P(UP) - P(DOWN), fitted on validation"),
    ]
    table("t01_settings", pd.DataFrame(settings, columns=["Item", "Setting"]), "Study design and settings")

    rows = []
    for s in SPLITS:
        d = D[s]
        vc = d["label"].value_counts(normalize=True) * 100
        rows.append({"Set": s, "First buy day": d["Date"].min().date(), "Last buy day": d["Date"].max().date(),
                     "Sessions": d["Session_Idx"].nunique(), "Stocks": d["Stock"].nunique(),
                     "Sectors": d["Sector"].nunique(), "Rows": len(d),
                     "Rows per session": len(d) / d["Session_Idx"].nunique(),
                     "UP %": vc.get("UP", 0), "NONE %": vc.get("NONE", 0), "DOWN %": vc.get("DOWN", 0),
                     "Tradable rows": int(d["trad"].sum()), "Breakout rows": int(d["brk"].sum()),
                     "Breakouts % of tradable": 100 * d["brk"].sum() / d["trad"].sum(),
                     "Mean net % (all rows)": 100 * d["net"].mean(),
                     "Mean net % (breakouts)": 100 * d.loc[d["brk"], "net"].mean()})
    pur = lab[lab["Split"] == "Purged"]
    rows.append({"Set": "Purged (not used)", "Sessions": pur["Session_Idx"].nunique(), "Rows": len(pur)})
    rows.append({"Set": "Unlabelled (last sessions)", "First buy day": unlabelled["Date"].min().date(),
                 "Last buy day": unlabelled["Date"].max().date(), "Sessions": unlabelled["Session_Idx"].nunique(),
                 "Rows": len(unlabelled)})
    t02 = table("t02_data", rnd(pd.DataFrame(rows), 2), "Data set sizes and class balance by split")
    summary["data"] = t02.astype(str).to_dict("records")

    # ---------------------------------------------------------------- feature summary (appendix)
    tr = D["Train"]
    num = tr[NUM_F].astype(float)
    fs = pd.DataFrame({"Feature": NUM_F, "Mean": num.mean().to_numpy(), "SD": num.std().to_numpy(),
                       "Min": num.min().to_numpy(), "Median": num.median().to_numpy(), "Max": num.max().to_numpy(),
                       "Missing %": 100 * num.isna().mean().to_numpy()})
    group_of = feature_groups()
    fs.insert(1, "Group", fs["Feature"].map(group_of))
    cats = pd.DataFrame({"Feature": CAT_FEATURES, "Group": [group_of[c] for c in CAT_FEATURES],
                         "Levels": [tr[c].nunique() for c in CAT_FEATURES]})
    table("tA1_features_numeric", rnd(fs, 4), "Appendix: numeric inputs, training-set summary statistics")
    table("tA2_features_categorical", cats, "Appendix: categorical inputs")

    # ---------------------------------------------------------------- Table 3: hyper-parameters (validation)
    Xtr, ytr = tr[FEATS], tr["label"]
    va, te = D["Validation"], D["Test"]
    yv, bv, tv = ycode(va["label"]), va["brk"].to_numpy(), va["trad"].to_numpy()
    hp, models, chosen = [], {}, {}
    for kind in ("rf", "gbm", "lr", "mlp"):
        grid = GRIDS[kind][:1] if a.quick else GRIDS[kind]
        if a.quick and kind == "rf":
            grid = [DEPLOYED_RF]
        best, best_ll = None, np.inf
        for g in grid:
            t_ = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")            # MLP stops at 30 epochs by design (ConvergenceWarning)
                m = make_model(kind, **g).fit(Xtr, ytr)
            sec = time.time() - t_
            P = proba(m, va[FEATS])
            ll = log_loss(yv, P, labels=[0, 1, 2])
            ic = daily_ic(va.loc[tv, "Session_Idx"], (P[:, 2] - P[:, 0])[tv], va.loc[tv, "net"])
            hp.append({"Model": MODELS[kind], "Setting": fmt_params(g), "Val log-loss": ll,
                       "Val AUC UP": roc_auc_score(yv == 2, P[:, 2]),
                       "Val AUC UP (breakouts)": roc_auc_score(yv[bv] == 2, P[bv, 2]), "Val mean IC": ic.mean(),
                       "Fit seconds": sec, "Selected": False,
                       "Deployed": kind == "rf" and g == DEPLOYED_RF})
            log(f"  {kind} {g}: val log-loss {ll:.4f}, AUC UP {hp[-1]['Val AUC UP']:.4f} ({sec:.0f}s)")
            if ll < best_ll:
                best, best_ll, chosen[kind] = m, ll, g
            del m
        models[kind] = best
        hp[[i for i, r in enumerate(hp) if r["Model"] == MODELS[kind] and r["Setting"] == fmt_params(chosen[kind])][0]][
            "Selected"] = True
    hp = pd.DataFrame(hp)
    table("t03_hyperparameters", rnd(hp, 4),
          "Hyper-parameter search, equal budget of 8 settings per model, each selected by lowest validation "
          "log-loss; the test set is not used. Random forest: 150 trees, max_samples=0.3. Gradient boosting: 300 "
          "iterations, L2 1.0. Neural network: ReLU MLP, Adam, batch 512, 30 epochs")
    summary["selected_settings"] = chosen
    best_g = chosen["rf"]
    best = models["rf"]

    # ---------------------------------------------------------------- ablation
    # same forest without the calendar inputs (identical for all stocks in a session = timing only)
    models["rfnc"] = make_model("rf", num=[f for f in NUM_F if f not in CALENDAR],
                                cat=[f for f in CAT_FEATURES if f not in CALENDAR], **best_g).fit(Xtr, ytr)
    log(f"  {MODELS['rfnc']} fitted")
    prior = ytr.value_counts(normalize=True).reindex(CLASSES).to_numpy()
    pred = {}
    for s in SPLITS:
        for k, m in models.items():
            pred[(k, s)] = proba(m, D[s][FEATS])
        pred[("prior", s)] = np.tile(prior, (len(D[s]), 1))
    log("Predictions done")
    if a.save_models:
        import joblib
        joblib.dump({"models": models, "chosen": chosen}, OUT / "models.joblib", compress=3)

    # calibrate expected net return on VALIDATION (tradable rows), apply to all sets
    from sklearn.isotonic import IsotonicRegression
    for k in BENCH:
        sv = pred[(k, "Validation")][:, 2] - pred[(k, "Validation")][:, 0]
        trd = va["trad"].to_numpy()
        iso = IsotonicRegression(out_of_bounds="clip").fit(sv[trd], va.loc[trd, "net"])
        for s in SPLITS:
            P = pred[(k, s)]
            D[s][f"score_{k}"] = P[:, 2] - P[:, 0]
            D[s][f"pup_{k}"] = P[:, 2]
            D[s][f"EV_{k}"] = iso.predict(D[s][f"score_{k}"])
    # equal coverage: each model takes the same share of breakouts as the random-forest signals did on validation;
    # thresholds are validation quantiles, so the test set is not used to set them
    vb = va[va["brk"]]
    cover = float((vb["EV_rf"] > rb.EV_MIN).mean())
    thr = {k: float(np.quantile(vb[f"score_{k}"], 1 - cover)) for k in BENCH}
    summary["equal_coverage"] = {"share_of_breakouts": cover, "score_thresholds": thr}
    log(f"Equal-coverage share of breakouts {cover:.2%}; thresholds {thr}")

    # ---------------------------------------------------------------- Table 4: classification metrics
    rows = []
    for s in SPLITS:
        for k in BENCH + ("prior",):
            for uni, mask in (("All rows", np.ones(len(D[s]), bool)), ("Breakouts", D[s]["brk"].to_numpy())):
                r = clf_metrics(D[s].loc[mask, "label"], pred[(k, s)][mask], prior)
                rows.append({"Model": MODELS[k], "Set": s, "Universe": uni, **r})
    cm = pd.DataFrame(rows)
    # session-block bootstrap CIs of AUC(UP) and paired differences vs the random forest
    cm["AUC UP 95% CI"] = ""
    diffs = []
    for s in ("Validation", "Test"):
        for uni, mask in (("All rows", np.ones(len(D[s]), bool)), ("Breakouts", D[s]["brk"].to_numpy())):
            y = (D[s].loc[mask, "label"] == "UP").to_numpy()
            sc = {k: pred[(k, s)][mask, 2] for k in BENCH}
            ci, dci = boot_auc(y, sc, D[s].loc[mask, "Session_Idx"].to_numpy(), rng)
            for k, (lo, hi) in ci.items():
                sel = (cm["Model"] == MODELS[k]) & (cm["Set"] == s) & (cm["Universe"] == uni)
                cm.loc[sel, "AUC UP 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
            for k, (lo, hi, p) in dci.items():
                diffs.append({"Set": s, "Universe": uni, "Comparison": f"Random forest - {MODELS[k]}",
                              "AUC difference": roc_auc_score(y, sc["rf"]) - roc_auc_score(y, sc[k]),
                              "95% CI low": lo, "95% CI high": hi, "p (session bootstrap)": p})
        log(f"  AUC bootstrap done for {s}")
    cm = cm[["Model", "Set", "Universe", "N", "UP base rate %", "Accuracy", "Balanced accuracy", "Macro F1",
             "Cohen kappa", "MCC", "Log-loss", "Log-loss skill %", "Brier (3-class)", "AUC macro OvR", "AUC UP",
             "AUC UP 95% CI", "PR-AUC UP", "ECE UP"]]
    table("t04_classification", rnd(cm, 4),
          "Classification metrics by model, set and universe. Train figures are in-sample. Log-loss skill is the "
          "improvement over predicting the training class frequencies. CIs resample whole sessions (200 replications)")
    table("t05_auc_differences", rnd(pd.DataFrame(diffs), 4),
          "Paired session-block bootstrap of the AUC(UP) difference between the random forest and each benchmark")

    # per-class report + confusion matrix (RF, test)
    yi, pr = ycode(te["label"]), pred[("rf", "Test")].argmax(1)
    p_, r_, f_, s_ = precision_recall_fscore_support(yi, pr, labels=[0, 1, 2], zero_division=0)
    table("t06_per_class_test", rnd(pd.DataFrame({"Class": CLASSES, "Precision": p_, "Recall": r_, "F1": f_,
                                                  "Support": s_, "Predicted": np.bincount(pr, minlength=3)}), 4),
          "Random forest, test set, per-class precision / recall / F1 (predicted class = highest probability)")
    conf = confusion_matrix(yi, pr, labels=[0, 1, 2])
    cdf = pd.DataFrame(conf, columns=[f"Pred {c}" for c in CLASSES])
    cdf.insert(0, "Actual", CLASSES)
    table("t07_confusion_test", cdf, "Random forest, test set, confusion matrix (counts)")

    # ---------------------------------------------------------------- Table 8-9: ranking skill
    rows, ics = [], {}
    for s in ("Validation", "Test"):
        d = D[s]
        for k in BENCH:
            for uni, mask, mn in (("Tradable", d["trad"], 10), ("Breakouts", d["brk"], 5)):
                ic = daily_ic(d.loc[mask, "Session_Idx"], d.loc[mask, f"score_{k}"], d.loc[mask, "net"], mn)
                ics[(k, s, uni)] = ic
                rows.append({"Model": MODELS[k], "Set": s, "Universe": uni, **ic_stats(ic)})
    table("t08_information_coefficient", rnd(pd.DataFrame(rows), 4),
          "Daily information coefficient (Spearman correlation of score with realised net return across stocks). "
          "Breakout universe uses sessions with >= 5 breakouts. Newey-West lag 20")
    dec_rows = {}
    for s in ("Validation", "Test"):
        dtab, spread = decile_table(D[s][D[s]["trad"]], "score_rf")
        dtab.insert(0, "Set", s)
        dec_rows[s] = (dtab, spread)
    dec = pd.concat([dec_rows[s][0] for s in dec_rows])
    table("t09_deciles", rnd(dec, 3),
          "Random forest: outcomes by daily score decile (tradable universe; decile 10 = highest score)")
    table("t10_decile_spread", rnd(pd.DataFrame([{"Set": s, **dec_rows[s][1]} for s in dec_rows]), 4),
          "Top-minus-bottom decile spread of mean net return per session (Newey-West lag 20)")

    # ---------------------------------------------------------------- Table 11-12: signal-level statistics
    sig_rows, tests = [], []
    for s in ("Validation", "Test"):
        d = D[s]
        groups = [("All tradable stocks", d[d["trad"]]), ("Breakouts (rule only)", d[d["brk"]])]
        for k in BENCH:
            groups.append((f"Signals: {MODELS[k]}", d[d["brk"] & (d[f"EV_{k}"] > rb.EV_MIN)]))
        for n, g in groups:
            sig_rows.append({"Set": s, **ret_stats(g, n, rng)})
        sg, other = d[d["brk"] & (d["EV_rf"] > rb.EV_MIN)], d[d["brk"] & ~(d["EV_rf"] > rb.EV_MIN)]
        if len(sg) > 1 and len(other) > 1:
            w = stats.ttest_ind(sg["net"], other["net"], equal_var=False)
            mw = stats.mannwhitneyu(sg["net"], other["net"], alternative="two-sided")
            ct = [[(sg["label"] == "UP").sum(), (sg["label"] != "UP").sum()],
                  [(other["label"] == "UP").sum(), (other["label"] != "UP").sum()]]
            chi = stats.chi2_contingency(ct)
            tests.append({"Set": s, "Comparison": "RF signals vs other breakouts", "N signals": len(sg),
                          "N others": len(other), "Mean diff (pp)": 100 * (sg["net"].mean() - other["net"].mean()),
                          "Welch t": w.statistic, "Welch p": w.pvalue, "Mann-Whitney p": mw.pvalue,
                          "UP rate diff (pp)": 100 * ((sg["label"] == "UP").mean() - (other["label"] == "UP").mean()),
                          "Chi-square p": chi.pvalue})
    eq_rows = []
    for s in ("Validation", "Test"):
        d = D[s]
        for k in BENCH:
            eq_rows.append({"Set": s, **ret_stats(d[d["brk"] & (d[f"score_{k}"] > thr[k])],
                                                  f"Top {cover:.1%} of breakouts: {MODELS[k]}", rng)})
    table("t11b_signals_equal_coverage", rnd(pd.DataFrame(eq_rows), 3),
          f"Model comparison at equal coverage: each model selects the top {cover:.1%} of breakouts by its own score "
          "(thresholds = validation quantiles). Removes the effect of each model's calibration on the signal count")
    table("t11_signals", rnd(pd.DataFrame(sig_rows), 3),
          "Trade outcomes per group (every qualifying stock-day, equal weight, before portfolio limits). "
          "Validation signals use a calibrator fitted on the validation set itself (in-sample); test signals are "
          "fully out-of-sample")
    table("t12_signal_tests", rnd(pd.DataFrame(tests), 4),
          "Do random-forest signals beat the other breakouts? (iid tests; treat p-values as optimistic because "
          "trades on the same day are correlated)")

    # ---------------------------------------------------------------- Table 13-14: portfolio backtests
    port, curves = [], {}
    periods = {"Validation": (v0, t0 - 1), "Test": (t0, s_last)}
    for s, (p0, p1) in periods.items():
        d = D[s]
        per = f"{dt(p0)} .. {dt(p1)}"
        for k in BENCH:
            cand = d[d["brk"] & (d[f"EV_{k}"] > rb.EV_MIN)].assign(EV=lambda x, k=k: x[f"EV_{k}"],
                                                                     score=lambda x, k=k: x[f"score_{k}"])
            c, t, inv = rb.simulate(cand, p0, p1, Cf, sessions)
            curves[(k, s)] = (c, t)
            port.append({"Set": s, **port_stats(f"{MODELS[k]} signals", per, c, t, inv)})
        for k in BENCH[1:]:
            cand = d[d["brk"] & (d[f"score_{k}"] > thr[k])].assign(EV=lambda x, k=k: x[f"score_{k}"],
                                                                   score=lambda x, k=k: x[f"score_{k}"])
            c, t, inv = rb.simulate(cand, p0, p1, Cf, sessions)
            port.append({"Set": s, **port_stats(f"{MODELS[k]}, equal coverage", per, c, t, inv)})
        cand = d[d["brk"]].assign(EV=1.0, score=lambda x: x["Volume_Spike"])
        c, t, inv = rb.simulate(cand, p0, p1, Cf, sessions)
        curves[("rule", s)] = (c, t)
        port.append({"Set": s, **port_stats("Breakout rule, no model", per, c, t, inv)})
        bh = rb.buy_hold(d, Cf, sessions, p0, p1)
        curves[("bh", s)] = (bh, None)
        port.append({"Set": s, **port_stats("Buy & hold (liquid stocks, no costs)", per, bh)})
    # walk-forward record from rf_breakout.py train (17 half-year folds, retrained each fold)
    wf_rows, rec = [], None
    rec_path = Path(cfg.data_dir) / "rf_breakout" / "oos_record.pkl"
    if rec_path.exists():
        rec = pd.read_pickle(rec_path)
        chk = rec.sample(min(2000, len(rec)), random_state=0)
        if (pd.to_datetime(sessions.loc[chk["Session_Idx"]].to_numpy()) == pd.to_datetime(chk["Date"].to_numpy())).all():
            r_last = int(rec["Session_Idx"].max())
            for nm, p0 in (("2019-07 .. end", int(rec.loc[rec["Date"] >= rb.VALID_FROM, "Session_Idx"].min())),
                           ("test window", t0)):
                c, t, inv = rb.simulate(rb.candidates(rec), p0, r_last, Cf, sessions)
                curves[("wf", nm)] = (c, t)
                port.append({"Set": f"Walk-forward ({nm})",
                             **port_stats("Random forest signals, retrained every half year (production model)",
                                          f"{dt(p0)} .. {dt(r_last)}", c, t, inv)})
                bh = rb.buy_hold(rec, Cf, sessions, p0, r_last)
                port.append({"Set": f"Walk-forward ({nm})",
                             **port_stats("Buy & hold (liquid stocks, no costs)", f"{dt(p0)} .. {dt(r_last)}", bh)})
        else:
            log("WARNING: oos_record.pkl does not match the current feature file - walk-forward part skipped. "
                "Re-run  py -3.12 rf_breakout.py train  first.")
            rec = None
    pcols = ["Set", "Strategy", "Period", "Trades", "Win %", "Avg net/trade %", "Profit factor", "Avg sessions held",
             "Time invested %", "Total return %", "CAGR %", "Ann. volatility %", "Sharpe", "Sortino",
             "Max drawdown %", "Calmar", "PSR (SR>0)", "Positive months %"]
    table("t13_portfolio", rnd(pd.DataFrame(port).reindex(columns=pcols), 3),
          f"Portfolio backtests: Rs 10 lakh, at most {rb.POSITIONS} equal positions, costs and tax included, buy at "
          "the open, exits at the exact +8% / -5% levels. Sharpe/Sortino from monthly returns, risk-free rate 0. "
          "PSR = probabilistic Sharpe ratio (probability that the true Sharpe > 0). Validation rows use an in-sample "
          "calibrator")
    log("Portfolio backtests done")

    # fiscal-year breakdown, test
    c_rf, t_rf = curves[("rf", "Test")]
    bh_t = curves[("bh", "Test")][0]
    fy = pd.DataFrame({"Random forest strategy %": 100 * rb.fy_returns(c_rf),
                       "Buy & hold %": 100 * rb.fy_returns(bh_t)})
    sg = te[te["brk"] & (te["EV_rf"] > rb.EV_MIN)]
    sg_fy = sg.groupby(rb.fy_label(pd.DatetimeIndex(sg["Date"]))).agg(
        Signals=("net", "size"), up=("label", lambda x: 100 * (x == "UP").mean()), mean=("net", lambda x: 100 * x.mean()))
    sg_fy.columns = ["Signals", "Signal UP %", "Signal mean net %"]
    br = te[te["brk"]]
    br_fy = br.groupby(rb.fy_label(pd.DatetimeIndex(br["Date"]))).agg(Breakouts=("net", "size"),
                                                                     brk_mean=("net", lambda x: 100 * x.mean()))
    br_fy.columns = ["Breakouts", "Breakout mean net %"]
    fy = fy.join(sg_fy, how="outer").join(br_fy, how="outer")
    fy.index.name = "Fiscal year"
    table("t14_test_by_fiscal_year", rnd(fy.reset_index(), 2),
          "Test set by Nepali fiscal year (first and last years partial)")

    # ---------------------------------------------------------------- Table 15: walk-forward folds
    if rec is not None:
        rl = rec[rec["label"].notna()].copy()
        rl["label"] = rl["label"].astype(str)
        pu, pdn = rl["P_UP"].to_numpy(float), (rl["P_UP"] - rl["score"]).to_numpy(float)
        P = np.clip(np.c_[pdn, 1 - pu - pdn, pu], 1e-6, 1)
        P = P / P.sum(1, keepdims=True)
        rl["trad"] = rl["liq"] & rl["can_buy"]
        rows = []
        for f, g in rl.groupby("Fold"):
            ix = rl.index.get_indexer(g.index)
            lo = int(g["Session_Idx"].min())
            trn = lab[lab["Session_Idx"] < lo - H]
            yi = ycode(g["label"])
            ic = daily_ic(g.loc[g["trad"], "Session_Idx"], g.loc[g["trad"], "score"], g.loc[g["trad"], "net"])
            sgl = g[g["trad"] & g["breakout"] & (g["EV"] > rb.EV_MIN)]
            fprior = trn["label"].value_counts(normalize=True).reindex(CLASSES).to_numpy()
            ll = log_loss(yi, P[ix], labels=[0, 1, 2])
            rows.append({"Fold start": str(f), "Test from": g["Date"].min().date(), "Test to": g["Date"].max().date(),
                         "Train rows": len(trn), "Test rows": len(g), "UP %": 100 * (yi == 2).mean(),
                         "AUC UP": roc_auc_score(yi == 2, P[ix, 2]), "Log-loss": ll,
                         "Log-loss skill %": 100 * (1 - ll / log_loss(yi, np.tile(fprior, (len(yi), 1)), labels=[0, 1, 2])),
                         "Mean IC": ic.mean(), "Signals": len(sgl),
                         "Signal UP %": 100 * (sgl["label"] == "UP").mean() if len(sgl) else np.nan,
                         "Signal mean net %": 100 * sgl["net"].mean() if len(sgl) else np.nan})
        wf = pd.DataFrame(rows)
        table("t15_walkforward_folds", rnd(wf, 4),
              "Walk-forward record (rf_breakout.py train): each half-year fold is predicted by a model trained only on "
              f"earlier data with a {H}-session purge; deployed hyper-parameters; calibrator fitted on earlier folds. "
              "Since 2026-12-07 the production model leaves out Gap_Next_Days and Is_Week_Last (look-ahead); "
              "the nested walk-forward is in revision/")
        summary["walkforward_auc_mean"] = float(wf["AUC UP"].mean())

    # ---------------------------------------------------------------- feature importance
    rf = best[-1]
    names = NUM_F + CAT_FEATURES
    imp = pd.DataFrame({"Feature": names, "Group": [group_of[n] for n in names],
                        "MDI importance": rf.feature_importances_,
                        "MDI SD (trees)": np.std([e.feature_importances_ for e in rf.estimators_], axis=0)})
    imp = imp.sort_values("MDI importance", ascending=False)
    samp = te[te["trad"]].sample(min(PERM_ROWS, int(te["trad"].sum())), random_state=SEED).reset_index(drop=True)
    Xs, ys = samp[FEATS].reset_index(drop=True), (samp["label"] == "UP").to_numpy()
    yis = ycode(samp["label"])
    base_P = proba(best, Xs)
    base_auc, base_ll = roc_auc_score(ys, base_P[:, 2]), log_loss(yis, base_P, labels=[0, 1, 2])

    def perm_drop(cols, reps):
        out = []
        for _ in range(reps):
            X2 = Xs.copy()
            perm = rng.permutation(len(X2))
            for c in cols:
                X2[c] = Xs[c].iloc[perm].to_numpy() if c not in CAT_FEATURES else Xs[c].iloc[perm].values
            P2 = proba(best, X2)
            out.append((base_auc - roc_auc_score(ys, P2[:, 2]), log_loss(yis, P2, labels=[0, 1, 2]) - base_ll))
        out = np.array(out)
        return out[:, 0].mean(), out[:, 0].std(ddof=1), out[:, 1].mean()

    rows = []
    for gname in dict.fromkeys(group_of[n] for n in names):
        cols = [n for n in names if group_of[n] == gname]
        m_, s_, l_ = perm_drop(cols, PERM_REPEATS)
        rows.append({"Group": gname, "Inputs": len(cols), "AUC drop": m_, "AUC drop SD": s_, "Log-loss increase": l_,
                     "Sum of MDI": imp.loc[imp["Group"] == gname, "MDI importance"].sum()})
    gp = pd.DataFrame(rows).sort_values("AUC drop", ascending=False)
    table("t16_importance_groups", rnd(gp, 5),
          f"Grouped permutation importance on the test set (random forest; {len(Xs):,} tradable rows; "
          f"{PERM_REPEATS} repeats; inputs in a group are shuffled together). Baseline AUC(UP) {base_auc:.4f}")
    log("Grouped permutation importance done")
    if not a.quick:
        top = imp["Feature"].head(15).tolist()
        pi = {f: perm_drop([f], 3) for f in top}
        imp["Perm AUC drop (test)"] = imp["Feature"].map(lambda f: pi[f][0] if f in pi else np.nan)
        imp["Perm AUC drop SD"] = imp["Feature"].map(lambda f: pi[f][1] if f in pi else np.nan)
    table("t17_importance_features", rnd(imp, 5),
          "Random-forest input importance: mean decrease in impurity (training) and, for the top 15, permutation "
          "AUC drop on the test set")

    # ---------------------------------------------------------------- figures
    log("Drawing figures...")
    fig_timeline(Cf, sessions, spans)
    fig_class_balance(D)
    fig_roc(D, pred)
    fig_calibration(D)
    fig_deciles(dec_rows)
    fig_equity(curves)
    fig_importance(imp, gp)
    fig_confusion(conf)
    if rec is not None:
        fig_walkforward(wf)

    # ---------------------------------------------------------------- outputs
    key = cm[(cm["Model"] == MODELS["rf"]) & (cm["Universe"] == "All rows")].set_index("Set")
    summary["rf_auc_up"] = key["AUC UP"].round(4).to_dict()
    summary["rf_logloss_skill_pct"] = key["Log-loss skill %"].round(3).to_dict()
    pt = pd.DataFrame(port)
    summary["portfolio"] = rnd(pt.reindex(columns=["Set", "Strategy", "CAGR %", "Max drawdown %", "Sharpe",
                                                   "Trades"]), 3).astype(object).replace({np.nan: None}).to_dict("records")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_excel()
    write_latex()
    write_report(spans, summary, a.quick)
    log(f"Done. Output in {OUT}")


# =================================================================================================================
# feature groups
# =================================================================================================================
def feature_groups():
    groups = {
        "Price momentum & trend": ["Log_Return", "Gap_Return", "Intraday_Return", "Norm_Dist_MA10", "Norm_Dist_MA20",
                                   "Norm_Dist_MA50", "Dist_MA50", "MA20_Slope_5", "ROC_3", "ROC_5", "ROC_10",
                                   "ROC_20", "ROC_60", "Norm_Momentum_5", "RSI_3", "RSI_5", "RSI_14"],
        "Volatility": ["NATR", "RVol_10", "RVol_Ratio_10_60", "BB_Width_Rank_120"],
        "Candle shape": ["Body_Ratio", "Upper_Shadow_Ratio", "Lower_Shadow_Ratio", "Close_Location", "NR7"],
        "Breakout & range position": ["Breakout_Strength", "Range_Compression", "Dist_High_20", "Dist_High_60",
                                      "Dist_High_250", "Dist_Low_60", "DD_Close_20", "Up_From_Low_10", "At_Low_20",
                                      "New_High_20", "New_Highs_5", "Down_Streak", "Up_Streak", "Upper_Circuit",
                                      "Lower_Circuit", "Upper_Circuits_10", "Max_Ret_10",
                                      "Sessions_Since_Prev_Trade"],
        "Volume & liquidity": ["Volume_Spike", "Volume_DryUp", "Volume_ZScore", "Volume_Ratio_5_60", "CMF",
                               "Up_Vol_Share_10", "Down_Vol_Share_5", "Log_Turnover", "Turnover_Ratio_5_20",
                               "Liquidity_Adjusted_Return", "Amihud_20"],
        "Stock's past hit rate": ["Past_UP_Rate_60"],
        "Cross-sectional ranks": RANK_INPUTS,
        "Sector": SECTOR_INPUTS + ["Sector"],
        "Regime categories": FEATURE_SPEC["time_varying_unknown_categoricals"],
        "Calendar (known ahead)": FEATURE_SPEC["time_varying_known_reals"]
                                  + FEATURE_SPEC["time_varying_known_categoricals"],
    }
    out = {f: g for g, fs in groups.items() for f in fs}
    return {f: out.get(f, "Other") for f in FEATS}


# =================================================================================================================
# figures
# =================================================================================================================
def direct_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5, color=C["text"])
    ax.plot([x], [y], "o", ms=4, color=color, mec="white", mew=1)


def fig_timeline(Cf, sessions, spans):
    with np.errstate(all="ignore"):
        R = Cf[:, 1:] / Cf[:, :-1] - 1
        m = np.nanmean(R, axis=0)
    # Cf column j = Session_Idx j; the session list starts after the feature warm-up, so map by index
    dates = pd.DatetimeIndex(pd.to_datetime(sessions.reindex(range(Cf.shape[1])).to_numpy()))[1:]
    keep = (dates >= pd.Timestamp(spans[0][1])) & (dates <= pd.Timestamp(spans[-1][2]))
    idx = pd.Series(np.cumprod(1 + np.nan_to_num(m[keep])), index=dates[keep])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    top = idx.max() * 1.25
    for name, a, b in spans:
        if name == "Purge":
            continue
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax.axvspan(a, b, color=C[name], alpha=0.12, lw=0)
        ax.text(a + (b - a) / 2, top, name, ha="center", va="top", fontsize=8, color=C["text"], fontweight="bold")
    ax.plot(idx.index, idx.to_numpy(), color=C["text"], lw=1.2)
    ax.set_yscale("log")
    ax.set_ylim(idx.min() * 0.85, top * 1.05)
    ticks = [t for t in (0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8) if idx.min() * 0.85 <= t <= top]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Equal-weighted index (start = 1)")
    ax.set_title("Chronological split of the NEPSE sample (white gaps = 20-session purges)")
    save(fig, "fig01_split_timeline")


def fig_class_balance(D):
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    names = SPLITS[::-1]
    for i, s in enumerate(names):
        vc = D[s]["label"].value_counts(normalize=True) * 100
        left = 0
        for cl, col in (("UP", C["up"]), ("NONE", C["none"]), ("DOWN", C["down"])):
            w = vc.get(cl, 0)
            ax.barh(i, w, left=left, color=col, height=0.62, edgecolor="white", linewidth=2,
                    label={"UP": "UP (+8% first)", "NONE": "NONE (neither)", "DOWN": "DOWN (-5% first)"}[cl]
                    if i == 0 else None)
            ax.text(left + w / 2, i, f"{w:.1f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if cl != "NONE" else C["text"])
            left += w
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.5, handlelength=1.2)
    ax.set_yticks(range(len(names)), [f"{s}\n(n={len(D[s]):,})" for s in names])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of labelled stock-days (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Class balance by split", pad=22)
    save(fig, "fig02_class_balance")


def fig_roc(D, pred):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, s in zip(axes, ("Validation", "Test")):
        y = (D[s]["label"] == "UP").to_numpy()
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=C["base"])
        for k in FIGM:
            fpr, tpr, _ = roc_curve(y, pred[(k, s)][:, 2])
            ax.plot(fpr, tpr, color=C[k], lw=1.8,
                    label=f"{MODELS[k]} (AUC {roc_auc_score(y, pred[(k, s)][:, 2]):.3f})")
        ax.set_title(f"{s} set: UP vs rest")
        ax.set_xlabel("False positive rate")
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=7)
    axes[0].set_ylabel("True positive rate")
    save(fig, "fig03_roc")


def fig_calibration(D):
    te = D["Test"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    ax = axes[0]
    y = (te["label"] == "UP").to_numpy()
    lim = 0
    for k in FIGM:
        p = te[f"pup_{k}"].to_numpy()
        g = pd.DataFrame({"p": p, "y": y, "q": pd.qcut(p, 10, labels=False, duplicates="drop")}).groupby("q").mean()
        ax.plot(100 * g["p"], 100 * g["y"], "-o", color=C[k], ms=4, lw=1.6, mec="white", mew=1, label=MODELS[k])
        lim = max(lim, 100 * g[["p", "y"]].to_numpy().max())
    ax.plot([0, lim * 1.05], [0, lim * 1.05], ls="--", lw=1, color=C["base"])
    ax.set_xlabel("Predicted P(UP), decile mean (%)")
    ax.set_ylabel("Observed UP rate (%)")
    ax.set_title("Reliability of P(UP), test")
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    tr = te[te["trad"]]
    lo, hi = 0, 0
    for k in FIGM:
        # bins on the calibrated value itself (it is a step function, so equal-count bins may merge)
        g = tr.assign(q=pd.qcut(tr[f"EV_{k}"].rank(method="dense"), 10, labels=False, duplicates="drop")) \
            .groupby("q").agg(ev=(f"EV_{k}", "mean"), net=("net", "mean")) * 100
        ax.plot(g["ev"], g["net"], "-o", color=C[k], ms=4, lw=1.6, mec="white", mew=1, label=MODELS[k])
        lo, hi = min(lo, g.to_numpy().min()), max(hi, g.to_numpy().max())
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color=C["base"])
    ax.axhline(0, color=C["text2"], lw=0.6)
    ax.set_xlabel("Expected net return from validation calibrator (%)")
    ax.set_ylabel("Realised mean net return (%)")
    ax.set_title("Expected vs realised net return, test")
    save(fig, "fig04_calibration")


def fig_deciles(dec_rows):
    dtab = dec_rows["Test"][0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    v = dtab["Mean net %"].to_numpy()
    ax.bar(dtab["Decile"], v, color=[C["pos"] if x >= 0 else C["neg"] for x in v], width=0.72, edgecolor="white")
    ax.axhline(0, color=C["text2"], lw=0.8)
    ax.set_xticks(dtab["Decile"])
    ax.set_xlabel("Daily score decile (10 = highest)")
    ax.set_ylabel("Mean net return per trade (%)")
    ax.set_title("Net return by score decile, test")
    ax = axes[1]
    ax.bar(dtab["Decile"], dtab["UP %"], color=C["up"], width=0.72, edgecolor="white")
    base = (dtab["UP %"] * dtab["N"]).sum() / dtab["N"].sum()
    ax.axhline(base, color=C["text2"], lw=1, ls="--")
    ax.set_ylim(0, max(dtab["UP %"].max(), base) * 1.18)
    ax.text(10.45, base * 1.03, f"base rate {base:.1f}%", ha="right", va="bottom", fontsize=7.5, color=C["text2"])
    ax.set_xticks(dtab["Decile"])
    ax.set_xlabel("Daily score decile (10 = highest)")
    ax.set_ylabel("UP (+8% first) rate (%)")
    ax.set_title("Hit rate by score decile, test")
    save(fig, "fig05_deciles")


def fig_equity(curves):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    series = [("rf", "Random forest signals", C["rf"]), ("rule", "Breakout rule, no model", C["gbm"]),
              ("bh", "Buy & hold (no costs)", C["base"])]
    for k, name, col in series:
        c = curves[(k, "Test")][0] * 10
        a1.plot(c.index, c.to_numpy(), color=col, lw=1.8, label=name)
        direct_label(a1, c.index[-1], c.iloc[-1], f"{c.iloc[-1]:.2f}", col)
        dd = 100 * (c / np.maximum.accumulate(np.r_[10.0, c.to_numpy()])[1:] - 1)
        a2.plot(c.index, dd, color=col, lw=1.3)
    a1.set_ylabel("Portfolio value (Rs lakh)")
    a1.set_title("Test-set portfolio (10 positions, costs and tax included)")
    a1.legend(fontsize=7.5, loc="lower left")
    a2.set_ylabel("Drawdown (%)")
    fig.align_ylabels()
    save(fig, "fig06_equity_test")


def fig_importance(imp, gp):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    t = imp.head(20).iloc[::-1]
    ax.barh(t["Feature"], 100 * t["MDI importance"], color=C["rf"], height=0.7, edgecolor="white")
    ax.set_xlabel("Mean decrease in impurity (%)")
    ax.set_title("Top 20 inputs (training)")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    g = gp.iloc[::-1]
    ax.barh(g["Group"], 100 * g["AUC drop"], xerr=100 * g["AUC drop SD"], color=C["rf"], height=0.7,
            edgecolor="white", error_kw=dict(ecolor=C["text2"], lw=0.8, capsize=2))
    ax.axvline(0, color=C["text2"], lw=0.8)
    ax.set_xlabel("AUC(UP) drop when shuffled (points x100)")
    ax.set_title("Input groups (test, permutation)")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig07_importance")


def fig_confusion(conf):
    rn = conf / conf.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.imshow(rn, cmap=SEQ, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{100 * rn[i, j]:.1f}%\n({conf[i, j]:,})", ha="center", va="center", fontsize=7.5,
                    color="white" if rn[i, j] > 0.55 else C["text"])
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted (highest probability)")
    ax.set_ylabel("Actual")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Random forest, test (row %)")
    save(fig, "fig08_confusion_test")


def fig_walkforward(wf):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.0), sharex=True)
    x = np.arange(len(wf))
    auc = wf["AUC UP"].to_numpy()
    a1.bar(x, auc - 0.5, bottom=0.5, color=[C["pos"] if z >= 0.5 else C["neg"] for z in auc], width=0.7,
           edgecolor="white")
    a1.axhline(0.5, color=C["text2"], lw=1)
    a1.text(len(wf) - 0.5, 0.5, "0.5 = no skill", ha="right", va="bottom", fontsize=7, color=C["text2"])
    a1.set_ylabel("AUC (UP vs rest)")
    a1.set_title("Walk-forward folds: ranking skill and signal outcome")
    v = wf["Signal mean net %"].to_numpy()
    a2.bar(x, np.nan_to_num(v), color=[C["pos"] if (not np.isnan(z) and z >= 0) else C["neg"] for z in v],
           width=0.7, edgecolor="white")
    for i, (z, n) in enumerate(zip(v, wf["Signals"])):
        a2.text(i, (0 if np.isnan(z) else z), f"{n}", ha="center", va="bottom" if (np.isnan(z) or z >= 0) else "top",
                fontsize=6.5, color=C["text2"])
    a2.axhline(0, color=C["text2"], lw=0.8)
    a2.set_ylabel("Signal mean net (%)")
    a2.set_xticks(x, wf["Fold start"], rotation=60, ha="right", fontsize=7)
    a2.set_xlabel("Fold start (numbers above bars = signals)")
    fig.align_ylabels()
    save(fig, "fig09_walkforward_folds")


# =================================================================================================================
# writers
# =================================================================================================================
def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else ""
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.0f}" if abs(v) >= 1e5 else f"{v:.6g}"
    return str(v).replace("|", "/")


def md(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def write_excel():
    with pd.ExcelWriter(OUT / "paper_tables.xlsx") as w:
        pd.DataFrame([(n, c) for n, (_, c) in TABLES.items()], columns=["Sheet", "Caption"]) \
            .to_excel(w, sheet_name="index", index=False)
        for n, (df, _) in TABLES.items():
            df.to_excel(w, sheet_name=n[:31], index=False)


def write_latex():
    parts = ["% Generated by paper_stats.py. Needs \\usepackage{booktabs}; wide tables may need \\resizebox.\n"]
    for n, (df, cap) in TABLES.items():
        try:
            parts.append(df.to_latex(index=False, caption=cap, label=f"tab:{n}", escape=True, na_rep="--",
                                     float_format=lambda x: f"{x:.4g}"))
        except Exception as e:  # pragma: no cover
            parts.append(f"% {n}: could not render ({e})\n")
    (OUT / "tables.tex").write_text("\n".join(parts), encoding="utf-8")


def write_report(spans, summary, quick):
    T = {n: df for n, (df, _) in TABLES.items()}
    cap = {n: c for n, (_, c) in TABLES.items()}

    def sec(n, cols=None, where=None):
        df = T[n]
        if where is not None:
            df = df[where(df)]
        if cols:
            df = df[cols]
        return f"**{cap[n]}** (`tables/{n}.csv`)\n\n{md(df)}\n"

    rep = [f"# Model statistics for the paper: NEPSE breakout + random forest\n",
           f"Generated {summary['created']} by `paper_stats.py`{' (quick mode)' if quick else ''}. "
           "All tables are also in `paper_tables.xlsx` and `tables.tex`; figures are in `figures/` (300 dpi).\n",
           "## 1. Design\n", sec("t01_settings"),
           "Train, validation and test are consecutive in time. Each boundary drops the preceding "
           f"{H} sessions because a label needs up to {H} sessions of future prices; without the purge, the last "
           "training labels would use prices from the validation period. The test set was used only once, after "
           "the model and calibrator were fixed.\n",
           "## 2. Data\n", sec("t02_data"),
           "Figures: `fig01_split_timeline.png`, `fig02_class_balance.png`.\n",
           "## 3. Model selection on the validation set\n", sec("t03_hyperparameters"),
           "## 4. Classification performance\n",
           sec("t04_classification", where=lambda d: d["Universe"] == "All rows"),
           sec("t04_classification", where=lambda d: d["Universe"] == "Breakouts").replace(
               cap["t04_classification"], "Same, breakout candidates only"),
           sec("t05_auc_differences"), sec("t06_per_class_test"), sec("t07_confusion_test"),
           "Figures: `fig03_roc.png`, `fig04_calibration.png`, `fig08_confusion_test.png`.\n",
           "## 5. Ranking skill\n", sec("t08_information_coefficient"), sec("t09_deciles"), sec("t10_decile_spread"),
           "Figure: `fig05_deciles.png`.\n",
           "## 6. Trade-level results\n", sec("t11_signals"), sec("t11b_signals_equal_coverage"),
           sec("t12_signal_tests"),
           "## 7. Portfolio results\n", sec("t13_portfolio"), sec("t14_test_by_fiscal_year"),
           "Figure: `fig06_equity_test.png`.\n"]
    if "t15_walkforward_folds" in T:
        rep += ["## 8. Robustness: walk-forward record\n", sec("t15_walkforward_folds"),
                "Figure: `fig09_walkforward_folds.png`.\n"]
    rep += ["## 9. Input importance\n", sec("t16_importance_groups"),
            sec("t17_importance_features", where=lambda d: d.index < 25),
            "Calendar inputs (Nepali month, fiscal quarter, days to/since quarter end, position in the trading "
            "week, days since the previous session) take the same value for every stock in a session. Their importance "
            "therefore measures *timing* (which sessions are good to buy in), not *stock selection*; they cannot "
            "contribute to the within-session information coefficient in section 5. A negative AUC drop means the "
            "model did better on the test set without that group.\n",
            "Full list in `tables/t17_importance_features.csv`. Figure: `fig07_importance.png`. "
            "Appendix tables `tA1_features_numeric.csv` and `tA2_features_categorical.csv` describe every input.\n",
            "## 10. Methods notes and limitations (state these in the paper)\n",
            "- **Statistical dependence.** Stock-days on the same session share the market move, and outcomes of "
            f"neighbouring sessions overlap for up to {H} sessions. Confidence intervals therefore resample whole "
            "sessions, and time-series t-statistics use Newey-West standard errors with lag 20. The iid tests in "
            "the signal-test table are optimistic.\n",
            "- **Design selection.** The trading rule (breakout definition, +8%/-5% exits, 20-session limit, "
            "1% expected-return cut-off, random-forest settings) was chosen in earlier research that tried about "
            "60 designs on a 2019-2026 walk-forward, which overlaps the test period. The test set is out-of-sample "
            "for model fitting and calibration, not for the choice of design. That research reported a deflated "
            "Sharpe ratio of 0.03 and a probability of backtest overfitting of 0.57 (rf_breakout.py header). "
            "`paper_revision.py` redoes the design choice on validation only and recomputes both on a documented "
            "63-design grid (see `revision/report.md`).\n",
            "- **Look-ahead inputs removed.** Gap_Next_Days and Is_Week_Last are built from the actual date of the "
            "next session, which includes closures not announced in advance. All models in this report are fitted "
            "without them. Since 2026-12-07 the production model and its walk-forward record (section 8) leave them "
            "out too; with them, the 2019-26 record was +7.46%/yr instead of +7.54%/yr (revision/tables/tR15).\n",
            "- **Validation portfolio rows** use a calibrator fitted on the same validation data, so they are "
            "in-sample for the calibration step.\n",
            "- **Execution.** Backtests buy at the open and exit at exactly +8% / -5% (gap openings and "
            "lower-circuit closes excepted); open positions are marked at the close less half the round-trip cost. "
            "Real fills, partial fills and liquidity limits are not modelled beyond the turnover filter.\n",
            "- **Prices** come from NEPSE's official daily file up to its last date and from the raw export after "
            "that. The raw export had shifted dates (19% of 2022 rows carried the previous session's prices), "
            "missing sessions and non-trading days in 2021-2023. Prices are back-adjusted for bonus and right "
            "shares with the factor official previous close / previous close, which finds resets of any size "
            "(NEPSE adjusts this field in most cases from 2018). Otherwise an open beyond the "
            "daily band marks a reset.\n",
            "- **Price band.** NEPSE widened the daily band from 10% to 15% on 2026-04-20 (last part of the test "
            "set). The trading rules (skip buys opening >= 9% up; lower-circuit stop fills at the close) were "
            "designed for the 10% band and are conservative under the wider band.\n",
            "- **Universe.** Results cover the stocks in transactions.csv; check whether delisted or merged stocks "
            "are included before making survivorship claims.\n"]
    (OUT / "report.md").write_text("\n".join(rep), encoding="utf-8")


if __name__ == "__main__":
    main()

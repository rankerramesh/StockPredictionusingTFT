"""
Is the v6 input set better than v5? A fast check with the tuned random forest, BEFORE any deep model is trained:
fit on the training years, score the validation years (the test set is not used). Same rows for every set.

  A. v5 inputs as in the random-forest study (calendar of the REALISED buy session)
  B. v5 inputs with the SCHEDULED calendar of v6 (isolates the calendar look-ahead)
  C0. v6 with the five drifting levels replaced by their ranks only (the first v6 design) + PPO block
  C. v6 (ranks and levels) + PPO block: the final TFT-PPO inputs
  D. v6 (ranks and levels) + MACD block: the final TFT-MACD inputs

Run:     py -3.12 paper_feature_check.py        (about 10 min)
Output:  paper_stats/tables/tF1_feature_set_check.csv
"""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score

import paper_feature_lists as pf
import paper_stats as ps
import rf_breakout as rb
from baseline_gbm import CAT_FEATURES
from pipeline_config import PipelineConfig

T0 = time.time()
TRAIN = ("2017-07-17", "2022-06-21")
VAL = ("2022-07-17", "2024-06-16")


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def v6_frame(cfg):
    df = pd.read_csv(cfg.data_dir / pf.OUT_NAME, parse_dates=["Date", "Signal_Date"],
                     dtype={c: str for c in pf.STATIC_CATS + pf.KNOWN_CATS + pf.UNKNOWN_CATS})
    df = df.sort_values(["Stock", "Date"]).reset_index(drop=True)
    g = df.groupby("Stock", sort=False)
    unknown = pf.BASE_REALS + pf.MACD_BLOCK + pf.PPO_BLOCK + pf.UNKNOWN_CATS + ["Volume_Spike"]
    buy_gap = df["Gap_Return"].copy()                   # the buy session's own open gap (not an input)
    for c in unknown:
        df[c] = g[c].shift(1)                           # signal-day values, as in the random-forest frame
    df["Buy_Gap"] = buy_gap
    df = df[df["Date"] >= rb.LABEL_START].dropna(subset=pf.BASE_REALS + pf.MACD_BLOCK + pf.PPO_BLOCK)
    df["liq"] = df.groupby("Date")["Log_Turnover"].rank(pct=True) >= 0.5
    df["can_buy"] = df["Buy_Gap"] < rb.MAX_OPEN_GAP
    df["brk"] = (df["New_High_20"] >= 1) & (df["Volume_Spike"] >= rb.BREAKOUT_VOL)
    return df


def daily_ic(d, score):
    x = pd.DataFrame({"s": score, "n": d["Net_Ret"].to_numpy(), "k": d["Session_Idx"].to_numpy()}).dropna()
    ic = x.groupby("k").apply(lambda z: stats.spearmanr(z["s"], z["n"]).statistic if len(z) >= 10 else np.nan).dropna()
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic))


def main():
    cfg = PipelineConfig()
    rf = dict(min_samples_leaf=400, max_features="sqrt")
    v6 = v6_frame(cfg)
    log(f"v6 frame: {len(v6):,} rows")
    tab, _, _, _ = rb.build_frame(cfg)
    v5 = tab[tab["label"].notna()].copy()
    log(f"v5 frame: {len(v5):,} rows")
    key = ["Stock", "Date"]
    both = v6.merge(v5[key + ps.FEATS], on=key, suffixes=("", "_v5"))
    both = both[both["Label"].notna()]
    log(f"common labelled rows: {len(both):,}")
    v5_known = ["Week_Position", "BS_Month", "Fiscal_Quarter", "Gap_Prev_Days", "BS_Month_Sin", "BS_Month_Cos",
                "Days_To_FQ_End", "Days_Since_FQ_End"]
    sched_for = {"Week_Position": "Sched_Week_Position", "Gap_Prev_Days": "Sched_Gap_Prev_Days"}
    v5_cols = [c + ("_v5" if c in v6.columns else "") for c in ps.FEATS]
    v5_num = [c + ("_v5" if c in v6.columns else "") for c in ps.NUM_F]
    v5_cat = [c + ("_v5" if c in v6.columns else "") for c in CAT_FEATURES]
    sched_cols = [sched_for.get(c, c) if c in v5_known else c2 for c, c2 in zip(ps.FEATS, v5_cols)]
    sched_num = [sched_for.get(c, c) if c in v5_known else c2 for c, c2 in zip(ps.NUM_F, v5_num)]
    sched_cat = [sched_for.get(c, c) if c in v5_known else c2 for c, c2 in zip(CAT_FEATURES, v5_cat)]
    v6_num_base = pf.KNOWN_REALS + pf.BASE_REALS
    v6_cat = pf.STATIC_CATS + pf.KNOWN_CATS + pf.UNKNOWN_CATS
    ranks_only = [c for c in v6_num_base if c not in pf.LEVEL_REALS]
    sets = {"A. v5 inputs, realised calendar": (v5_num, v5_cat),
            "B. v5 inputs, scheduled calendar": (sched_num, sched_cat),
            "C0. v6, ranks only (levels replaced) + PPO": (ranks_only + pf.PPO_BLOCK, v6_cat),
            "C. v6 + PPO block (final)": (v6_num_base + pf.PPO_BLOCK, v6_cat),
            "D. v6 + MACD block (final)": (v6_num_base + pf.MACD_BLOCK, v6_cat)}
    tr = both[(both["Date"] >= TRAIN[0]) & (both["Date"] <= TRAIN[1])]
    va = both[(both["Date"] >= VAL[0]) & (both["Date"] <= VAL[1])]
    rows = []
    for name, (num, cat) in sets.items():
        t_ = time.time()
        for c in cat:
            both[c] = both[c].astype(str)
        tr_, va_ = tr.copy(), va.copy()
        for c in cat:
            tr_[c], va_[c] = tr_[c].astype(str), va_[c].astype(str)
        m = ps.make_model("rf", num=num, cat=cat, **rf).fit(tr_[num + cat], tr_["Label"].astype(str))
        P = m.predict_proba(va_[num + cat])
        cls = list(m.classes_)
        score = P[:, cls.index("UP")] - P[:, cls.index("DOWN")]
        trd = (va_["liq"] & va_["can_buy"]).to_numpy()
        brk = trd & va_["brk"].to_numpy()
        ic_t, t_t = daily_ic(va_[trd], score[trd])
        ic_b, t_b = daily_ic(va_[brk], score[brk])
        net = va_["Net_Ret"].to_numpy(float)
        sb, st = score[brk], score[trd]
        top_b = sb >= np.quantile(sb, 0.90)              # top 10% of all validation breakouts (timing + selection)
        top_t = st >= np.quantile(st, 0.98)              # top 2% of all tradable stock-days (like STRONG BUY)
        nb, nt = net[brk][top_b], net[trd][top_t]
        sess_b = va_["Session_Idx"].to_numpy()[brk][top_b]
        sess_t = va_["Session_Idx"].to_numpy()[trd][top_t]
        rows.append({"Input set": name, "Inputs": len(num) + len(cat), "Val log-loss": log_loss(va_["Label"].astype(str), P, labels=cls),
                     "Val AUC UP": roc_auc_score(va_["Label"] == "UP", P[:, cls.index("UP")]),
                     "Val IC tradable": ic_t, "t": t_t, "Val IC breakouts": ic_b, "t ": t_b,
                     "Top 10% breakouts: mean net %": 100 * nb.mean(),
                     "Top 10% breakouts: session mean %": 100 * pd.Series(nb).groupby(sess_b).mean().mean(),
                     "Top 10% breakouts: sessions": len(set(sess_b)),
                     "Top 2% tradable: mean net %": 100 * nt.mean(),
                     "Top 2% tradable: session mean %": 100 * pd.Series(nt).groupby(sess_t).mean().mean(),
                     "Top 2% tradable: sessions": len(set(sess_t)),
                     "Train rows": len(tr_), "Val rows": len(va_)})
        log(f"{name}: log-loss {rows[-1]['Val log-loss']:.4f}, AUC {rows[-1]['Val AUC UP']:.4f}, "
            f"IC {ic_t:.4f} / breakouts {ic_b:.4f} ({time.time() - t_:.0f}s)")
    out = pd.DataFrame(rows)
    out.round(4).to_csv(cfg.data_dir / "paper_stats" / "tables" / "tF1_feature_set_check.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

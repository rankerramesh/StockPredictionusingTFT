"""
Gradient-boosting BENCHMARK (scikit-learn HistGradientBoosting). Not used for signals.

Same features, same two targets, same walk-forward folds and the same signal rules as the TFT,
so `calibrate gbm` / `backtest gbm` print directly comparable tables. If the TFT cannot match
this, it is not adding value. It also runs in minutes on a CPU, so it is the quick way to test
an idea before spending a Colab run.

Tabular sample for buy row j = unknown features of the signal row (j-1)
                              + known calendar features of the buy row (j).
"""
import numpy as np
import pandas as pd

from pipeline_config import PipelineConfig
from short_term_data_prep import FEATURE_SPEC, HOLD_SESSIONS, LABEL, REL_LABEL, TARGETS
from short_term_train_tft import EXPORT_COLS, PROB_PREFIX, PRODUCTION, fold_plan, load_features

CAT_FEATURES = ["Sector"] + FEATURE_SPEC["time_varying_unknown_categoricals"] \
    + FEATURE_SPEC["time_varying_known_categoricals"]
FEATURES = FEATURE_SPEC["time_varying_unknown_reals"] + FEATURE_SPEC["time_varying_known_reals"] + CAT_FEATURES


def tabular_frame(df):
    df = df.sort_values(["Stock", "Date"]).copy()
    df["Buy_Gap"] = df["Gap_Return"]                       # the buy session's own open gap (not an input)
    g = df.groupby("Stock")
    for c in FEATURE_SPEC["time_varying_unknown_reals"] + FEATURE_SPEC["time_varying_unknown_categoricals"]:
        df[c] = g[c].shift(1)                              # signal-day values
    df = df.dropna(subset=FEATURE_SPEC["time_varying_unknown_reals"])
    for c in CAT_FEATURES:
        df[c] = df[c].astype(str).astype("category")
    return df


def run_baseline(cfg=None):
    from sklearn.ensemble import HistGradientBoostingClassifier

    cfg = cfg or PipelineConfig()
    df = load_features(cfg.features_csv)
    labelled = df.dropna(subset=TARGETS)
    plans = [p for p in fold_plan(labelled, cfg) if p["name"] != PRODUCTION]
    tab = tabular_frame(df)
    tab = tab[tab[LABEL].notna() & tab[REL_LABEL].notna()]

    out = []
    for p in plans:
        (tr_lo, _), (_, va_hi), (te_lo, te_hi) = p["train"], p["val"], p["test"]
        tr = tab[(tab["Session_Idx"] >= tr_lo) & (tab["Session_Idx"] < va_hi)]     # no early stopping: use val too
        te = tab[(tab["Session_Idx"] >= te_lo) & (tab["Session_Idx"] < te_hi)]
        if te.empty:
            continue
        res = te[["Stock"] + [c for c in EXPORT_COLS if c != "Gap_Return"]].copy()
        res.insert(1, "Fold", p["name"])
        res["Gap_Return"] = te["Buy_Gap"].to_numpy()
        for target in TARGETS:
            clf = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                l2_regularization=1.0, categorical_features="from_dtype", early_stopping=False, random_state=42,
            ).fit(tr[FEATURES], tr[target])
            prob = clf.predict_proba(te[FEATURES])
            for j, cls in enumerate(clf.classes_):
                res[f"{PROB_PREFIX[target]}_{cls}_{HOLD_SESSIONS}"] = prob[:, j].astype(np.float32)
        out.append(res)
        print(f"  -> fold {p['name']}: trained on {len(tr):,} rows, predicted {len(te):,}", flush=True)

    cfg.predictions_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.oos_predictions.with_name("oos_predictions_gbm.csv")
    pd.concat(out, ignore_index=True).to_csv(path, index=False)
    print(f"  -> benchmark out-of-sample record -> {path}")
    return {"output": str(path), "folds": len(out)}


if __name__ == "__main__":
    run_baseline()

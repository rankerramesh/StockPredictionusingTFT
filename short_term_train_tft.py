"""
TFT training (v5): two-target classifier, walk-forward folds + production model. Run on Colab GPU.

Each sample:
    encoder = last `encoder_length` sessions of a stock, ending on the SIGNAL session
    decoder = 1 step: the BUY session (next session), seeing only known calendar inputs
    targets = Label_10 (UP / NONE / DOWN: +5% before -5%, sellable T+2 .. 10 sessions)
              Rel_10   (TOP / MID / BOT: 3-10 session return vs all stocks bought that day)

Walk-forward: for every fold start date a separate model is trained only on sessions before
that date (minus an embargo), early-stopped on the `val_sessions` just before it, and used to
predict the fold's test period. All test periods together form predictions/oos_predictions.csv,
the out-of-sample record used for cut-offs and backtests.
The production model is trained the same way on everything up to the latest labelled session.

Folds are resumable: a fold whose prediction file exists is skipped (use --force to redo).
"""
import os
import pickle
import shutil
import time
import warnings

import numpy as np
import pandas as pd

from pipeline_config import PipelineConfig
from short_term_data_prep import (EXIT_OFFSET, FEATURE_SPEC, FWD_RET, HOLD_SESSIONS, LABEL, LABEL_START, REL_LABEL,
                                  TARGETS, TRADE_RET)

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", category=UserWarning)

CATEGORICAL_COLS = (FEATURE_SPEC["static_categoricals"]
                    + FEATURE_SPEC["time_varying_known_categoricals"]
                    + FEATURE_SPEC["time_varying_unknown_categoricals"])
# probability column prefix per target: P_UP_10 / P_NONE_10 / P_DOWN_10 and Q_TOP_10 / Q_MID_10 / Q_BOT_10
PROB_PREFIX = {LABEL: "P", REL_LABEL: "Q"}
EXPORT_COLS = ["Date", "Signal_Date", "Sector", "Session_Idx", "Open", "Gap_Return",
               LABEL, REL_LABEL, TRADE_RET, FWD_RET, EXIT_OFFSET]
PRODUCTION = "production"


def patch_torch_load():
    """PyTorch 2.6+ defaults torch.load(weights_only=True); pytorch-forecasting checkpoints
    contain pickled encoders/normalizers. Only load checkpoints you created yourself."""
    import torch
    if getattr(torch.load, "_tft_patched", False):
        return
    original = torch.load

    def _load_full(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    _load_full._tft_patched = True
    torch.load = _load_full


def load_tft_cpu(ckpt_path):
    """
    Load a checkpoint trained on a GPU (Colab) on a CPU-only machine. The pickled loss / metrics
    (torchmetrics) remember their CUDA device and crash on .to('cpu') without CUDA, so their
    device is reset inside the checkpoint before the model is built.
    """
    import io

    import torch
    import torchmetrics
    from pytorch_forecasting import TemporalFusionTransformer

    patch_torch_load()
    cpu = torch.device("cpu")
    ckpt = torch.load(str(ckpt_path), map_location=cpu, weights_only=False)

    def to_cpu(obj):
        if isinstance(obj, torchmetrics.Metric):
            obj._device = cpu
        if isinstance(obj, torch.nn.Module):
            for m in obj.modules():
                if isinstance(m, torchmetrics.Metric):
                    m._device = cpu
        elif isinstance(obj, (list, tuple)):
            for o in obj:
                to_cpu(o)
        elif isinstance(obj, dict):
            for o in obj.values():
                to_cpu(o)

    to_cpu(ckpt.get("hyper_parameters", {}))
    buf = io.BytesIO()
    torch.save(ckpt, buf)
    buf.seek(0)
    model = TemporalFusionTransformer.load_from_checkpoint(buf, map_location=cpu)
    model.eval()
    return model


# -------------------------------------------------------------
# Data loading / fold planning
# -------------------------------------------------------------
def load_features(path):
    df = pd.read_csv(path, dtype={c: str for c in CATEGORICAL_COLS}, parse_dates=["Date", "Signal_Date"])
    df = df.sort_values(["Stock", "Date"]).reset_index(drop=True)
    df["time_idx"] = df.groupby("Stock").cumcount()
    return df


def session_of(df, date):
    """First session index on/after `date`."""
    s = df.loc[df["Date"] >= pd.Timestamp(date), "Session_Idx"]
    return int(s.min()) if len(s) else int(df["Session_Idx"].max()) + 1


def fold_plan(labelled, cfg):
    """
    Session-index ranges [lo, hi) per fold:  train | embargo | val | embargo | test.
    The embargo (HOLD_SESSIONS) keeps every label window inside its own range.
    """
    emb = HOLD_SESSIONS
    first, end = session_of(labelled, LABEL_START), int(labelled["Session_Idx"].max()) + 1
    starts = [session_of(labelled, d) for d in cfg.fold_start_dates()]
    starts = [s for s in starts if s < end]
    plans = []
    for name, test_lo, test_hi in ([(d, s, e) for d, s, e in zip(cfg.fold_start_dates(), starts, starts[1:] + [end])]
                                   + [(PRODUCTION, end, end)]):
        val_hi = test_lo - (emb if name != PRODUCTION else 0)
        val_lo = val_hi - cfg.val_sessions
        plans.append({"name": name, "train": (first, val_lo - emb), "val": (val_lo, val_hi), "test": (test_lo, test_hi)})
    return plans


def prediction_filter(lookup, lo, hi):
    """
    Keep samples whose prediction (buy) session lies in [lo, hi).
    pytorch-forecasting also adds shorter-encoder copies of each series' last time step;
    keep only the longest-encoder sample per (Stock, prediction step) so no sample repeats.
    """
    def _f(index_df):
        key = pd.MultiIndex.from_arrays([index_df["Stock"].astype(str), index_df["time_idx_first_prediction"]])
        sess = lookup.reindex(key).to_numpy()
        in_range = (sess >= lo) & (sess < hi)
        order = index_df.sort_values("time_idx_first").index
        first = ~index_df.loc[order].duplicated(["Stock", "time_idx_first_prediction"], keep="first")
        return in_range & first.reindex(index_df.index).to_numpy()
    return _f


# -------------------------------------------------------------
# Dataset / model builders
# -------------------------------------------------------------
def build_training_dataset(train_df, cfg):
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import MultiNormalizer, NaNLabelEncoder

    return TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target=TARGETS,
        group_ids=["Stock"],
        max_encoder_length=cfg.encoder_length,
        min_encoder_length=cfg.min_encoder_length,
        max_prediction_length=1,
        min_prediction_length=1,
        static_categoricals=FEATURE_SPEC["static_categoricals"],
        time_varying_known_categoricals=FEATURE_SPEC["time_varying_known_categoricals"],
        time_varying_known_reals=FEATURE_SPEC["time_varying_known_reals"],
        time_varying_unknown_categoricals=FEATURE_SPEC["time_varying_unknown_categoricals"],
        time_varying_unknown_reals=FEATURE_SPEC["time_varying_unknown_reals"],
        categorical_encoders={c: NaNLabelEncoder(add_nan=True) for c in CATEGORICAL_COLS},
        target_normalizer=MultiNormalizer([NaNLabelEncoder() for _ in TARGETS]),
        add_relative_time_idx=True,
        add_encoder_length=True,
        add_target_scales=False,
        allow_missing_timesteps=False,
    )


def build_model(training_dataset, cfg):
    from pytorch_forecasting.metrics import CrossEntropy, MultiLoss
    from pytorch_forecasting.models import TemporalFusionTransformer

    n_classes = [len(n.classes_) for n in target_encoders(training_dataset.target_normalizer)]
    return TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=cfg.learning_rate,
        hidden_size=cfg.hidden_size,
        attention_head_size=cfg.attention_heads,
        dropout=cfg.dropout,
        hidden_continuous_size=cfg.hidden_continuous_size,
        output_size=n_classes,
        loss=MultiLoss([CrossEntropy() for _ in TARGETS]),
        reduce_on_plateau_patience=2,
        optimizer="adam",
        weight_decay=1e-4,
    )


def target_encoders(target_normalizer):
    """List of label encoders (one per target)."""
    return list(getattr(target_normalizer, "normalizers", [target_normalizer]))


def logits_list(prediction):
    """Model output 'prediction' as a list of [N, 1, n_classes] tensors (one per target)."""
    return prediction if isinstance(prediction, (list, tuple)) else [prediction]


def class_probabilities(model, loader, target_normalizer):
    """Dict of probability columns (P_UP_10, ..., Q_TOP_10, ...) in loader order."""
    import torch
    model.eval()
    probs = [[] for _ in TARGETS]
    with torch.no_grad():
        for x, _ in loader:
            x = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in x.items()}
            for i, logits in enumerate(logits_list(model(x)["prediction"])):
                probs[i].append(torch.softmax(logits[:, 0, :], dim=-1).cpu().numpy())
    out = {}
    for i, t in enumerate(TARGETS):
        p = np.concatenate(probs[i])
        for cls, j in target_encoders(target_normalizer)[i].classes_.items():
            out[f"{PROB_PREFIX[t]}_{cls}_{HOLD_SESSIONS}"] = p[:, j].astype(np.float32)
    return out


def predict_probabilities(model, dataset, df, batch_size=1024):
    """DataFrame: Stock, probabilities for both targets, and the buy row's dates / labels / trade results."""
    loader = dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    idx = dataset.decoded_index  # same order as the non-shuffled loader
    res = pd.DataFrame({"Stock": idx["Stock"].astype(str).to_numpy(),
                        "time_idx": idx["time_idx_first_prediction"].to_numpy()})
    for col, values in class_probabilities(model, loader, dataset.target_normalizer).items():
        res[col] = values
    return res.merge(df[["Stock", "time_idx"] + EXPORT_COLS], on=["Stock", "time_idx"], how="left").drop(columns=["time_idx"])


# -------------------------------------------------------------
# One fold
# -------------------------------------------------------------
def train_fold(cfg, labelled, lookup, plan, fast_dev_run=False):
    import torch
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    class EpochLog(Callback):
        """One line per epoch (the progress bar is off: it floods the Colab log)."""
        def on_train_start(self, trainer, module):
            self.t0 = time.time()

        def on_validation_epoch_end(self, trainer, module):
            m = trainer.callback_metrics
            if trainer.sanity_checking or "val_loss" not in m:
                return
            tr = f"{float(m['train_loss_epoch']):.4f}" if "train_loss_epoch" in m else "-"
            print(f"     epoch {trainer.current_epoch + 1:2d}/{trainer.max_epochs}: train_loss {tr} "
                  f"val_loss {float(m['val_loss']):.4f}  [{(time.time() - self.t0) / 60:.1f} min]", flush=True)
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

    name = plan["name"]
    (tr_lo, tr_hi), (va_lo, va_hi), (te_lo, te_hi) = plan["train"], plan["val"], plan["test"]
    pl.seed_everything(cfg.seed, workers=True)

    training = build_training_dataset(labelled[labelled["Session_Idx"] < tr_hi], cfg)
    training = training.filter(prediction_filter(lookup, tr_lo, tr_hi))

    def subset(lo, hi):
        ds = TimeSeriesDataSet.from_dataset(training, labelled[labelled["Session_Idx"] < hi], stop_randomization=True)
        return ds.filter(prediction_filter(lookup, lo, hi))

    validation = subset(va_lo, va_hi)
    print(f"  -> samples: train {len(training):,} | val {len(validation):,}", flush=True)

    pin = torch.cuda.is_available()
    nw = cfg.num_workers if pin else 0
    train_loader = training.to_dataloader(train=True, batch_size=cfg.batch_size, num_workers=nw, pin_memory=pin)
    val_loader = validation.to_dataloader(train=False, batch_size=cfg.batch_size * 2, num_workers=nw, pin_memory=pin)

    tft = build_model(training, cfg)
    ckpt_dir = cfg.checkpoint_dir / name
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_cb = ModelCheckpoint(dirpath=str(ckpt_dir), filename="tft-{epoch:02d}-{val_loss:.4f}",
                              monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        accelerator="auto",
        gradient_clip_val=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=cfg.patience, min_delta=1e-4, mode="min"),
                   ckpt_cb, EpochLog()],
        logger=CSVLogger(str(cfg.logs_dir), name=f"tft_v5_{name}"),
        log_every_n_steps=50,
        fast_dev_run=fast_dev_run,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best_path = ckpt_cb.best_model_path
    if best_path and os.path.exists(best_path):
        best = TemporalFusionTransformer.load_from_checkpoint(best_path)
        print(f"  -> best val_loss {float(ckpt_cb.best_model_score):.4f} at {os.path.basename(best_path)}", flush=True)
    else:  # fast_dev_run saves no checkpoints
        best_path = str(ckpt_dir / "last.ckpt")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(best_path)
        best = tft

    cfg.predictions_dir.mkdir(parents=True, exist_ok=True)
    if name == PRODUCTION:
        shutil.copyfile(best_path, cfg.model_ckpt)
        with open(cfg.dataset_params, "wb") as f:
            pickle.dump(training.get_parameters(), f)
        print(f"  -> production model -> {cfg.model_ckpt}\n  -> dataset parameters -> {cfg.dataset_params}", flush=True)
        preds, out = predict_probabilities(best, validation, labelled), cfg.predictions_dir / "production_val.csv"
    else:
        test = subset(te_lo, te_hi)
        preds, out = predict_probabilities(best, test, labelled), cfg.predictions_dir / f"oos_{name}.csv"
    preds.insert(1, "Fold", name)
    preds.to_csv(out, index=False)
    print(f"  -> {len(preds):,} predictions -> {out}", flush=True)
    shutil.rmtree(ckpt_dir, ignore_errors=True)       # keep Drive small; the production model is already copied
    return {"fold": name, "rows": int(len(preds)),
            "best_val_loss": float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None}


def combine_oos(cfg):
    files = sorted(p for p in cfg.predictions_dir.glob("oos_*.csv") if p.name != cfg.oos_predictions.name)
    if not files:
        return None
    oos = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    oos = oos.sort_values(["Date", "Stock"]).drop_duplicates(["Stock", "Date"], keep="last")
    oos.to_csv(cfg.oos_predictions, index=False)
    print(f"[+] Out-of-sample record: {len(oos):,} rows, {oos['Date'].min()} .. {oos['Date'].max()} "
          f"({len(files)} folds) -> {cfg.oos_predictions}")
    return oos


# -------------------------------------------------------------
# Main
# -------------------------------------------------------------
def train_model(cfg=None, force=False, only=None, fast_dev_run=False, max_stocks=None):
    """
    Trains every fold that has no prediction file yet, then the production model.
    only = "folds" | "production" | a fold start date, to limit what is trained.
    """
    cfg = cfg or PipelineConfig()
    patch_torch_load()
    if not cfg.features_csv.exists():
        raise FileNotFoundError(f"{cfg.features_csv} not found. Run the 'prep' stage first.")
    print("\n[1/3] Loading features...")
    df = load_features(cfg.features_csv)
    if max_stocks:
        df = df[df["Stock"].isin(df["Stock"].drop_duplicates().head(max_stocks))].reset_index(drop=True)
    labelled = df.dropna(subset=TARGETS).reset_index(drop=True)   # drops the trailing (unresolved) rows per stock
    labelled["time_idx"] = labelled.groupby("Stock").cumcount()   # keep each series contiguous
    lookup = labelled.set_index(["Stock", "time_idx"])["Session_Idx"]
    sess_date = labelled.groupby("Session_Idx")["Date"].first()
    plans = fold_plan(labelled, cfg)

    def span(lo, hi):
        s = sess_date[(sess_date.index >= lo) & (sess_date.index < hi)]
        return f"{s.iloc[0].date()} .. {s.iloc[-1].date()}" if len(s) else "-"

    print(f"  -> {len(labelled):,} labelled rows, {labelled['Stock'].nunique()} stocks, "
          f"{len(FEATURE_SPEC['time_varying_unknown_reals'])} time-varying inputs, targets {TARGETS}")
    print("\n[2/3] Walk-forward plan")
    for p in plans:
        print(f"  {p['name']:<11} train {span(*p['train'])} | val {span(*p['val'])} | test {span(*p['test'])}")

    print("\n[3/3] Training")
    results = []
    for p in plans:
        name = p["name"]
        if only and not ((only == "folds" and name != PRODUCTION) or only == name):
            continue
        done = cfg.model_ckpt if name == PRODUCTION else cfg.predictions_dir / f"oos_{name}.csv"
        if done.exists() and not force:
            print(f"\n--- {name}: already done ({done.name}), skipping (--force to retrain)")
            continue
        print(f"\n--- {name} ---", flush=True)
        results.append(train_fold(cfg, labelled, lookup, p, fast_dev_run=fast_dev_run))
    combine_oos(cfg)
    print("\n[+] Training complete. Next: python run_pipeline.py calibrate   then   backtest")
    return {"trained": results}


if __name__ == "__main__":
    train_model()

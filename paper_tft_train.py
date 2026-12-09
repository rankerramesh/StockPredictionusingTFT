"""
Training for the TFT paper (phase 2 design). Run on a GPU (Colab); every run is resumable.

Models (same samples, same targets, same folds):
  lstm         LSTM on the time-varying stock inputs (base + MACD block)                       phase 1
  transformer  Transformer encoder on the same inputs                                        phase 2
  tft_macd     TFT: static sector + known-future calendar + stock inputs, MACD block (rupees)  phase 3
  tft_ppo      TFT: the same inputs, PPO block (percent) instead of MACD                      phase 4
Inputs come from paper_features.py (tft_features_v6.csv.gz).

Sample: encoder = the stock's last 40 sessions up to the signal session; decoder = the buy session, which shows
only the scheduled calendar. Two targets (two output heads):
  Label      UP / NONE / DOWN: +8% before -5% within 20 sessions of the buy, sellable from T+2
  Rel_Label  TOP / MID / BOT: the trade's return among all stocks bought the same day (top / bottom 30%)

Runs:
  split      train on sessions before 2022-07-17 (minus a 20-session gap), early stopping on the 90 sessions
             before that gap, predict 2022-07-17 .. end (validation years + test years, never seen in training)
  wf_<date>  half-year walk-forward folds from 2024-01-15: train on everything before the fold, early stopping on
             the 90 sessions before it, predict the fold's half year
Output: <out>/preds/<model>__<run>__s<seed>.csv.gz and <out>/runs.jsonl

Examples:
  python paper_tft_train.py --runs split --seeds 0                 # stage 1: all four models, one seed
  python paper_tft_train.py --runs wf --seeds 0                    # stage 2: walk-forward folds
  python paper_tft_train.py --runs split --seeds 1 2               # stage 3: more seeds for the main comparison
  python paper_tft_train.py --smoke                                # 15 stocks, 2 batches: checks the code only
"""
import argparse
import json
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import paper_feature_lists as pf

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", category=UserWarning)

MODELS = ["lstm", "transformer", "tft_macd", "tft_ppo"]
TARGETS = [pf.TARGET, pf.REL_TARGET]
SPLIT_FROM = "2022-07-17"
WF_STARTS = ["2024-01-15", "2024-07-16", "2025-01-15", "2025-07-16", "2026-01-15", "2026-07-16"]
HOLD = 20                  # label horizon in sessions = gap between train / early-stopping / prediction periods
VAL_SESSIONS = 90
ENC, MIN_ENC = 40, 20
HP = {  # fixed before training; LSTM / Transformer from the phase 2 plan, TFT from the v5 system
    "lstm": dict(hidden=128, layers=2, dropout=0.2, lr=1e-3),
    "transformer": dict(d_model=128, layers=4, heads=8, ff=256, dropout=0.1, lr=5e-4),
    "tft": dict(hidden_size=48, attention_head_size=4, dropout=0.3, hidden_continuous_size=24, lr=1e-3),
}
BATCH, MAX_EPOCHS, PATIENCE = 512, 25, 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ data
def load(path, max_stocks=None):
    cats = pf.STATIC_CATS + pf.KNOWN_CATS + pf.UNKNOWN_CATS
    df = pd.read_csv(path, parse_dates=["Date", "Signal_Date"], dtype={c: str for c in cats}, low_memory=False)
    if max_stocks:
        df = df[df["Stock"].isin(df["Stock"].drop_duplicates().head(max_stocks))]
    df = df[df[pf.TARGET].notna() & df[pf.REL_TARGET].notna()].sort_values(["Stock", "Date"]).reset_index(drop=True)
    df["time_idx"] = df.groupby("Stock").cumcount()          # contiguous per stock (only the last rows lack labels)
    for c in pf.KNOWN_REALS + pf.BASE_REALS + pf.MACD_BLOCK + pf.PPO_BLOCK:
        df[c] = df[c].astype(np.float32)
    return df


def first_session(df, date):
    s = df.loc[df["Date"] >= pd.Timestamp(date), "Session_Idx"]
    return int(s.min()) if len(s) else int(df["Session_Idx"].max()) + 1


def plans(df):
    end = int(df["Session_Idx"].max()) + 1
    first = first_session(df, "2017-07-17")
    out = []
    for name, lo, hi in ([("split", first_session(df, SPLIT_FROM), end)] +
                         [(f"wf_{d}", first_session(df, d),
                           first_session(df, WF_STARTS[i + 1]) if i + 1 < len(WF_STARTS) else end)
                          for i, d in enumerate(WF_STARTS)]):
        va_hi = lo - HOLD
        va_lo = va_hi - VAL_SESSIONS
        out.append(dict(name=name, train=(first, va_lo - HOLD), val=(va_lo, va_hi), test=(lo, hi)))
    return out


def inputs_for(model):
    momentum = pf.PPO_BLOCK if model == "tft_ppo" else pf.MACD_BLOCK
    if model.startswith("tft"):
        return dict(static_categoricals=pf.STATIC_CATS, time_varying_known_categoricals=pf.KNOWN_CATS,
                    time_varying_known_reals=pf.KNOWN_REALS, time_varying_unknown_categoricals=pf.UNKNOWN_CATS,
                    time_varying_unknown_reals=pf.BASE_REALS + momentum)
    return dict(static_categoricals=[], time_varying_known_categoricals=[], time_varying_known_reals=[],
                time_varying_unknown_categoricals=[], time_varying_unknown_reals=pf.BASE_REALS + momentum)


def prediction_filter(lookup, lo, hi):
    """Samples whose prediction (buy) session lies in [lo, hi); one sample (longest encoder) per stock and session."""
    def _f(index_df):
        key = pd.MultiIndex.from_arrays([index_df["Stock"].astype(str), index_df["time_idx_first_prediction"]])
        sess = lookup.reindex(key).to_numpy()
        in_range = (sess >= lo) & (sess < hi)
        order = index_df.sort_values("time_idx_first").index
        keep = ~index_df.loc[order].duplicated(["Stock", "time_idx_first_prediction"], keep="first")
        return in_range & keep.reindex(index_df.index).to_numpy()
    return _f


def datasets(df, plan, model):
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import MultiNormalizer, NaNLabelEncoder
    spec = inputs_for(model)
    cats = spec["static_categoricals"] + spec["time_varying_known_categoricals"] + spec["time_varying_unknown_categoricals"]
    lookup = df.set_index(["Stock", "time_idx"])["Session_Idx"]
    (tr_lo, tr_hi), (va_lo, va_hi), (te_lo, te_hi) = plan["train"], plan["val"], plan["test"]
    is_tft = model.startswith("tft")
    train = TimeSeriesDataSet(
        df[df["Session_Idx"] < tr_hi], time_idx="time_idx", target=TARGETS, group_ids=["Stock"],
        max_encoder_length=ENC, min_encoder_length=MIN_ENC, max_prediction_length=1, min_prediction_length=1,
        # Stock is only the series id (not a model input); stocks listed after the training period are allowed
        categorical_encoders={c: NaNLabelEncoder(add_nan=True) for c in cats + ["Stock"]},
        target_normalizer=MultiNormalizer([NaNLabelEncoder() for _ in TARGETS]),
        add_relative_time_idx=is_tft, add_encoder_length=is_tft, add_target_scales=False,
        allow_missing_timesteps=False, **spec)
    train = train.filter(prediction_filter(lookup, tr_lo, tr_hi))

    def subset(lo, hi):
        ds = TimeSeriesDataSet.from_dataset(train, df[df["Session_Idx"] < hi], stop_randomization=True)
        return ds.filter(prediction_filter(lookup, lo, hi))
    return train, subset(va_lo, va_hi), subset(te_lo, te_hi)


# ------------------------------------------------------------------------------------------------ models
def build_model(model, train):
    import torch
    from torch import nn
    import lightning.pytorch as pl
    n_classes = [len(e.classes_) for e in train.target_normalizer.normalizers]
    if model.startswith("tft"):
        from pytorch_forecasting.metrics import CrossEntropy, MultiLoss
        from pytorch_forecasting.models import TemporalFusionTransformer
        h = HP["tft"]
        return TemporalFusionTransformer.from_dataset(
            train, learning_rate=h["lr"], hidden_size=h["hidden_size"], attention_head_size=h["attention_head_size"],
            dropout=h["dropout"], hidden_continuous_size=h["hidden_continuous_size"], output_size=n_classes,
            loss=MultiLoss([CrossEntropy() for _ in TARGETS]), reduce_on_plateau_patience=2, optimizer="adam",
            weight_decay=1e-4)

    idx = [train.reals.index(c) for c in inputs_for(model)["time_varying_unknown_reals"]]
    h = HP[model]

    class SeqClassifier(pl.LightningModule):
        """LSTM or Transformer encoder over the past inputs; one linear head per target."""
        def __init__(self):
            super().__init__()
            self.idx = idx
            n_in = len(idx)
            if model == "lstm":
                self.enc = nn.LSTM(n_in, h["hidden"], num_layers=h["layers"], batch_first=True, dropout=h["dropout"])
                width = h["hidden"]
            else:
                self.proj = nn.Linear(n_in, h["d_model"])
                self.pos = nn.Parameter(torch.zeros(1, ENC, h["d_model"]))
                layer = nn.TransformerEncoderLayer(h["d_model"], h["heads"], h["ff"], h["dropout"], batch_first=True)
                self.enc = nn.TransformerEncoder(layer, h["layers"])
                width = h["d_model"]
            self.drop = nn.Dropout(h["dropout"])
            self.heads = nn.ModuleList([nn.Linear(width, n) for n in n_classes])
            self.ce = nn.CrossEntropyLoss()

        def forward(self, x):
            z = x["encoder_cont"][..., self.idx]                    # (batch, time, inputs), padded at the end
            lengths = x["encoder_lengths"]
            if model == "lstm":
                packed = nn.utils.rnn.pack_padded_sequence(z, lengths.cpu(), batch_first=True, enforce_sorted=False)
                _, (hn, _) = self.enc(packed)
                feat = hn[-1]
            else:
                t = z.shape[1]
                pad = torch.arange(t, device=z.device)[None, :] >= lengths[:, None]
                e = self.enc(self.proj(z) + self.pos[:, :t], src_key_padding_mask=pad)
                e = e.masked_fill(pad[..., None], 0.0)
                feat = e.sum(1) / lengths[:, None].clamp(min=1)       # mean over the real time steps
            feat = self.drop(feat)
            return [hd(feat) for hd in self.heads]

        def _loss(self, batch):
            x, (y, _) = batch
            ys = y if isinstance(y, (list, tuple)) else [y]
            out = self(x)
            return sum(self.ce(o, t[:, 0].long()) for o, t in zip(out, ys))

        def training_step(self, batch, _):
            loss = self._loss(batch)
            self.log("train_loss", loss, on_epoch=True, on_step=False, batch_size=batch[0]["encoder_cont"].shape[0])
            return loss

        def validation_step(self, batch, _):
            self.log("val_loss", self._loss(batch), on_epoch=True, batch_size=batch[0]["encoder_cont"].shape[0])

        def configure_optimizers(self):
            opt = torch.optim.AdamW(self.parameters(), lr=h["lr"], weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "monitor": "val_loss"}}

    return SeqClassifier()


def probabilities(net, ds, model):
    import torch
    loader = ds.to_dataloader(train=False, batch_size=BATCH * 2, num_workers=0)
    net.eval()
    dev = next(net.parameters()).device
    outs = [[] for _ in TARGETS]
    with torch.no_grad():
        for x, _ in loader:
            x = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in x.items()}
            res = net(x)["prediction"] if model.startswith("tft") else net(x)
            res = res if isinstance(res, (list, tuple)) else [res]
            for i, r in enumerate(res):
                r = r[:, 0, :] if r.dim() == 3 else r
                outs[i].append(torch.softmax(r, -1).cpu().numpy())
    idx = ds.decoded_index
    res = pd.DataFrame({"Stock": idx["Stock"].astype(str).to_numpy(), "time_idx": idx["time_idx_first_prediction"].to_numpy()})
    for i, (t, pre) in enumerate(zip(TARGETS, ("P", "Q"))):
        p = np.concatenate(outs[i])
        for cls, j in ds.target_normalizer.normalizers[i].classes_.items():
            res[f"{pre}_{cls}"] = p[:, j].astype(np.float32)
    return res


# ------------------------------------------------------------------------------------------------ one run
def run_one(df, plan, model, seed, out, smoke=False):
    import torch
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    name = f"{model}__{plan['name']}__s{seed}"
    dest = out / "preds" / f"{name}.csv.gz"
    if dest.exists():
        log(f"{name}: done already, skipped")
        return
    t0 = time.time()
    pl.seed_everything(seed, workers=True)
    train, val, test = datasets(df, plan, model)
    log(f"{name}: samples train {len(train):,} | early stopping {len(val):,} | predict {len(test):,}")
    gpu = torch.cuda.is_available()
    nw = 2 if gpu else 0
    tl = train.to_dataloader(train=True, batch_size=BATCH, num_workers=nw, pin_memory=gpu)
    vl = val.to_dataloader(train=False, batch_size=BATCH * 2, num_workers=nw, pin_memory=gpu)
    net = build_model(model, train)
    ck_dir = out / "ckpt" / name
    ck = ModelCheckpoint(dirpath=str(ck_dir), monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(max_epochs=2 if smoke else MAX_EPOCHS, accelerator="auto", devices=1, gradient_clip_val=0.1 if model.startswith("tft") else 1.0,
                         callbacks=[EarlyStopping(monitor="val_loss", patience=PATIENCE, min_delta=1e-4), ck],
                         logger=False, enable_progress_bar=False, enable_model_summary=False, deterministic=False,
                         limit_train_batches=2 if smoke else 1.0, limit_val_batches=2 if smoke else 1.0)
    trainer.fit(net, train_dataloaders=tl, val_dataloaders=vl)
    if ck.best_model_path:
        state = torch.load(ck.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
        net.load_state_dict(state)
    if gpu:
        net = net.cuda()
    pred = probabilities(net, test, model)
    keep = df[["Stock", "time_idx", "Date", "Session_Idx"]]
    pred = pred.merge(keep, on=["Stock", "time_idx"], how="left").drop(columns="time_idx")
    pred.insert(0, "Model", model)
    pred.insert(1, "Run", plan["name"])
    pred.insert(2, "Seed", seed)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    pred.to_csv(dest, index=False, compression="gzip")
    info = dict(model=model, run=plan["name"], seed=seed, epochs=int(trainer.current_epoch),
                best_val_loss=float(ck.best_model_score) if ck.best_model_score is not None else None,
                rows=len(pred), minutes=round((time.time() - t0) / 60, 1), gpu=gpu)
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")
    shutil.rmtree(ck_dir, ignore_errors=True)
    log(f"{name}: best val_loss {info['best_val_loss']}, {info['epochs']} epochs, {info['minutes']} min -> {dest.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=pf.OUT_NAME)
    ap.add_argument("--out", default="paper_tft_out")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--runs", nargs="+", default=["split"], help="split, wf, or wf_<date>")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--smoke", action="store_true", help="15 stocks, 2 batches, 2 epochs: code check only")
    a = ap.parse_args()
    out = Path(a.out if not a.smoke else a.out + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.data, max_stocks=15 if a.smoke else None)
    all_plans = plans(df)
    want = [p for p in all_plans if p["name"] in a.runs or ("wf" in a.runs and p["name"].startswith("wf_"))]
    log(f"{len(df):,} labelled rows, {df['Stock'].nunique()} stocks; runs: {[p['name'] for p in want]}; "
        f"models: {a.models}; seeds: {a.seeds}")
    for p in want:
        for seed in a.seeds:
            for m in a.models:
                run_one(df, p, m, seed, out, smoke=a.smoke)
    log("all requested runs finished")


if __name__ == "__main__":
    main()

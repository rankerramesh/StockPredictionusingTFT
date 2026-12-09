"""
Central configuration for the ShortTermTFT pipeline (v5).

All artifact paths resolve relative to a single DATA_DIR, so the same code runs
locally (Windows) and on Colab (e.g. DATA_DIR=/content/drive/MyDrive/ShortTermTFT_v5).
Override any value with an environment variable, or with CLI flags on run_pipeline.py.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def _env(name, default):
    return os.environ.get(name, default)


@dataclass
class PipelineConfig:
    data_dir: Path = field(default_factory=lambda: Path(_env("TFT_DATA_DIR", PROJECT_DIR)))

    # Artifacts (relative to data_dir unless absolute)
    raw_csv_name: str = _env("TFT_RAW_CSV", "transactions.csv")
    holidays_csv_name: str = _env("TFT_HOLIDAYS_CSV", "nepse_holidays.csv")   # optional
    # optional: NEPSE daily prices with per_change; its implied official previous close reveals bonus / right
    # adjustments of any size (columns Stock, published_date, close, per_change)
    prev_close_csv_name: str = _env("TFT_PREV_CLOSE_CSV", "../TFT/nepse_all_companies.csv")
    features_csv_name: str = _env("TFT_FEATURES_CSV", "tft_features_v5.csv")
    dataset_params_name: str = _env("TFT_DATASET_PARAMS", "tft_v5_params.pkl")
    model_ckpt_name: str = _env("TFT_MODEL_CKPT", "tft_v5.ckpt")
    checkpoint_dir_name: str = _env("TFT_CHECKPOINT_DIR", "checkpoints_v5")
    predictions_dir_name: str = _env("TFT_PREDICTIONS_DIR", "predictions_v5")
    thresholds_name: str = _env("TFT_THRESHOLDS", "signal_thresholds_v5.json")
    scans_dir_name: str = _env("TFT_SCANS_DIR", "scans")
    logs_dir_name: str = _env("TFT_LOGS_DIR", "logs")

    # Walk-forward folds. Each date starts an out-of-sample test period that runs to the next
    # date (the last one runs to the latest labelled session). For each fold a separate model is
    # trained only on data before it, so every prediction in the backtest is out-of-sample.
    # Half-year folds because stale models were the main cause of bad years in the research
    # (yearly retraining: 50% hit in FY2021/22; quarterly: 63%). Retrain production every 3-6 months.
    fold_starts: str = _env("TFT_FOLD_STARTS", "2024-07-16,2025-01-15,2025-07-17,2026-01-15,2026-07-17")
    val_sessions: int = int(_env("TFT_VAL_SESSIONS", "90"))   # early-stopping window before each test period

    # TFT
    encoder_length: int = int(_env("TFT_ENCODER_LENGTH", "40"))
    min_encoder_length: int = int(_env("TFT_MIN_ENCODER_LENGTH", "20"))
    batch_size: int = int(_env("TFT_BATCH_SIZE", "512"))
    max_epochs: int = int(_env("TFT_EPOCHS", "25"))
    patience: int = int(_env("TFT_PATIENCE", "4"))
    hidden_size: int = int(_env("TFT_HIDDEN", "48"))
    attention_heads: int = int(_env("TFT_HEADS", "4"))
    hidden_continuous_size: int = int(_env("TFT_HIDDEN_CONT", "24"))
    dropout: float = float(_env("TFT_DROPOUT", "0.3"))
    learning_rate: float = float(_env("TFT_LR", "0.001"))
    num_workers: int = int(_env("TFT_NUM_WORKERS", "2"))
    seed: int = 42

    # Signals (buy side only). Cut-offs = the Buy_Score reached by only the top X% of all
    # out-of-sample stock-sessions. rel_min_pct additionally requires the stock to rank in the
    # upper part of that day's stocks on the relative-strength head.
    strong_buy_coverage: float = float(_env("TFT_SB_COVERAGE", "0.02"))
    buy_coverage: float = float(_env("TFT_B_COVERAGE", "0.05"))
    rel_min_pct: float = float(_env("TFT_REL_MIN_PCT", "0.5"))
    watchlist_n: int = int(_env("TFT_WATCHLIST_N", "5"))

    # Portfolio backtest (costs: check the current rates with your broker)
    bt_capital: float = float(_env("TFT_BT_CAPITAL", "1000000"))
    bt_max_positions: int = int(_env("TFT_BT_MAX_POSITIONS", "5"))
    bt_sebon_fee: float = float(_env("TFT_BT_SEBON", "0.00015"))       # per side
    bt_dp_charge: float = float(_env("TFT_BT_DP", "25"))               # Rs per sale
    bt_cgt_rate: float = float(_env("TFT_BT_CGT", "0.075"))            # short-term capital gains tax on profit
    bt_max_buy_gap: float = float(_env("TFT_BT_MAX_GAP", "0.09"))      # skip buys that open this far up (circuit)

    def _resolve(self, name):
        p = Path(name)
        return p if p.is_absolute() else self.data_dir / p

    raw_csv = property(lambda s: s._resolve(s.raw_csv_name))
    holidays_csv = property(lambda s: s._resolve(s.holidays_csv_name))
    prev_close_csv = property(lambda s: s._resolve(s.prev_close_csv_name))
    features_csv = property(lambda s: s._resolve(s.features_csv_name))
    dataset_params = property(lambda s: s._resolve(s.dataset_params_name))
    model_ckpt = property(lambda s: s._resolve(s.model_ckpt_name))
    checkpoint_dir = property(lambda s: s._resolve(s.checkpoint_dir_name))
    predictions_dir = property(lambda s: s._resolve(s.predictions_dir_name))
    thresholds = property(lambda s: s._resolve(s.thresholds_name))
    scans_dir = property(lambda s: s._resolve(s.scans_dir_name))
    logs_dir = property(lambda s: s._resolve(s.logs_dir_name))
    oos_predictions = property(lambda s: s.predictions_dir / "oos_predictions.csv")

    def fold_start_dates(self):
        return [d.strip() for d in self.fold_starts.split(",") if d.strip()]

    def summary(self):
        keys = ["raw_csv", "features_csv", "dataset_params", "model_ckpt", "predictions_dir",
                "thresholds", "scans_dir"]
        out = {"data_dir": str(self.data_dir), "fold_starts": self.fold_starts}
        out.update({k: str(getattr(self, k)) for k in keys})
        return out


def brokerage_rate(amount):
    """NEPSE broker commission slab for one side of a trade of `amount` rupees."""
    if amount <= 50_000:
        return 0.0036
    if amount <= 500_000:
        return 0.0033
    if amount <= 2_000_000:
        return 0.0031
    if amount <= 10_000_000:
        return 0.0027
    return 0.0024

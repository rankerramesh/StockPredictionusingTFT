# Temporal Fusion Transformers for Short-Term Trade Selection on NEPSE

This repository holds the code of the paper **"Temporal Fusion Transformers for Short-Term Trade Selection on the
Nepal Stock Exchange: A Leak-Checked Comparison with LSTM and Transformer Models"** (R. Kharbuja, Bhaktapur Multiple
Campus, Tribhuvan University).

The paper compares four models on the same samples: an **LSTM**, a **Transformer**, a **TFT with MACD** and a
**TFT with PPO**. A trade is bought at the next open and wins if it gains **+8% before −5% within 20 sessions**
(sale allowed from T+2), after a 0.7% cost and 7.5% capital-gains tax. The models are tested in two ways: trained
once (test July 2024 – October 2026) and retrained every half year (six folds from January 2024).

Main findings:
1. The best model depends on the test design: trained once, the TFTs rank stocks best; retrained every half year,
   the LSTM ranks best.
2. PPO does not help the TFT: it ties MACD when trained once and loses to it with retraining.
3. Good ranking does not ensure profit: no trading gain is significant when each trading day counts once.

## What is in this repository

| Step | File | Output |
|---|---|---|
| Inputs, labels, look-ahead audit | `paper_features.py` (input lists in `paper_feature_lists.py`; uses `short_term_data_prep.py`, `nepse_calendar.py`, `pipeline_config.py`) | `tft_features_v6.csv.gz`, `paper_stats/feature_audit_v6.csv` |
| Check of the input sets (random forest) | `paper_feature_check.py` | `paper_stats/tables/tF1_feature_set_check.csv` |
| Training of the four models | `paper_tft_train.py`, run on Kaggle with `colab_upload/NEPSE_TFT_paper/paper_tft_kaggle.ipynb` | `paper_tft_out/preds/*.csv.gz`, `paper_tft_out/runs.jsonl` |
| Validation and testing (all result tables) | `paper_tft_stats.py` (uses `paper_stats.py`, `paper_revision.py`, `rf_breakout.py`, `baseline_gbm.py`, `short_term_train_tft.py` for shared trade, cost and portfolio functions) | `paper_stats/tft/tables/*.csv` |

Only the source code is included. The data, the trained models, the prediction files and the results are not
included; the steps below rebuild them.

## How to reproduce the results

**Software.** Python 3.12 with `pip install -r requirements.txt`. We used PyTorch 2.11, Lightning 2.6.0 and
PyTorch Forecasting 1.8.0 on one NVIDIA Tesla T4 GPU (Kaggle).

**1. Get the price data.** The prices come from [stocknepals.com](https://stocknepals.com), which republishes the
daily trading data of NEPSE (we downloaded them on 7 December 2026). Two files are needed:
- `transactions.csv` in the repository folder: the raw daily export, with the columns
  `Stock, Sector, Date, Open, High, Close, Low, Volume`;
- NEPSE's official daily file, with the columns `Stock, published_date, open, high, low, close, per_change,
  traded_quantity`. By default it is read from `../TFT/nepse_all_companies.csv`; set the environment variable
  `TFT_PREV_CLOSE_CSV` to use another path.

**2. Build the inputs and run the look-ahead audit.**
```
python paper_features.py --audit
```
This adjusts all prices for bonus and right shares, builds the inputs and both labels, and writes
`tft_features_v6.csv.gz`. The audit rebuilds everything from data cut at 30 June 2023 and checks that no earlier
value changes.

**3. Train the models (GPU).** On Kaggle: upload `paper_tft_train.py`, `paper_feature_lists.py` and
`tft_features_v6.csv.gz` as a Kaggle Dataset, import `colab_upload/NEPSE_TFT_paper/paper_tft_kaggle.ipynb`, switch on
the GPU and the Internet, set `STAGE` in the first cell and use *Save & Run All (Commit)*. Each stage writes
`tft_paper_results_stage<N>.zip`; unzip each into `paper_tft_out/` and **append** its `runs.jsonl` (do not overwrite).

| Stage | What | Trainings |
|---|---|---|
| 1 | single split, seed 0 | 4 |
| 2 | walk-forward folds January 2024, July 2024, January 2025 | 12 |
| 3 | walk-forward folds July 2025, January 2026, July 2026 | 12 |
| 4 | single split, seeds 1 and 2 | 8 |
| 5–9 | smaller parts of stages 3 and 4, for when time or GPU quota is short | |

The same runs can be started directly, for example
`python paper_tft_train.py --runs split --seeds 0 1 2` and `python paper_tft_train.py --runs wf --seeds 0`.
All model settings are fixed in `paper_tft_train.py` (`HP`).

**4. Validate and test.**
```
python paper_tft_stats.py
```
This computes all result tables of the paper (classification, ranking, trading, walk-forward) in
`paper_stats/tft/tables/`.

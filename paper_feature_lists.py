"""
Input lists of the TFT paper (feature set v6). Kept separate from paper_features.py so the Colab training script
needs no data-prep code. See paper_features.py for how each input is built and why.
"""
OUT_NAME = "tft_features_v6.csv.gz"

STATIC_CATS = ["Sector"]
KNOWN_CATS = ["Sched_Week_Position", "BS_Month", "Fiscal_Quarter", "Week_Regime"]
KNOWN_REALS = ["Sched_Gap_Prev_Days", "Sched_Gap_Next_Days", "Sched_Is_Week_Last", "BS_Month_Sin", "BS_Month_Cos",
               "Days_To_FQ_End", "Days_Since_FQ_End"]
UNKNOWN_CATS = ["Vol_Regime", "Trend_Regime", "Liquidity_Tier"]
BASE_REALS = [
    # returns
    "Log_Return", "Gap_Return", "Intraday_Return", "ROC_3", "ROC_5", "ROC_10", "ROC_20", "ROC_60",
    # bounded oscillators
    "RSI_3", "RSI_14", "MFI_14", "CMF",
    # volatility (ranks where the level drifts)
    "R_NATR", "R_RVol_10", "RVol_Ratio_10_60", "BB_Width_Rank_120", "Range_Compression",
    # candle shape
    "Body_Ratio", "Upper_Shadow_Ratio", "Lower_Shadow_Ratio", "Close_Location", "NR7",
    # range position, streaks, circuits
    "Dist_High_20", "Dist_High_60", "R_Dist_High_60", "R_Dist_High_250", "R_DD_Close_20", "Log_Dist_Low_60",
    "Log_Up_From_Low_10", "At_Low_20", "New_High_20", "New_Highs_5", "Down_Streak", "Up_Streak",
    "Upper_Circuit", "Lower_Circuit", "Upper_Circuits_10", "Max_Ret_10",
    # volume and liquidity
    "Log_Volume_Spike", "Volume_DryUp", "Volume_Ratio_5_60", "Up_Vol_Share_10", "Down_Vol_Share_5",
    "Turnover_Ratio_5_20", "R_Log_Turnover", "R_Amihud_20", "Log_Sessions_Since_Prev_Trade",
    # cross-sectional ranks and relative strength
    "R_ROC_5", "R_ROC_20", "R_ROC_60", "R_Volume_Spike", "R_RSI_14", "R_Volume_Ratio_5_60", "R_ROC_20_In_Sector",
    "Rel_Strength", "Rel_Sector_Strength", "Rel_Sector_Strength_5",
    # sector
    "Sector_Return", "Sector_Ret_5", "Sector_Ret_20", "Sector_Breadth_5", "Sector_Turnover_Share",
    "Sector_Turnover_Rotation", "Sector_Rank_5", "Sector_Rank_20",
    # the stock's own record on this trade (closed trades only)
    "R_Past_Hit_Rate",
    # levels of the five inputs whose yearly median drifts (their daily ranks are above); kept because they improved
    # the validation log-loss of the input check (0.9119 -> 0.9038), the criterion used for every choice
    "NATR", "RVol_10", "Log_Turnover", "Amihud_20", "Dist_High_250",
]
LEVEL_REALS = ["NATR", "RVol_10", "Log_Turnover", "Amihud_20", "Dist_High_250"]
MACD_BLOCK = ["MACD_Line", "MACD_Hist", "MACD_Hist_Slope"]
PPO_BLOCK = ["PPO_Line", "PPO_Hist", "PPO_Hist_Slope"]
TARGET, REL_TARGET = "Label", "Rel_Label"
EVAL_COLS = ["Trade_Ret", "Net_Ret", "Exit_Offset", "Volume_Spike", "Raw_Close"]   # + Log_Turnover (an input)

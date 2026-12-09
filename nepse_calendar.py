"""
NEPSE trading-session calendar.

Everything here is expressed in *trading sessions*, never calendar weekdays, because
the NEPSE trading week has changed over time (Sun–Thu for most of history, Mon–Fri in
parts of 2022 and from 2026 Q2). Key idea: a Sunday-anchored week (Sun..Sat) contains
the trading week under BOTH regimes, so "1st / 2nd / 3rd session of the week" can be
counted inside Sun..Sat weeks without knowing which regime is active.

Also provides Nepali (Bikram Sambat) month / fiscal-quarter features. NEPSE seasonality
(quarterly results, fiscal year end in mid-July, Dashain/Tihar) follows the BS calendar.
BS month boundaries use a fixed approximation (accurate to ±1–2 days), which is plenty
for seasonal features and needs no extra dependency.

All features produced here are deterministic given the session calendar, so they are
valid TFT "known future" inputs.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Approximate Gregorian (month, day) on which each BS month starts. Index 0 = Baisakh.
_BS_MONTH_STARTS = [
    (4, 14),   # 1  Baisakh
    (5, 15),   # 2  Jestha
    (6, 15),   # 3  Asar      (fiscal year ends at end of Asar)
    (7, 17),   # 4  Shrawan   (fiscal year starts)
    (8, 17),   # 5  Bhadra
    (9, 17),   # 6  Asoj      (FQ1 ends at end of Asoj)
    (10, 18),  # 7  Kartik
    (11, 17),  # 8  Mangsir
    (12, 16),  # 9  Poush     (FQ2 ends at end of Poush)
    (1, 15),   # 10 Magh
    (2, 13),   # 11 Falgun
    (3, 15),   # 12 Chaitra   (FQ3 ends at end of Chaitra)
]
BS_MONTH_NAMES = ["Baisakh", "Jestha", "Asar", "Shrawan", "Bhadra", "Asoj",
                  "Kartik", "Mangsir", "Poush", "Magh", "Falgun", "Chaitra"]


def bs_month(dates):
    """Approximate BS month number (1=Baisakh .. 12=Chaitra) for each date."""
    dates = pd.DatetimeIndex(dates)
    m, d = dates.month.values, dates.day.values
    out = np.empty(len(dates), dtype=np.int16)
    # BS month k starts on _BS_MONTH_STARTS[k]; Gregorian month g mostly maps to the BS
    # month that started in the middle of g (or the previous one if before that day).
    start_day_by_greg_month = {gm: (k, gd) for k, (gm, gd) in enumerate(_BS_MONTH_STARTS)}
    for gm in range(1, 13):
        k, gd = start_day_by_greg_month[gm]
        mask = m == gm
        out[mask & (d >= gd)] = k + 1
        out[mask & (d < gd)] = ((k - 1) % 12) + 1
    return out


def fiscal_quarter(bs_m):
    """Nepal fiscal quarter: FQ1 Shrawan–Asoj, FQ2 Kartik–Poush, FQ3 Magh–Chaitra, FQ4 Baisakh–Asar."""
    bs_m = np.asarray(bs_m)
    # Shift so Shrawan (4) -> 0
    fiscal_month0 = (bs_m - 4) % 12
    return (fiscal_month0 // 3 + 1).astype(np.int16)


def _fq_end_dates(year_from, year_to):
    """Approximate calendar end dates of fiscal quarters (day before next quarter starts)."""
    ends = []
    for y in range(year_from - 1, year_to + 2):
        for (gm, gd) in [(10, 18), (1, 15), (4, 14), (7, 17)]:  # Kartik, Magh, Baisakh, Shrawan starts
            ends.append(pd.Timestamp(y, gm, gd) - pd.Timedelta(days=1))
    return pd.DatetimeIndex(sorted(set(ends)))


def calendar_features(session_dates, next_session_after_last=None):
    """
    Build per-session known-future features.

    session_dates: sorted unique trading dates (market sessions).
    next_session_after_last: optional date of the session after the last one (for Gap_Next
        on the final row); if None it is inferred from the weekly pattern.

    Returns DataFrame indexed by Date with:
        Session_Idx         global session counter (0..N-1)
        Week_Position       1 = first session of the trading week, 2 = second, ...
        Is_Week_Last        1 if the next session falls in a later week
        Gap_Prev_Days       calendar days since previous session (holiday / weekend length)
        Gap_Next_Days       calendar days until next session
        BS_Month            1..12 (Baisakh..Chaitra)
        Fiscal_Quarter      1..4
        BS_Month_Sin/Cos    cyclic encoding of BS_Month
        Days_To_FQ_End      calendar days until current fiscal quarter ends
        Days_Since_FQ_End   calendar days since previous fiscal quarter ended (results season)
    """
    dates = pd.DatetimeIndex(pd.to_datetime(session_dates)).sort_values().unique()
    cal = pd.DataFrame(index=dates)
    cal.index.name = "Date"
    cal["Session_Idx"] = np.arange(len(dates), dtype=np.int64)

    # Sunday-anchored week id: (dayofweek Mon=0..Sun=6) -> days since last Sunday
    days_since_sunday = (dates.dayofweek + 1) % 7
    week_start = dates - pd.to_timedelta(days_since_sunday, unit="D")
    cal["Week_Start"] = week_start
    cal["Week_Position"] = cal.groupby("Week_Start").cumcount().astype(np.int16) + 1

    gaps = np.diff(dates.values).astype("timedelta64[D]").astype(np.int64)
    cal["Gap_Prev_Days"] = np.concatenate([[1], gaps]).astype(np.float32)

    if next_session_after_last is None:
        nxt = next_sessions(dates, 1)[0]
    else:
        nxt = pd.Timestamp(next_session_after_last)
    gap_last = (nxt - dates[-1]).days
    cal["Gap_Next_Days"] = np.concatenate([gaps, [gap_last]]).astype(np.float32)

    next_week_start = np.concatenate([week_start.values[1:], [(nxt - pd.Timedelta(days=(nxt.dayofweek + 1) % 7)).to_datetime64()]])
    cal["Is_Week_Last"] = (next_week_start != week_start.values).astype(np.int8)

    bsm = bs_month(dates)
    cal["BS_Month"] = bsm
    cal["Fiscal_Quarter"] = fiscal_quarter(bsm)
    cal["BS_Month_Sin"] = np.sin(2 * np.pi * (bsm - 1) / 12).astype(np.float32)
    cal["BS_Month_Cos"] = np.cos(2 * np.pi * (bsm - 1) / 12).astype(np.float32)

    fq_ends = _fq_end_dates(dates.min().year, dates.max().year)
    pos = np.searchsorted(fq_ends.values, dates.values, side="left")
    cal["Days_To_FQ_End"] = (fq_ends.values[pos] - dates.values).astype("timedelta64[D]").astype(np.float32)
    prev_end = fq_ends.values[np.maximum(pos - 1, 0)]
    cal["Days_Since_FQ_End"] = (dates.values - prev_end).astype("timedelta64[D]").astype(np.float32)

    return cal.drop(columns=["Week_Start"])


def active_weekdays(session_dates, lookback=20):
    """Weekdays (Mon=0..Sun=6) the market traded on during the last `lookback` sessions."""
    recent = pd.DatetimeIndex(session_dates)[-lookback:]
    return sorted(set(recent.dayofweek))


def load_holidays(path):
    """Optional holiday list: CSV with a 'Date' column (announced NEPSE closures)."""
    if not path or not Path(path).exists():
        return set()
    h = pd.read_csv(path)
    return set(pd.to_datetime(h["Date"]).dt.normalize())


def next_sessions(session_dates, n, holidays=None):
    """
    Project the next `n` trading sessions after the last date, using the CURRENT weekly
    pattern (inferred from recent sessions) and an optional holiday set.
    """
    session_dates = pd.DatetimeIndex(session_dates)
    weekdays = set(active_weekdays(session_dates))
    holidays = holidays or set()
    out, d = [], session_dates[-1]
    while len(out) < n:
        d = d + pd.Timedelta(days=1)
        if d.dayofweek in weekdays and d.normalize() not in holidays:
            out.append(d)
    return pd.DatetimeIndex(out)


def extended_calendar(session_dates, n_future, holidays=None):
    """Calendar features for historical sessions plus `n_future` projected sessions."""
    session_dates = pd.DatetimeIndex(pd.to_datetime(session_dates)).sort_values().unique()
    future = next_sessions(session_dates, n_future + 1, holidays)
    all_dates = session_dates.append(future[:-1])
    cal = calendar_features(all_dates, next_session_after_last=future[-1])
    cal["Is_Future"] = cal.index > session_dates[-1]
    return cal

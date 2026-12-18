"""Cleaning + feature engineering for the freight-rate model."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
HINGE = 1.15          # market-index level above which rates start to rise (chosen by CV)
CLIP_LOG_RESID = 0.5  # |log residual| above this is treated as a corrupted label


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning that uses no labels (safe for train and validation)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    # ~0.6% of weights have a flipped sign (true range is 5k-47.5k lb) -> abs()
    out["weight_raw_negative"] = out["weight"] < 0
    out["weight"] = out["weight"].abs()
    # ~0.6% of weights missing -> equipment-agnostic median (weight has tiny effect)
    out["weight_missing"] = out["weight"].isna()
    out["weight"] = out["weight"].fillna(WEIGHT_MEDIAN)
    return out


WEIGHT_MEDIAN = 31_500.0  # train median of |weight|; fixed so train/val/December agree


def daily_market_series(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Daily market index (mean of that day's loads) from every file that has it.

    market_index is a date-level signal plus ~0.025 row noise, ~0.7% of rows are
    missing it. We pool the *features* (never labels) of train+validation so the
    December dates, which only exist in validation.csv, get a value as well.
    Returns columns: mi_daily, mi_trend (7-day centred mean), mi_week (daily - trend).
    """
    pooled = pd.concat([f[["date", "market_index"]] for f in frames])
    daily = pooled.groupby("date")["market_index"].mean().sort_index()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max())).interpolate()
    trend = daily.rolling(7, center=True, min_periods=4).mean()
    return pd.DataFrame({"mi_daily": daily, "mi_trend": trend, "mi_week": daily - trend})


def add_market(df: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in market.columns:
        out[c] = out["date"].map(market[c])
    return out


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Linear (ridge) design: equipment x cubic(log distance), weight, quote signal, market."""
    x = pd.DataFrame(index=df.index)
    ld = np.log(df["distance"])
    for e in EQUIPMENT:
        m = (df["equipment"] == e).astype(float)
        x[e] = m
        for k, p in enumerate([ld, ld**2, ld**3]):
            x[f"{e}_ld{k+1}"] = m * p
    x["weight"] = df["weight"] / 1e4
    x["qs"] = df["quote_signal"]
    x["qs_sq"] = (df["quote_signal"] - 2.0) ** 2
    x["mi_week"] = df["mi_week"]
    x["mi_hinge"] = np.maximum(df["mi_trend"] - HINGE, 0.0)
    return x


GBM_COLS = ["equip_code", "distance", "weight", "quote_signal", "mi_week"]


def gbm_matrix(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["distance", "weight", "quote_signal", "mi_week"]].copy()
    x.insert(0, "equip_code", df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)}))
    return x[GBM_COLS]

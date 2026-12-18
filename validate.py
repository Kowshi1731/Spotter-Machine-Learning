"""Time-based (rolling-origin) validation. Random K-fold is NOT used: the final test is
the *future* (Nov-Dec 2025), and market_index/seasonality drift, so random splits leak."""
from __future__ import annotations

import numpy as np
import pandas as pd

FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    ape = np.abs(p - y) / y
    return {"MAE": np.abs(p - y).mean(), "RMSE": np.sqrt(((p - y) ** 2).mean()),
            "MAPE": ape.mean(), "MedAPE": np.median(ape), "Bias_log": np.median(np.log(y / p))}


def rolling_origin(df: pd.DataFrame, make_model, name: str, outlier_cut: float = 0.5) -> pd.DataFrame:
    rows = []
    for i, (start, end) in enumerate(FOLDS, 1):
        tr, te = df[df["date"] < start], df[(df["date"] >= start) & (df["date"] < end)]
        p = make_model().fit(tr).predict(te)
        y = te["posted_rate"].to_numpy()
        ok = np.abs(np.log(y / p)) < outlier_cut  # evaluation on rows whose label is not corrupted
        rows.append({"model": name, "fold": i, "train_rows": len(tr), "test_rows": len(te),
                     "test_window": f"{start} to {end}", **metrics(y, p),
                     "MAPE_excl_outliers": metrics(y[ok], p[ok])["MAPE"]})
    return pd.DataFrame(rows)

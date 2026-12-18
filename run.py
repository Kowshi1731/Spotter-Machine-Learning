"""End-to-end: validate, train, predict validation + December, write outputs.

    python run.py            # then: python score.py --predictions validation_predictions.csv \
                             #         --december-predictions data/december_chart_inputs.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.features import add_market, clean, daily_market_series
from freight_rate.model import FreightRateModel
from freight_rate.validate import rolling_origin

D = Path("data")
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)


def main() -> None:
    train_raw = pd.read_csv(D / "train_test.csv", parse_dates=["date"])
    val_raw = pd.read_csv(D / "validation.csv", parse_dates=["date"])
    market = daily_market_series([train_raw, val_raw])
    train = add_market(clean(train_raw), market)
    val = add_market(clean(val_raw), market)

    # ---- 1. time-based validation of candidate models --------------------------------
    cands = {
        "ridge (no market features)": lambda: _NoMarket(),
        "ridge + market": lambda: FreightRateModel(use_gbm=False),
        "ridge + market + GBM (final)": lambda: FreightRateModel(use_gbm=True),
    }
    res = pd.concat([rolling_origin(train, mk, n) for n, mk in cands.items()])
    res.to_csv(OUT / "cv_results.csv", index=False)
    summary = res.groupby("model")[["MAE", "RMSE", "MAPE", "MedAPE", "MAPE_excl_outliers"]].mean().round(4)
    print(summary.to_string())
    summary.to_csv(OUT / "cv_summary.csv")

    # ---- 2. final fit on all labelled data, predict validation ------------------------
    model = FreightRateModel().fit(train)
    print(f"dropped {model.n_dropped_} corrupted-label rows ({model.n_dropped_/len(train):.2%})")
    pred = pd.DataFrame({"load_id": val_raw["load_id"], "predicted_rate": model.predict(val).round(2)})
    tmpl = pd.read_csv(D / "validation_predictions_template.csv")
    assert list(tmpl["load_id"]) == list(pred["load_id"]) or set(tmpl["load_id"]) == set(pred["load_id"])
    pred = tmpl[["load_id"]].merge(pred, on="load_id", how="left")
    pred.to_csv("validation_predictions.csv", index=False)

    # ---- 3. fixed December chart: only the date changes --------------------------------
    dec = pd.read_csv(D / "december_chart_inputs.csv", parse_dates=["date"])
    x = add_market(clean(dec), market)
    x["quote_signal"] = float(train["quote_signal"].median())  # neutral: not provided for the chart
    dec["predicted_rate"] = model.predict(x).round(2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(OUT / "december_predictions.csv", index=False)
    dec.to_csv("december_chart_inputs_filled.csv", index=False)
    json.dump({"rows_dropped": model.n_dropped_}, open(OUT / "run_info.json", "w"))
    print(dec[["date", "predicted_rate"]].describe())


class _NoMarket(FreightRateModel):
    """Ablation: same model but market features zeroed out."""
    def __init__(self):
        super().__init__(use_gbm=False)

    def _strip(self, df):
        df = df.copy(); df["mi_week"] = 0.0; df["mi_trend"] = 0.0; return df

    def fit(self, df): return super().fit(self._strip(df))
    def predict(self, df): return super().predict(self._strip(df))


if __name__ == "__main__":
    main()

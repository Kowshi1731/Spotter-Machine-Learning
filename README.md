# Freight Rate Prediction – Spotter assessment

Predicts `posted_rate` for a load. Final test is the *future* (Nov–Dec 2025), so everything is validated with time-based splits.

## Run
```bash
python -m pip install -r requirements.txt
python run.py                      # validation CV, final fit, writes predictions
python score.py --predictions validation_predictions.csv \
                --december-predictions december_chart_inputs_filled.csv
```
Outputs: `validation_predictions.csv`, `december_chart_inputs_filled.csv`, `outputs/cv_results.csv`, `outputs/cv_summary.csv`, `scorer_results/candidate_december.png`.

## Layout
- `freight_rate/features.py` – cleaning, daily market series, design matrices
- `freight_rate/model.py` – ridge (log-linear) + shallow GBM on residuals, corrupted-label removal
- `freight_rate/validate.py` – rolling-origin validation
- `run.py` – end to end

## Approach (short)
- **Data issues:** ~0.6% negative weights (sign flip → `abs`), ~0.6% missing weight (median), ~0.8% missing `market_index` (replaced by the date-level signal), and **~1.4% corrupted labels** (rate ×/÷ ≈5.5, unrelated to any feature → removed from training only).
- **Target:** `log(posted_rate)`; rate ≈ cubic in log-distance per equipment (R² ≈ 0.94 from distance/equipment alone).
- **Market index:** a daily signal with a weekly cycle and a seasonal level. Raw linear use extrapolated badly into low-index months, so it enters as the weekly component plus a hinge above 1.15 (chosen by CV).
- **Validation:** 3 rolling-origin folds, each training on the past and testing on the next 2 months (May–Jun, Jul–Aug, Sep–Oct). No random K-fold (leaks time).
- **December chart:** only the date varies; `market_index` features for December dates come from the *features* of `validation.csv` (no labels); `quote_signal` is set to the training median.

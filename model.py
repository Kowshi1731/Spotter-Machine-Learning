"""Two-stage model: log-linear ridge (structure) + shallow GBM on its residuals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .features import CLIP_LOG_RESID, design_matrix, gbm_matrix


class FreightRateModel:
    def __init__(self, alpha: float = 1.0, use_gbm: bool = True, clip: float | None = CLIP_LOG_RESID):
        self.alpha, self.use_gbm, self.clip = alpha, use_gbm, clip

    def _fit_ridge(self, x: pd.DataFrame, y: pd.Series):
        self.mu_, self.sd_ = x.mean(), x.std() + 1e-9
        self.ridge_ = Ridge(alpha=self.alpha).fit((x - self.mu_) / self.sd_, y)

    def fit(self, df: pd.DataFrame) -> "FreightRateModel":
        y = np.log(df["posted_rate"])
        x = design_matrix(df)
        self._fit_ridge(x, y)
        if self.clip is not None:
            # Pass 1 finds corrupted labels (~1.4% of rows are x or / ~5.5); pass 2 refits without them.
            keep = (y - self.ridge_.predict((x - self.mu_) / self.sd_)).abs() < self.clip
            self.n_dropped_ = int((~keep).sum())
            df, x, y = df[keep], x[keep], y[keep]
            self._fit_ridge(x, y)
        if self.use_gbm:
            resid = y - self.ridge_.predict((x - self.mu_) / self.sd_)
            self.gbm_ = HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                min_samples_leaf=100, l2_regularization=5.0, random_state=0,
            ).fit(gbm_matrix(df), resid)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        p = self.ridge_.predict((design_matrix(df) - self.mu_) / self.sd_)
        if self.use_gbm:
            p = p + self.gbm_.predict(gbm_matrix(df))
        return np.exp(p)

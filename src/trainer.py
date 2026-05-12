"""
LightGBM 学習ユーティリティ — BTC日次予測用
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import lightgbm as lgb
import pandas as pd

from src.features import FEATURE_COLS

TARGET_COL = "y"

DEFAULT_PARAMS: dict = {
    "objective": "binary",
    "metric": "binary_logloss",
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "random_state": 42,
    "verbosity": -1,
}


@dataclass
class TrainResult:
    model: lgb.LGBMClassifier
    best_iteration: int
    val_logloss: float
    feature_importance: pd.DataFrame  # columns: feature, importance (降順ソート済み)


def train_lgbm(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    params: Optional[dict] = None,
    early_stopping_rounds: int = 50,
) -> TrainResult:
    """LightGBM で二値分類（翌日上昇/下落）を学習する。

    Parameters
    ----------
    train_df              : 学習データ（feature_cols + y カラム含む）
    valid_df              : 検証データ（early stopping に使用）
    feature_cols          : 使用する特徴量カラム名のリスト
    params                : LightGBM パラメータ（None なら DEFAULT_PARAMS を使用）
    early_stopping_rounds : early stopping の待機 round 数
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET_COL].values
    X_valid = valid_df[feature_cols].values
    y_valid = valid_df[TARGET_COL].values

    model = lgb.LGBMClassifier(**p)
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )

    best_iter = model.best_iteration_
    val_logloss = model.best_score_["valid_0"]["binary_logloss"]

    fi = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return TrainResult(
        model=model,
        best_iteration=best_iter,
        val_logloss=val_logloss,
        feature_importance=fi,
    )

"""
時系列 split ユーティリティ — BTC日次予測用

2種類の split を提供する。
  fixed_split        : 固定期間 (train / valid / test) に分割
  expanding_window_cv: 拡大窓 CV (TimeSeriesSplit ベース)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

# ── 固定 split の境界日 ───────────────────────────────────────────────────────
_VALID_START = "2024-01-01"
_TEST_START = "2025-01-01"


@dataclass(frozen=True)
class FixedSplit:
    train: pd.DataFrame  # 2020-01 〜 2023-12
    valid: pd.DataFrame  # 2024-01 〜 2024-12
    test: pd.DataFrame   # 2025-01 〜 現在


def fixed_split(df: pd.DataFrame) -> FixedSplit:
    """日付で train / valid / test に分割する。

    境界:
      train : date < 2024-01-01
      valid : 2024-01-01 <= date < 2025-01-01
      test  : date >= 2025-01-01
    """
    train = df[df["date"] < _VALID_START].copy()
    valid = df[(df["date"] >= _VALID_START) & (df["date"] < _TEST_START)].copy()
    test = df[df["date"] >= _TEST_START].copy()
    return FixedSplit(train=train, valid=valid, test=test)


# ── 拡大窓 CV ─────────────────────────────────────────────────────────────────

def expanding_window_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    test_size: int = 90,
) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
    """train + valid 期間に対して拡大窓 CV を生成する。

    test セット (2025-01-01 以降) は CV に含めない（リーク防止）。

    Parameters
    ----------
    df        : build_features() 済みの DataFrame（date カラム必須）
    n_splits  : fold 数（デフォルト 5）
    test_size : 各 val fold のサイズ（行数、デフォルト 90 ≒ 3ヶ月）

    Yields
    ------
    (train_fold, val_fold) のタプル（各 fold を DataFrame で返す）
    """
    cv_df = df[df["date"] < _TEST_START].reset_index(drop=True)
    tss = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    for train_idx, val_idx in tss.split(cv_df):
        yield cv_df.iloc[train_idx].copy(), cv_df.iloc[val_idx].copy()

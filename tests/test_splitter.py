"""
splitter モジュールの単体テスト。
実行: .venv/bin/pytest tests/test_splitter.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.splitter import fixed_split, expanding_window_cv, FixedSplit


def _make_full_df(start: str = "2020-01-01", end: str = "2025-05-01") -> pd.DataFrame:
    """固定 split / CV 両方をテストできる十分な期間の合成データ。"""
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    rng = np.random.default_rng(0)
    close = 10_000 * np.cumprod(1 + rng.normal(0, 0.01, n))
    return pd.DataFrame({
        "date": dates,
        "open": close * 0.995,
        "high": close * 1.015,
        "low": close * 0.985,
        "close": close,
        "volume": rng.uniform(1_000, 5_000, n),
    })


# ── fixed_split ───────────────────────────────────────────────────────────────

class TestFixedSplit:
    def test_returns_fixed_split_type(self):
        split = fixed_split(_make_full_df())
        assert isinstance(split, FixedSplit)

    def test_three_sets_cover_all_rows(self):
        """train + valid + test の行数 == 元データの行数。"""
        df = _make_full_df()
        s = fixed_split(df)
        assert len(s.train) + len(s.valid) + len(s.test) == len(df)

    def test_no_date_overlap_between_any_pair(self):
        """train / valid / test の日付に重複がない。"""
        s = fixed_split(_make_full_df())
        train_dates = set(s.train["date"])
        valid_dates = set(s.valid["date"])
        test_dates = set(s.test["date"])
        assert len(train_dates & valid_dates) == 0
        assert len(valid_dates & test_dates) == 0
        assert len(train_dates & test_dates) == 0

    def test_boundary_dates(self):
        """境界日が各 split に正しく入っている。"""
        s = fixed_split(_make_full_df())
        assert s.train["date"].max() < pd.Timestamp("2024-01-01")
        assert s.valid["date"].min() == pd.Timestamp("2024-01-01")
        assert s.valid["date"].max() < pd.Timestamp("2025-01-01")
        assert s.test["date"].min() == pd.Timestamp("2025-01-01")

    def test_dates_monotonic_in_all_splits(self):
        """各 split の日付が単調増加（シャッフルされていない）。"""
        s = fixed_split(_make_full_df())
        assert s.train["date"].is_monotonic_increasing
        assert s.valid["date"].is_monotonic_increasing
        assert s.test["date"].is_monotonic_increasing

    def test_no_mutation_of_input(self):
        """入力 DataFrame を変更しない。"""
        df = _make_full_df()
        original_len = len(df)
        original_cols = list(df.columns)
        fixed_split(df)
        assert len(df) == original_len
        assert list(df.columns) == original_cols


# ── expanding_window_cv ───────────────────────────────────────────────────────

class TestExpandingWindowCV:
    def test_correct_number_of_folds(self):
        folds = list(expanding_window_cv(_make_full_df(), n_splits=5, test_size=90))
        assert len(folds) == 5

    def test_each_fold_has_train_and_val(self):
        for train_f, val_f in expanding_window_cv(_make_full_df(), n_splits=3, test_size=60):
            assert len(train_f) > 0
            assert len(val_f) > 0

    def test_val_size_equals_test_size(self):
        """val fold の行数が test_size と一致する。"""
        for _, val_f in expanding_window_cv(_make_full_df(), n_splits=3, test_size=60):
            assert len(val_f) == 60

    def test_train_expands_across_folds(self):
        """fold が進むにつれて train が拡大する（拡大窓）。"""
        folds = list(expanding_window_cv(_make_full_df(), n_splits=4, test_size=60))
        train_sizes = [len(tr) for tr, _ in folds]
        assert train_sizes == sorted(train_sizes), "train が拡大していない"

    def test_no_date_overlap_within_fold(self):
        """各 fold で train と val の日付が重複しない。"""
        for train_f, val_f in expanding_window_cv(_make_full_df(), n_splits=3, test_size=60):
            overlap = set(train_f["date"]) & set(val_f["date"])
            assert len(overlap) == 0

    def test_train_ends_before_val_starts(self):
        """各 fold で train の最終日 < val の初日（時間的順序を保持）。"""
        for train_f, val_f in expanding_window_cv(_make_full_df(), n_splits=3, test_size=60):
            assert train_f["date"].max() < val_f["date"].min()

    def test_val_dates_monotonic(self):
        """val fold の日付が単調増加。"""
        for _, val_f in expanding_window_cv(_make_full_df(), n_splits=3, test_size=60):
            assert val_f["date"].is_monotonic_increasing

    def test_no_test_leakage(self):
        """CV の全 fold に 2025-01-01 以降のデータが含まれない。"""
        test_boundary = pd.Timestamp("2025-01-01")
        for train_f, val_f in expanding_window_cv(_make_full_df(), n_splits=5, test_size=90):
            assert train_f["date"].max() < test_boundary
            assert val_f["date"].max() < test_boundary

    def test_n_splits_customizable(self):
        for n in [3, 7, 10]:
            folds = list(expanding_window_cv(_make_full_df(), n_splits=n, test_size=30))
            assert len(folds) == n

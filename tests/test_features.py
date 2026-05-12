"""
特徴量エンジニアリングの単体テスト。
実行: .venv/bin/pytest tests/ -v
"""
import numpy as np
import pandas as pd
import pytest

from src.features import (
    add_log_returns,
    add_rolling_volatility,
    add_rsi,
    add_atr,
    build_features,
    FEATURE_COLS,
)


def _make_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 10_000 * np.cumprod(1 + rng.normal(0, 0.02, n))
    return pd.DataFrame({
        "date":   pd.date_range("2020-01-01", periods=n, freq="D"),
        "open":   close * 0.995,
        "high":   close * 1.015,
        "low":    close * 0.985,
        "close":  close,
        "volume": rng.uniform(1_000, 5_000, n),
    })


# ── log_return 系 ─────────────────────────────────────────────────────────────

class TestLogReturns:
    def test_1d_matches_manual(self):
        """log_return_1d[i] == log(close[i] / close[i-1])"""
        df = add_log_returns(_make_df())
        for i in range(1, 10):
            expected = np.log(df["close"].iloc[i] / df["close"].iloc[i - 1])
            assert abs(df["log_return_1d"].iloc[i] - expected) < 1e-10

    def test_nd_matches_manual(self):
        """log_return_Nd[i] == log(close[i] / close[i-N])"""
        df = add_log_returns(_make_df())
        for n in [3, 7, 14, 30]:
            for i in range(n, n + 5):
                expected = np.log(df["close"].iloc[i] / df["close"].iloc[i - n])
                actual = df[f"log_return_{n}d"].iloc[i]
                assert abs(actual - expected) < 1e-10, f"log_return_{n}d at row {i}"

    def test_warmup_rows_are_nan(self):
        """先頭N行は NaN になる（前日データなし）"""
        df = add_log_returns(_make_df())
        assert pd.isna(df["log_return_30d"].iloc[0])
        assert pd.isna(df["log_return_30d"].iloc[29])
        assert pd.notna(df["log_return_30d"].iloc[30])


# ── shift 方向（最重要：リーク防止の核心）────────────────────────────────────

class TestShiftDirection:
    def test_feature_shift_is_backward(self):
        """特徴量はすべて過去方向（shift(+N)）を参照していること。"""
        df = add_log_returns(_make_df())
        for n in [1, 3, 7, 14, 30]:
            for i in range(n, n + 5):
                expected = np.log(df["close"].iloc[i] / df["close"].iloc[i - n])
                actual = df[f"log_return_{n}d"].iloc[i]
                assert abs(actual - expected) < 1e-10, \
                    f"log_return_{n}d[{i}]: 過去参照でない（未来参照リーク）"

    def test_target_shift_is_forward(self):
        """y[i] == 1 ↔ close[i+1] > close[i]（翌日方向）"""
        df = _make_df(50)
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))
        df["y"] = (df["log_return"].shift(-1) > 0).astype(int)
        df = df.dropna(subset=["log_return", "y"]).reset_index(drop=True)

        for i in range(len(df) - 1):
            expected = int(df["close"].iloc[i + 1] > df["close"].iloc[i])
            assert df["y"].iloc[i] == expected, \
                f"ターゲット y[{i}] が翌日方向でない（shift方向ミス）"


# ── build_features ────────────────────────────────────────────────────────────

class TestBuildFeatures:
    def test_does_not_modify_input(self):
        """build_features は入力 DataFrame を変更してはいけない。"""
        df = _make_df()
        original_cols = list(df.columns)
        build_features(df)
        assert list(df.columns) == original_cols

    def test_all_feature_cols_present(self):
        """FEATURE_COLS に列挙された全カラムが出力に含まれること。"""
        df = build_features(_make_df())
        for col in FEATURE_COLS:
            assert col in df.columns, f"特徴量カラムが存在しない: {col}"

    def test_no_future_leakage(self):
        """
        未来データ参照がないことを確認する。

        手法: df[:k] で計算した特徴量と df 全体で計算した特徴量を比較する。
        shift(-N) のように未来を参照していると、行を追加したときに
        過去の値が変化するため、ここで検出できる。
        """
        df = _make_df(120)
        k = 80
        warmup = 35  # 最長 rolling window（30日）+ バッファ

        feat_full = build_features(df)
        feat_partial = build_features(df.iloc[:k].copy())

        for col in FEATURE_COLS:
            full_vals = feat_full[col].iloc[warmup:k].to_numpy(dtype=float)
            part_vals = feat_partial[col].iloc[warmup:k].to_numpy(dtype=float)

            full_nan = np.isnan(full_vals)
            part_nan = np.isnan(part_vals)
            assert np.array_equal(full_nan, part_nan), \
                f"'{col}': 全体と部分で NaN パターンが異なる"

            mask = ~full_nan
            assert np.allclose(full_vals[mask], part_vals[mask], rtol=1e-8), \
                f"'{col}' が未来データを参照している — 行追加で過去の値が変化"


# ── 個別指標 ─────────────────────────────────────────────────────────────────

class TestRSI:
    def test_bounds(self):
        """RSI は 0〜100 の範囲に収まること。"""
        df = add_rsi(_make_df())
        rsi = df["rsi_14"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()


class TestATR:
    def test_positive(self):
        """ATR は常に正の値であること。"""
        df = add_atr(_make_df())
        atr = df["atr_14"].dropna()
        assert (atr > 0).all()


# ── 時系列 split の整合性 ─────────────────────────────────────────────────────

class TestSplitIntegrity:
    def test_no_date_overlap(self):
        """train と test の日付に重複がないこと。"""
        df = build_features(_make_df(120)).dropna(subset=FEATURE_COLS)
        split = "2020-03-01"
        train = df[df["date"] < split]
        test  = df[df["date"] >= split]
        overlap = set(train["date"]) & set(test["date"])
        assert len(overlap) == 0

    def test_train_ends_before_test_starts(self):
        """train の最終日 < test の初日であること。"""
        df = build_features(_make_df(120)).dropna(subset=FEATURE_COLS)
        split = "2020-03-01"
        train = df[df["date"] < split]
        test  = df[df["date"] >= split]
        assert train["date"].max() < test["date"].min()

    def test_dates_monotonic_in_both_splits(self):
        """train・test ともに日付が単調増加であること（シャッフル禁止）。"""
        df = build_features(_make_df(120)).dropna(subset=FEATURE_COLS)
        split = "2020-03-01"
        train = df[df["date"] < split]
        test  = df[df["date"] >= split]
        assert train["date"].is_monotonic_increasing
        assert test["date"].is_monotonic_increasing

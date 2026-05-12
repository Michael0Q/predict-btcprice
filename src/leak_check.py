"""
データリーク検知ヘルパー — 学習前に呼び出して安全性を保証する。
"""
import numpy as np
import pandas as pd


def assert_no_date_overlap(
    train: pd.DataFrame, test: pd.DataFrame, date_col: str = "date"
) -> None:
    """trainの最終日 < testの初日 であることを検証する。学習データとテストデータが被っていないかの検証"""
    train_max = train[date_col].max()
    test_min = test[date_col].min()
    assert train_max < test_min, (
        f"日付オーバーラップ検出: train終了={train_max.date()}, test開始={test_min.date()}"
    )


def assert_monotonic_dates(
    df: pd.DataFrame, label: str = "", date_col: str = "date"
) -> None:
    """日付が単調増加であることを検証する（シャッフルはリーク）。"""
    assert df[date_col].is_monotonic_increasing, (
        f"{label or 'DataFrame'} の日付が単調増加ではない — シャッフルによるリークの可能性"
    )


def assert_no_nan_features(
    df: pd.DataFrame, feature_cols: list, label: str = ""
) -> None:
    """全特徴量カラムに NaN がないことを検証する（dropna 後に呼ぶこと）。"""
    nan_counts = df[feature_cols].isnull().sum()
    bad = nan_counts[nan_counts > 0]
    assert bad.empty, (
        f"{label or '特徴量'} に NaN あり:\n{bad.to_string()}"
    )


def assert_features_no_future_leakage(
    df: pd.DataFrame, feature_cols: list, warmup: int = 35
) -> None:
    """
    各特徴量が未来データを参照していないことを検証する。

    手法: df[:k] で計算した特徴量と df 全体で計算した特徴量を比較。
    shift(-N) のように未来を参照していると、行を追加したときに過去の値が変わるため検出できる。
    """
    from src.features import build_features  # 循環インポート回避

    k = max(warmup + 10, int(len(df) * 0.6))
    feat_full = build_features(df)
    feat_partial = build_features(df.iloc[:k].copy())

    for col in feature_cols:
        full_vals = feat_full[col].iloc[warmup:k].to_numpy(dtype=float)
        part_vals = feat_partial[col].iloc[warmup:k].to_numpy(dtype=float)

        full_nan = np.isnan(full_vals)
        part_nan = np.isnan(part_vals)
        assert np.array_equal(full_nan, part_nan), (
            f"'{col}': 全体と部分で NaN パターンが異なる"
        )

        mask = ~full_nan
        """「NaN を除いた全データ版の値と途中切り取り版の値が、1億分の1以内の誤差で一致すること」"""
        assert np.allclose(full_vals[mask], part_vals[mask], rtol=1e-8, atol=0), (
            f"'{col}' が未来データを参照している — 行追加で過去の値が変化"
        )


def run_all_checks(
    df_full: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list,
) -> None:
    """全チェックを順に実行する。最初の失敗で AssertionError を送出する。"""
    assert_no_date_overlap(train, test)
    assert_monotonic_dates(train, "train")
    assert_monotonic_dates(test, "test")
    assert_no_nan_features(train, feature_cols, "train")
    assert_no_nan_features(test, feature_cols, "test")
    assert_features_no_future_leakage(df_full, feature_cols)
    print("✓ 全リークチェック通過")

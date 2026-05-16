"""
特徴量エンジニアリング — BTC日次予測用
入力: OHLCV の DataFrame（date, open, high, low, close, volume カラム必須）
出力: 特徴量カラムを追加した DataFrame
"""

import numpy as np
import pandas as pd


# ── リターン系 ────────────────────────────────────────────────────────────────

def add_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """log return（7, 14, 30, 60日）"""
    for n in [7, 14, 30, 60]:
        df[f"log_return_{n}d"] = np.log(df["close"] / df["close"].shift(n))
    return df


# ── ボラティリティ系 ──────────────────────────────────────────────────────────

def add_rolling_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """log return の rolling std（14, 21, 42日）"""
    log_ret = np.log(df["close"] / df["close"].shift(1))
    for n in [14, 21, 42]:
        df[f"vol_{n}d"] = log_ret.rolling(n).std()
    return df


# ── テクニカル指標 ────────────────────────────────────────────────────────────

def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI（Relative Strength Index）"""
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    df[f"rsi_{period}"] = 100 - 100 / (1 + rs)
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD ライン・シグナル・ヒストグラム"""
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    df["macd"] = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"] = macd_line - signal_line
    return df


def add_bollinger_pct_b(df: pd.DataFrame, period: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """ボリンジャーバンド %B（終値がバンド内のどこにいるか 0〜1）"""
    sma = df["close"].rolling(period).mean()
    std = df["close"].rolling(period).std()
    upper = sma + n_std * std
    lower = sma - n_std * std
    df["bb_pct_b"] = (df["close"] - lower) / (upper - lower).replace(0, np.nan)
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """ATR（Average True Range）— ボラティリティの絶対値指標"""
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df[f"atr_{period}"] = true_range.rolling(period).mean()
    return df


# ── EMA 乖離率系 ──────────────────────────────────────────────────────────────

def add_ema_deviation(df: pd.DataFrame) -> pd.DataFrame:
    """終値 vs EMA20/200 乖離率、および EMA20 vs EMA200 乖離率"""
    ema_20  = df["close"].ewm(span=20,  adjust=False).mean()
    ema_200 = df["close"].ewm(span=200, adjust=False).mean()
    df["close_vs_ema20"]  = (df["close"] - ema_20)  / ema_20
    df["close_vs_ema200"] = (df["close"] - ema_200) / ema_200
    df["ema20_vs_ema200"] = (ema_20 - ema_200) / ema_200
    return df


# ── ボリンジャーバンド幅 ──────────────────────────────────────────────────────

def add_bb_width(df: pd.DataFrame, period: int = 30, n_std: float = 2.0) -> pd.DataFrame:
    """ボリンジャーバンド幅 = (upper - lower) / sma：バンドの収縮・拡張"""
    sma = df["close"].rolling(period).mean()
    std = df["close"].rolling(period).std()
    df["bb_width"] = (2 * n_std * std) / sma.replace(0, np.nan)
    return df


# ── 出来高系 ──────────────────────────────────────────────────────────────────

def add_obv_rate(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """OBV の N 日変化率：出来高の方向性トレンド"""
    direction = np.sign(df["close"].diff())
    obv = (direction * df["volume"]).cumsum()
    df[f"obv_rate_{period}d"] = obv.pct_change(period)
    return df


def add_volume_ratio(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """出来高 / SMA(volume, 20)：直近の出来高が平均の何倍か"""
    sma_vol = df["volume"].rolling(period).mean()
    df[f"volume_ratio_{period}"] = df["volume"] / sma_vol.replace(0, np.nan)
    return df


# ── カレンダー系 ──────────────────────────────────────────────────────────────

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """曜日・月を sin/cos エンコード（周期性を保持）"""
    dow = df["date"].dt.dayofweek          # 0=月〜6=日
    month = df["date"].dt.month            # 1〜12
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    return df


# ── まとめて追加 ──────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """全特徴量を一括で追加して返す。元の DataFrame は変更しない。"""
    df = df.copy()
    df = add_log_returns(df)
    df = add_rolling_volatility(df)
    df = add_rsi(df, period=28)
    df = add_macd(df)
    df = add_bollinger_pct_b(df, period=30)
    df = add_bb_width(df, period=30)
    df = add_atr(df, period=21)
    df = add_ema_deviation(df)
    df = add_obv_rate(df, period=14)
    df = add_volume_ratio(df, period=30)
    df = add_calendar_features(df)
    return df


FEATURE_COLS = [
    "log_return_7d", "log_return_14d", "log_return_30d", "log_return_60d",
    "vol_14d", "vol_21d", "vol_42d",
    "rsi_28",
    "macd", "macd_signal", "macd_hist",
    "bb_pct_b", "bb_width",
    "atr_21",
    "close_vs_ema20", "close_vs_ema200", "ema20_vs_ema200",
    "obv_rate_14d",
    "volume_ratio_30",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
]

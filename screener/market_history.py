"""Yahoo Finance 歷史日 K 線下載、本地快取與台股技術指標計算模組。"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf

from screener.cache import LocalCache
from screener.config import HISTORY_CACHE_TTL_SECONDS


def compute_technical_series(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """在單一股票的 OHLCV DataFrame 上附加常用台股技術指標（MA、RSI、MACD、9日KD）。"""
    df = ohlcv.copy()
    if df.empty or "Close" not in df.columns:
        return df

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    # 均線
    df["MA5"] = close.rolling(5).mean()
    df["MA20"] = close.rolling(20).mean()
    df["MA60"] = close.rolling(60).mean()
    df["MA120"] = close.rolling(120).mean()

    # RSI(14) — Wilder 平滑
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["RSI14"] = 100.0 - (100.0 / (1.0 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI14"] = 100.0

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # 台股 9 日 KD 指標（標準 2/3 前值 + 1/3 RSV）
    low_9 = low.rolling(9, min_periods=9).min()
    high_9 = high.rolling(9, min_periods=9).max()
    denom = (high_9 - low_9).replace(0.0, np.nan)
    rsv = ((close - low_9) / denom * 100.0).fillna(50.0)

    k_vals = np.full(len(df), np.nan)
    d_vals = np.full(len(df), np.nan)
    k_prev = 50.0
    d_prev = 50.0
    for i, rsv_val in enumerate(rsv.to_numpy()):
        if i < 8:
            continue
        k_curr = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * float(rsv_val)
        d_curr = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_curr
        k_vals[i] = k_curr
        d_vals[i] = d_curr
        k_prev, d_prev = k_curr, d_curr

    df["K9"] = k_vals
    df["D9"] = d_vals
    return df


def summarize_technicals(ohlcv: pd.DataFrame) -> dict[str, float | bool]:
    """從單一股票歷史日 K 線計算最新技術面與風險特徵摘要。"""
    if ohlcv is None or len(ohlcv) < 25:
        return {}

    df = compute_technical_series(ohlcv)
    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)
    last = df.iloc[-1]
    last_close = float(last["Close"])

    def pct_return(days: int) -> float:
        if len(close) <= days:
            return np.nan
        prev = float(close.iloc[-(days + 1)])
        return ((last_close / prev) - 1.0) * 100.0 if prev > 0 else np.nan

    ret_20d = pct_return(20)
    ret_60d = pct_return(60)
    ret_120d = pct_return(120)

    # 距 52 週（約 250 交易日）高點百分比
    high_52w = float(df["High"].tail(250).max())
    dist_52w_high = ((last_close / high_52w) - 1.0) * 100.0 if high_52w > 0 else np.nan

    # 均線排列分數（0~100）
    ma5 = float(last["MA5"]) if pd.notna(last["MA5"]) else np.nan
    ma20 = float(last["MA20"]) if pd.notna(last["MA20"]) else np.nan
    ma60 = float(last["MA60"]) if pd.notna(last["MA60"]) else np.nan
    ma120 = float(last["MA120"]) if pd.notna(last["MA120"]) else np.nan

    ma_points = 0.0
    ma_checks = 0
    checks = [
        (pd.notna(ma5), last_close > ma5),
        (pd.notna(ma20), last_close > ma20),
        (pd.notna(ma60), last_close > ma60),
        (pd.notna(ma5) and pd.notna(ma20), ma5 > ma20),
        (pd.notna(ma20) and pd.notna(ma60), ma20 > ma60),
        (pd.notna(ma120), last_close > ma120),
    ]
    for valid, cond in checks:
        if valid:
            ma_checks += 1
            if cond:
                ma_points += 1.0
    # 額外檢查月線是否向上
    if len(df) >= 25 and pd.notna(df["MA20"].iloc[-1]) and pd.notna(df["MA20"].iloc[-6]):
        ma_checks += 1
        if float(df["MA20"].iloc[-1]) > float(df["MA20"].iloc[-6]):
            ma_points += 1.0

    ma_alignment_score = (ma_points / ma_checks * 100.0) if ma_checks > 0 else np.nan

    # 量能比（近 5 日均量 / 近 20 日均量）與近 20 日平均成交金額（百萬元）
    vol_5 = float(volume.tail(5).mean())
    vol_20 = float(volume.tail(20).mean())
    vol_ratio_5_20 = (vol_5 / vol_20) if vol_20 > 0 else np.nan
    avg_turnover_20d_m = float((close.tail(20) * volume.tail(20)).mean()) / 1e6

    # 波動率與最大回撤（近 60 交易日）
    daily_ret = close.pct_change().dropna()
    ret_60_series = daily_ret.tail(60)
    volatility_60d = (
        float(ret_60_series.std() * np.sqrt(252) * 100.0)
        if len(ret_60_series) >= 20
        else np.nan
    )
    close_60 = close.tail(60)
    running_max = close_60.cummax()
    drawdown = (close_60 / running_max - 1.0) * 100.0
    max_drawdown_60d = float(drawdown.min()) if not drawdown.empty else np.nan

    # 季線（60MA）方向：比較今日與 5 個交易日前的 60MA
    ma60_slope_up = False
    if len(df) >= 65 and pd.notna(df["MA60"].iloc[-1]) and pd.notna(df["MA60"].iloc[-6]):
        ma60_slope_up = bool(float(df["MA60"].iloc[-1]) > float(df["MA60"].iloc[-6]))

    # 高檔爆巨量收黑警訊：近 5 日內曾出現「量 > 20日均量 2 倍 + 收黑K跌幅 >= 1.5% + 位處近 60 日高檔區 (距高點 8% 內)」
    high_vol_black_bar = False
    if len(df) >= 25 and vol_20 > 0:
        recent5 = df.tail(5)
        high_60 = float(df["High"].tail(60).max())
        for _, bar in recent5.iterrows():
            bar_close = float(bar["Close"])
            bar_open = float(bar["Open"])
            bar_vol = float(bar["Volume"])
            near_high = (high_60 > 0) and (bar_close >= high_60 * 0.92)
            big_black = (bar_open > 0) and (bar_close < bar_open) and ((bar_close / bar_open - 1.0) <= -0.015)
            huge_vol = bar_vol >= vol_20 * 2.0
            if near_high and big_black and huge_vol:
                high_vol_black_bar = True
                break

    # 回測支撐量縮止穩訊號：站上季線且季線向上、股價接近月線或季線（±3% 內）且近 3 日均量低於 20 日均量
    vol_3 = float(volume.tail(3).mean())
    near_ma20 = pd.notna(ma20) and ma20 > 0 and (0.97 <= last_close / ma20 <= 1.035)
    near_ma60 = pd.notna(ma60) and ma60 > 0 and (0.98 <= last_close / ma60 <= 1.04)
    support_pullback_calm = bool(
        pd.notna(ma60)
        and last_close >= ma60 * 0.99
        and ma60_slope_up
        and (near_ma20 or near_ma60)
        and vol_20 > 0
        and vol_3 < vol_20 * 0.95
    )

    return {
        "ma20": ma20,
        "ma60": ma60,
        "above_ma20": bool(pd.notna(ma20) and last_close > ma20),
        "above_ma60": bool(pd.notna(ma60) and last_close > ma60),
        "ma60_slope_up": ma60_slope_up,
        "high_vol_black_bar": high_vol_black_bar,
        "support_pullback_calm": support_pullback_calm,
        "ma_alignment_score": ma_alignment_score,
        "ret_20d": ret_20d,
        "ret_60d": ret_60d,
        "ret_120d": ret_120d,
        "dist_52w_high": dist_52w_high,
        "rsi_14": float(last["RSI14"]) if pd.notna(last["RSI14"]) else np.nan,
        "macd_hist": float(last["MACD_Hist"]) if pd.notna(last["MACD_Hist"]) else np.nan,
        "k9": float(last["K9"]) if pd.notna(last["K9"]) else np.nan,
        "d9": float(last["D9"]) if pd.notna(last["D9"]) else np.nan,
        "vol_ratio_5_20": vol_ratio_5_20,
        "avg_turnover_20d_m": avg_turnover_20d_m,
        "volatility_60d": volatility_60d,
        "max_drawdown_60d": max_drawdown_60d,
    }


def _clean_single_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in out.columns for col in needed):
        return pd.DataFrame()
    out = out[needed].dropna(subset=["Close"])
    if out.empty:
        return pd.DataFrame()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def fetch_stock_history(
    ticker_yf: str,
    period: str = "1y",
    force_refresh: bool = False,
    cache: LocalCache | None = None,
) -> pd.DataFrame:
    """抓取單一台股歷史日 K 線（自動讀寫 SQLite 快取）。"""
    cache = cache or LocalCache()
    cache_key = f"hist:{ticker_yf}:{period}"

    if not force_refresh:
        cached_df, _ = cache.get_dataframe(cache_key, HISTORY_CACHE_TTL_SECONDS)
        if cached_df is not None and not cached_df.empty:
            cached_df.index = pd.to_datetime(cached_df.index)
            return cached_df

    raw = yf.download(
        ticker_yf,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    cleaned = _clean_single_ohlcv(raw)
    if not cleaned.empty:
        cache.set_dataframe(cache_key, cleaned, {"ticker": ticker_yf, "period": period})
    return cleaned


def fetch_batch_technicals(
    tickers: list[str],
    period: str = "1y",
    force_refresh: bool = False,
    cache: LocalCache | None = None,
    chunk_size: int = 40,
    progress_callback: Callable[[float, str], None] | None = None,
) -> pd.DataFrame:
    """
    批次取得多檔台股的技術面與風險特徵。

    會先命中 SQLite 快取，僅針對尚未快取或過期的標的向 Yahoo Finance 分批下載。
    """
    cache = cache or LocalCache()
    unique_tickers = list(dict.fromkeys(t for t in tickers if t))
    if not unique_tickers:
        return pd.DataFrame(columns=["ticker_yf"])

    histories: dict[str, pd.DataFrame] = {}
    to_download: list[str] = []

    for ticker in unique_tickers:
        if not force_refresh:
            cached_df, _ = cache.get_dataframe(f"hist:{ticker}:{period}", HISTORY_CACHE_TTL_SECONDS)
            if cached_df is not None and not cached_df.empty:
                cached_df.index = pd.to_datetime(cached_df.index)
                histories[ticker] = cached_df
                continue
        to_download.append(ticker)

    total_chunks = max(1, (len(to_download) + chunk_size - 1) // chunk_size)
    for idx in range(0, len(to_download), chunk_size):
        chunk = to_download[idx : idx + chunk_size]
        chunk_no = (idx // chunk_size) + 1
        if progress_callback:
            progress_callback(
                chunk_no / (total_chunks + 1),
                f"正在下載歷史 K 線（第 {chunk_no}/{total_chunks} 批，共 {len(to_download)} 檔需更新）...",
            )
        try:
            raw = yf.download(
                chunk,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception:
            continue

        if raw is None or raw.empty:
            continue

        if len(chunk) == 1:
            t = chunk[0]
            cleaned = _clean_single_ohlcv(raw)
            if not cleaned.empty:
                histories[t] = cleaned
                cache.set_dataframe(f"hist:{t}:{period}", cleaned, {"ticker": t, "period": period})
        else:
            top_levels = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
            for t in chunk:
                if t not in top_levels:
                    continue
                cleaned = _clean_single_ohlcv(raw[t])
                if not cleaned.empty:
                    histories[t] = cleaned
                    cache.set_dataframe(f"hist:{t}:{period}", cleaned, {"ticker": t, "period": period})

    if progress_callback:
        progress_callback(0.95, "正在計算均線、KD、RSI、MACD 與波動率指標...")

    rows = []
    for ticker in unique_tickers:
        hist = histories.get(ticker)
        if hist is None or hist.empty:
            continue
        summary = summarize_technicals(hist)
        if summary:
            summary["ticker_yf"] = ticker
            rows.append(summary)

    if progress_callback:
        progress_callback(1.0, "技術面計算完成！")

    if not rows:
        return pd.DataFrame(columns=["ticker_yf"])
    return pd.DataFrame(rows)

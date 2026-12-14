"""台股官方 OpenAPI（證交所 TWSE + 櫃買中心 TPEx）資料抓取與整合模組。

涵蓋基本面（PE/PB/殖利率/月營收/損益表/本業獲利占比）與籌碼面（三大法人買賣超/融資餘額）。
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import requests

from screener.cache import LocalCache
from screener.config import CYCLICAL_INDUSTRIES, MARKET_SNAPSHOT_TTL_SECONDS

ORDINARY_STOCK_PATTERN = re.compile(r"^[1-9]\d{3}$")

ENDPOINTS: dict[str, str] = {
    # 證交所（上市）
    "twse_bwibbu": "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL",
    "twse_day": "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
    "twse_info": "https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
    "twse_rev": "https://openapi.twse.com.tw/v1/opendata/t187ap05_L",
    "twse_inc": "https://openapi.twse.com.tw/v1/opendata/t187ap14_L",
    "twse_t86": "https://www.twse.com.tw/rwd/zh/fund/T86?response=json&selectType=ALLBUT0999",
    "twse_margin": "https://openapi.twse.com.tw/v1/exchangeReport/MI_MARGN",
    # 櫃買中心（上櫃）
    "tpex_per": "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis",
    "tpex_day": "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes",
    "tpex_info": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O",
    "tpex_rev": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O",
    "tpex_inc": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap14_O",
    "tpex_inst": "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading",
    "tpex_margin": "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_margin_balance",
}

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TWStockScreener/2.0",
    "Accept": "application/json",
}

CACHE_KEY_MARKET_SNAPSHOT = "tw_market_snapshot_v2"
STRING_COLUMNS = (
    "code",
    "name",
    "market",
    "industry",
    "ticker_yf",
    "rev_ym",
    "fin_period",
    "trade_date",
)


def parse_float(value: Any) -> float:
    """安全解析台股 OpenAPI 數值欄位，處理逗號、破折號、空白與特殊符號。"""
    if value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("+", "")
    if not text or text in {"-", "--", "---", "N/A", "NaN", "null", "None"}:
        return np.nan
    if text.startswith("X") or text.startswith("x"):
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def is_ordinary_stock(code: str) -> bool:
    """僅保留一般上市櫃普通股（4 位數字、非 0 開頭 ETF/權證、非 91xx TDR）。"""
    clean = str(code).strip()
    if not ORDINARY_STOCK_PATTERN.match(clean):
        return False
    if clean.startswith("91"):
        return False
    return True


def _fetch_endpoint(url: str, timeout: int = 20) -> Any:
    resp = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = "utf-8"
    return resp.json()


def _compute_core_profit_metrics(
    op_inc: float,
    non_op_inc: float,
    net_inc: float,
) -> tuple[float, bool]:
    """
    計算本業獲利占比 (%) 與「業外依賴避雷旗標」。
    若稅前淨利 > 0，本業占比 = 營業利益 / (營業利益 + 營業外收支) * 100%。
    若稅後淨利 > 0 但營業利益 <= 0 或本業占比 < 50%，代表獲利過度依賴一次性業外收益。
    """
    if pd.isna(op_inc):
        return np.nan, False
    non_op = 0.0 if pd.isna(non_op_inc) else non_op_inc
    pretax = op_inc + non_op

    if pretax > 0:
        ratio = float(np.clip((op_inc / pretax) * 100.0, -100.0, 150.0))
    elif pd.notna(net_inc) and net_inc > 0 and op_inc <= 0:
        ratio = 0.0
    else:
        ratio = np.nan

    is_non_op_heavy = bool(
        pd.notna(net_inc) and net_inc > 0 and (op_inc <= 0 or (pd.notna(ratio) and ratio < 50.0))
    )
    return ratio, is_non_op_heavy


def _parse_twse_t86(raw_t86: Any) -> pd.DataFrame:
    """解析證交所 T86 三大法人買賣超（股數轉張數）。"""
    if not isinstance(raw_t86, dict) or raw_t86.get("stat") != "OK":
        return pd.DataFrame(columns=["code", "foreign_net_lots", "trust_net_lots", "dealer_net_lots", "inst_total_lots"])

    rows = []
    for rec in raw_t86.get("data", []):
        if not isinstance(rec, list) or len(rec) < 19:
            continue
        code = str(rec[0]).strip()
        if not is_ordinary_stock(code):
            continue
        f1 = parse_float(rec[4])
        f2 = parse_float(rec[7])
        foreign_shares = (0.0 if pd.isna(f1) else f1) + (0.0 if pd.isna(f2) else f2)
        trust_shares = parse_float(rec[10])
        dealer_shares = parse_float(rec[11])
        total_shares = parse_float(rec[18])
        rows.append(
            {
                "code": code,
                "foreign_net_lots": foreign_shares / 1000.0,
                "trust_net_lots": trust_shares / 1000.0 if pd.notna(trust_shares) else np.nan,
                "dealer_net_lots": dealer_shares / 1000.0 if pd.notna(dealer_shares) else np.nan,
                "inst_total_lots": total_shares / 1000.0 if pd.notna(total_shares) else np.nan,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["code"])


def _parse_twse_margin(raw_margin: Any) -> pd.DataFrame:
    """解析證交所 MI_MARGN 融資餘額（張）。"""
    if not isinstance(raw_margin, list):
        return pd.DataFrame(columns=["code", "margin_balance_lots", "margin_change_lots", "margin_util_pct"])
    rows = []
    for r in raw_margin:
        code = str(r.get("股票代號", "")).strip()
        if not is_ordinary_stock(code):
            continue
        prev_bal = parse_float(r.get("融資前日餘額"))
        curr_bal = parse_float(r.get("融資今日餘額"))
        quota = parse_float(r.get("融資限額"))
        change = curr_bal - prev_bal if (pd.notna(curr_bal) and pd.notna(prev_bal)) else np.nan
        util = (curr_bal / quota * 100.0) if (pd.notna(curr_bal) and pd.notna(quota) and quota > 0) else np.nan
        rows.append(
            {
                "code": code,
                "margin_balance_lots": curr_bal,
                "margin_change_lots": change,
                "margin_util_pct": util,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["code"])


def _parse_tpex_inst(raw_inst: Any) -> pd.DataFrame:
    """解析櫃買中心三大法人買賣超（股數轉張數）。"""
    if not isinstance(raw_inst, list):
        return pd.DataFrame(columns=["code", "foreign_net_lots", "trust_net_lots", "dealer_net_lots", "inst_total_lots"])
    rows = []
    for r in raw_inst:
        code = str(r.get("SecuritiesCompanyCode", "")).strip()
        if not is_ordinary_stock(code):
            continue
        # 注意櫃買中心官方欄位含空白變體
        foreign_sh = parse_float(
            r.get("ForeignInvestorsInclude MainlandAreaInvestors-Difference")
            or r.get("Foreign Investors include Mainland Area Investors (Foreign Dealers excluded)-Difference")
        )
        trust_sh = parse_float(r.get("SecuritiesInvestmentTrustCompanies-Difference"))
        dealer_sh = parse_float(r.get("Dealers-Difference"))
        total_sh = parse_float(r.get("TotalDifference"))
        rows.append(
            {
                "code": code,
                "foreign_net_lots": foreign_sh / 1000.0 if pd.notna(foreign_sh) else np.nan,
                "trust_net_lots": trust_sh / 1000.0 if pd.notna(trust_sh) else np.nan,
                "dealer_net_lots": dealer_sh / 1000.0 if pd.notna(dealer_sh) else np.nan,
                "inst_total_lots": total_sh / 1000.0 if pd.notna(total_sh) else np.nan,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["code"])


def _parse_tpex_margin(raw_margin: Any) -> pd.DataFrame:
    """解析櫃買中心融資餘額（張）。"""
    if not isinstance(raw_margin, list):
        return pd.DataFrame(columns=["code", "margin_balance_lots", "margin_change_lots", "margin_util_pct"])
    rows = []
    for r in raw_margin:
        code = str(r.get("SecuritiesCompanyCode", "")).strip()
        if not is_ordinary_stock(code):
            continue
        prev_bal = parse_float(r.get("MarginPurchaseBalancePreviousDay"))
        curr_bal = parse_float(r.get("MarginPurchaseBalance"))
        util = parse_float(r.get("MarginPurchaseUtilizationRate"))
        change = curr_bal - prev_bal if (pd.notna(curr_bal) and pd.notna(prev_bal)) else np.nan
        rows.append(
            {
                "code": code,
                "margin_balance_lots": curr_bal,
                "margin_change_lots": change,
                "margin_util_pct": util,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["code"])


def _build_twse_frame(raw: dict[str, Any]) -> pd.DataFrame:
    bwibbu_rows = []
    for r in raw.get("twse_bwibbu", []) if isinstance(raw.get("twse_bwibbu"), list) else []:
        code = str(r.get("Code", "")).strip()
        if not is_ordinary_stock(code):
            continue
        bwibbu_rows.append(
            {
                "code": code,
                "name": str(r.get("Name", "")).strip(),
                "pe": parse_float(r.get("PEratio")),
                "pb": parse_float(r.get("PBratio")),
                "dividend_yield": parse_float(r.get("DividendYield")),
                "val_date": str(r.get("Date", "")).strip(),
            }
        )
    df_val = pd.DataFrame(bwibbu_rows)

    day_rows = []
    for r in raw.get("twse_day", []) if isinstance(raw.get("twse_day"), list) else []:
        code = str(r.get("Code", "")).strip()
        if not is_ordinary_stock(code):
            continue
        close = parse_float(r.get("ClosingPrice"))
        change = parse_float(r.get("Change"))
        prev_close = close - change if (pd.notna(close) and pd.notna(change)) else np.nan
        change_pct = (
            (change / prev_close) * 100.0
            if (pd.notna(prev_close) and prev_close > 0)
            else np.nan
        )
        day_rows.append(
            {
                "code": code,
                "name_day": str(r.get("Name", "")).strip(),
                "close": close,
                "change": change,
                "change_pct": change_pct,
                "volume_shares": parse_float(r.get("TradeVolume")),
                "trade_value": parse_float(r.get("TradeValue")),
                "trade_date": str(r.get("Date", "")).strip(),
            }
        )
    df_day = pd.DataFrame(day_rows)

    info_rows = []
    for r in raw.get("twse_info", []) if isinstance(raw.get("twse_info"), list) else []:
        code = str(r.get("公司代號", "")).strip()
        if not is_ordinary_stock(code):
            continue
        info_rows.append(
            {
                "code": code,
                "name_info": str(r.get("公司簡稱", "")).strip(),
                "paid_in_capital": parse_float(r.get("實收資本額")),
                "issued_shares": parse_float(r.get("已發行普通股數或TDR原股發行股數")),
            }
        )
    df_info = pd.DataFrame(info_rows)

    rev_rows = []
    for r in raw.get("twse_rev", []) if isinstance(raw.get("twse_rev"), list) else []:
        code = str(r.get("公司代號", "")).strip()
        if not is_ordinary_stock(code):
            continue
        rev_rows.append(
            {
                "code": code,
                "industry_rev": str(r.get("產業別", "")).strip(),
                "rev_ym": str(r.get("資料年月", "")).strip(),
                "rev_mom": parse_float(r.get("營業收入-上月比較增減(%)")),
                "rev_yoy": parse_float(r.get("營業收入-去年同月增減(%)")),
                "cum_rev_yoy": parse_float(r.get("累計營業收入-前期比較增減(%)")),
            }
        )
    df_rev = pd.DataFrame(rev_rows).drop_duplicates(subset=["code"])

    inc_rows = []
    for r in raw.get("twse_inc", []) if isinstance(raw.get("twse_inc"), list) else []:
        code = str(r.get("公司代號", "")).strip()
        if not is_ordinary_stock(code):
            continue
        rev = parse_float(r.get("營業收入"))
        op_inc = parse_float(r.get("營業利益"))
        non_op_inc = parse_float(r.get("營業外收入及支出"))
        net_inc = parse_float(r.get("稅後淨利"))
        op_margin = (op_inc / rev * 100.0) if (pd.notna(rev) and rev > 0 and pd.notna(op_inc)) else np.nan
        net_margin = (net_inc / rev * 100.0) if (pd.notna(rev) and rev > 0 and pd.notna(net_inc)) else np.nan
        core_ratio, non_op_warn = _compute_core_profit_metrics(op_inc, non_op_inc, net_inc)
        year = str(r.get("年度", "")).strip()
        quarter = str(r.get("季別", "")).strip()
        inc_rows.append(
            {
                "code": code,
                "industry_inc": str(r.get("產業別", "")).strip(),
                "fin_period": f"{year}Q{quarter}" if year and quarter else "",
                "eps": parse_float(r.get("基本每股盈餘(元)")),
                "op_margin": op_margin,
                "net_margin": net_margin,
                "core_profit_ratio": core_ratio,
                "non_op_warning": non_op_warn,
            }
        )
    df_inc = pd.DataFrame(inc_rows).drop_duplicates(subset=["code"])

    df_inst = _parse_twse_t86(raw.get("twse_t86"))
    df_margin = _parse_twse_margin(raw.get("twse_margin"))

    if df_day.empty:
        return pd.DataFrame()

    df = df_day.merge(df_val, on="code", how="left")
    df = df.merge(df_info, on="code", how="left")
    df = df.merge(df_rev, on="code", how="left")
    df = df.merge(df_inc, on="code", how="left")
    df = df.merge(df_inst, on="code", how="left")
    df = df.merge(df_margin, on="code", how="left")

    df["market"] = "上市"
    df["ticker_yf"] = df["code"] + ".TW"
    df["name"] = df["name"].fillna(df["name_day"]).fillna(df["name_info"]).fillna("")
    df["industry"] = df["industry_rev"].fillna(df["industry_inc"]).replace("", "其他").fillna("其他")
    return df


def _build_tpex_frame(raw: dict[str, Any]) -> pd.DataFrame:
    per_rows = []
    for r in raw.get("tpex_per", []) if isinstance(raw.get("tpex_per"), list) else []:
        code = str(r.get("SecuritiesCompanyCode", "")).strip()
        if not is_ordinary_stock(code):
            continue
        per_rows.append(
            {
                "code": code,
                "name": str(r.get("CompanyName", "")).strip(),
                "pe": parse_float(r.get("PriceEarningRatio")),
                "pb": parse_float(r.get("PriceBookRatio")),
                "dividend_yield": parse_float(r.get("YieldRatio")),
                "val_date": str(r.get("Date", "")).strip(),
            }
        )
    df_val = pd.DataFrame(per_rows)

    day_rows = []
    for r in raw.get("tpex_day", []) if isinstance(raw.get("tpex_day"), list) else []:
        code = str(r.get("SecuritiesCompanyCode", "")).strip()
        if not is_ordinary_stock(code):
            continue
        close = parse_float(r.get("Close"))
        change = parse_float(r.get("Change"))
        prev_close = close - change if (pd.notna(close) and pd.notna(change)) else np.nan
        change_pct = (
            (change / prev_close) * 100.0
            if (pd.notna(prev_close) and prev_close > 0)
            else np.nan
        )
        day_rows.append(
            {
                "code": code,
                "name_day": str(r.get("CompanyName", "")).strip(),
                "close": close,
                "change": change,
                "change_pct": change_pct,
                "volume_shares": parse_float(r.get("TradingShares")),
                "trade_value": parse_float(r.get("TransactionAmount")),
                "trade_date": str(r.get("Date", "")).strip(),
            }
        )
    df_day = pd.DataFrame(day_rows)

    info_rows = []
    for r in raw.get("tpex_info", []) if isinstance(raw.get("tpex_info"), list) else []:
        code = str(r.get("SecuritiesCompanyCode", "")).strip()
        if not is_ordinary_stock(code):
            continue
        info_rows.append(
            {
                "code": code,
                "name_info": str(r.get("CompanyAbbreviation", "")).strip(),
                "paid_in_capital": parse_float(r.get("Paidin.Capital.NTDollars")),
                "issued_shares": parse_float(r.get("IssueShares")),
            }
        )
    df_info = pd.DataFrame(info_rows)

    rev_rows = []
    for r in raw.get("tpex_rev", []) if isinstance(raw.get("tpex_rev"), list) else []:
        code = str(r.get("公司代號", "")).strip()
        if not is_ordinary_stock(code):
            continue
        rev_rows.append(
            {
                "code": code,
                "industry_rev": str(r.get("產業別", "")).strip(),
                "rev_ym": str(r.get("資料年月", "")).strip(),
                "rev_mom": parse_float(r.get("營業收入-上月比較增減(%)")),
                "rev_yoy": parse_float(r.get("營業收入-去年同月增減(%)")),
                "cum_rev_yoy": parse_float(r.get("累計營業收入-前期比較增減(%)")),
            }
        )
    df_rev = pd.DataFrame(rev_rows).drop_duplicates(subset=["code"])

    inc_rows = []
    for r in raw.get("tpex_inc", []) if isinstance(raw.get("tpex_inc"), list) else []:
        code = str(r.get("SecuritiesCompanyCode", "")).strip()
        if not is_ordinary_stock(code):
            continue
        rev = parse_float(r.get("營業收入"))
        op_inc = parse_float(r.get("營業利益"))
        non_op_inc = parse_float(r.get("營業外收入及支出"))
        net_inc = parse_float(r.get("稅後淨利"))
        op_margin = (op_inc / rev * 100.0) if (pd.notna(rev) and rev > 0 and pd.notna(op_inc)) else np.nan
        net_margin = (net_inc / rev * 100.0) if (pd.notna(rev) and rev > 0 and pd.notna(net_inc)) else np.nan
        core_ratio, non_op_warn = _compute_core_profit_metrics(op_inc, non_op_inc, net_inc)
        year = str(r.get("Year", "")).strip()
        quarter = str(r.get("季別", "")).strip()
        inc_rows.append(
            {
                "code": code,
                "industry_inc": str(r.get("產業別", "")).strip(),
                "fin_period": f"{year}Q{quarter}" if year and quarter else "",
                "eps": parse_float(r.get("基本每股盈餘")),
                "op_margin": op_margin,
                "net_margin": net_margin,
                "core_profit_ratio": core_ratio,
                "non_op_warning": non_op_warn,
            }
        )
    df_inc = pd.DataFrame(inc_rows).drop_duplicates(subset=["code"])

    df_inst = _parse_tpex_inst(raw.get("tpex_inst"))
    df_margin = _parse_tpex_margin(raw.get("tpex_margin"))

    if df_day.empty:
        return pd.DataFrame()

    df = df_day.merge(df_val, on="code", how="left")
    df = df.merge(df_info, on="code", how="left")
    df = df.merge(df_rev, on="code", how="left")
    df = df.merge(df_inc, on="code", how="left")
    df = df.merge(df_inst, on="code", how="left")
    df = df.merge(df_margin, on="code", how="left")

    df["market"] = "上櫃"
    df["ticker_yf"] = df["code"] + ".TWO"
    df["name"] = df["name"].fillna(df["name_day"]).fillna(df["name_info"]).fillna("")
    df["industry"] = df["industry_rev"].fillna(df["industry_inc"]).replace("", "其他").fillna("其他")
    return df


def _ensure_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in STRING_COLUMNS:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).str.strip()
    return out


def _finalize_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """計算衍生指標（市值、隱含 ROE、同業本益比中位數、景氣循環標記）並整理欄位。"""
    if df.empty:
        return df

    df = df.copy()
    df = df[df["close"].notna() & (df["close"] > 0)].copy()

    # 市值（億元）
    shares = df["issued_shares"].where(df["issued_shares"] > 0, df["paid_in_capital"] / 10.0)
    df["market_cap_b"] = (shares * df["close"]) / 1e8

    # 成交額（百萬元）與成交張數
    df["daily_turnover_m"] = df["trade_value"] / 1e6
    df["volume_lots"] = df["volume_shares"] / 1000.0

    # 隱含 TTM ROE (%) = (PB / PE) * 100
    valid_roe = (df["pe"] > 0) & (df["pb"] > 0)
    df["implied_roe"] = np.where(valid_roe, (df["pb"] / df["pe"]) * 100.0, np.nan)

    # 景氣循環與金融產業標記（估值強化 P/B）
    df["is_cyclical"] = df["industry"].isin(CYCLICAL_INDUSTRIES)

    # 金融保險業損益結構不同，不誤觸「業外依賴」警訊
    df.loc[df["industry"] == "金融保險業", "non_op_warning"] = False
    df["non_op_warning"] = df["non_op_warning"].fillna(False).astype(bool)

    # 同產業本益比中位數與相對同業倍數
    valid_pe_mask = (df["pe"] > 0) & (df["pe"] <= 150)
    ind_pe_med = (
        df.loc[valid_pe_mask]
        .groupby("industry")["pe"]
        .median()
        .to_dict()
    )
    df["industry_pe_median"] = df["industry"].map(ind_pe_med)
    df["pe_vs_industry"] = np.where(
        (df["pe"] > 0) & (df["industry_pe_median"] > 0),
        df["pe"] / df["industry_pe_median"],
        np.nan,
    )

    # 法人買賣超占當日成交量比例 (%)，用於跨市值公平評分
    df["inst_vol_ratio"] = np.where(
        df["volume_lots"] > 0,
        (df["inst_total_lots"] / df["volume_lots"]) * 100.0,
        np.nan,
    )

    numeric_cols = [
        "pe", "pb", "dividend_yield", "implied_roe", "op_margin", "net_margin",
        "core_profit_ratio", "rev_mom", "rev_yoy", "cum_rev_yoy",
        "industry_pe_median", "pe_vs_industry",
        "foreign_net_lots", "trust_net_lots", "dealer_net_lots", "inst_total_lots",
        "inst_vol_ratio", "margin_balance_lots", "margin_change_lots", "margin_util_pct",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    cols = [
        "code",
        "name",
        "market",
        "industry",
        "is_cyclical",
        "ticker_yf",
        "close",
        "change",
        "change_pct",
        "volume_lots",
        "daily_turnover_m",
        "market_cap_b",
        "pe",
        "industry_pe_median",
        "pe_vs_industry",
        "pb",
        "dividend_yield",
        "implied_roe",
        "eps",
        "op_margin",
        "net_margin",
        "core_profit_ratio",
        "non_op_warning",
        "rev_mom",
        "rev_yoy",
        "cum_rev_yoy",
        "foreign_net_lots",
        "trust_net_lots",
        "dealer_net_lots",
        "inst_total_lots",
        "inst_vol_ratio",
        "margin_balance_lots",
        "margin_change_lots",
        "margin_util_pct",
        "rev_ym",
        "fin_period",
        "trade_date",
    ]
    existing_cols = [c for c in cols if c in df.columns]
    df = _ensure_string_columns(df[existing_cols])
    df = df.drop_duplicates(subset=["code"]).sort_values("code").reset_index(drop=True)
    return df


def fetch_tw_market_snapshot(
    force_refresh: bool = False,
    cache: LocalCache | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """取得全台股上市櫃（TWSE + TPEx）基本面、日行情與三大法人／融資籌碼整合資料表。"""
    cache = cache or LocalCache()
    if not force_refresh:
        cached_df, cached_meta = cache.get_dataframe(
            CACHE_KEY_MARKET_SNAPSHOT, MARKET_SNAPSHOT_TTL_SECONDS
        )
        if cached_df is not None and not cached_df.empty:
            cached_df = _ensure_string_columns(cached_df)
            cached_meta = cached_meta or {}
            cached_meta["from_cache"] = True
            return cached_df, cached_meta

    raw: dict[str, Any] = {}
    errors: dict[str, str] = {}
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=8) as executor:
        future_map = {executor.submit(_fetch_endpoint, url): key for key, url in ENDPOINTS.items()}
        for future in as_completed(future_map):
            key = future_map[future]
            try:
                raw[key] = future.result()
            except Exception as exc:
                raw[key] = []
                errors[key] = str(exc)

    df_twse = _build_twse_frame(raw)
    df_tpex = _build_tpex_frame(raw)
    frames = [f for f in (df_twse, df_tpex) if not f.empty]

    if not frames:
        stale_df, stale_meta = cache.get_dataframe(CACHE_KEY_MARKET_SNAPSHOT, ttl_seconds=30 * 86400)
        if stale_df is not None and not stale_df.empty:
            stale_df = _ensure_string_columns(stale_df)
            stale_meta = stale_meta or {}
            stale_meta["from_cache"] = True
            stale_meta["warning"] = f"官方 API 暫時無法連線，已載入舊快取。錯誤: {errors}"
            return stale_df, stale_meta
        raise RuntimeError(f"無法取得證交所/櫃買中心資料，請檢查網路連線。錯誤明細: {errors}")

    combined = _finalize_snapshot(pd.concat(frames, ignore_index=True))
    meta = {
        "from_cache": False,
        "fetched_at": time.time(),
        "elapsed_sec": round(time.time() - t0, 2),
        "total_stocks": int(len(combined)),
        "twse_count": int((combined["market"] == "上市").sum()),
        "tpex_count": int((combined["market"] == "上櫃").sum()),
        "latest_trade_date": str(combined["trade_date"].dropna().max()) if "trade_date" in combined else "",
        "latest_rev_ym": str(combined["rev_ym"].dropna().max()) if "rev_ym" in combined else "",
        "errors": errors,
    }
    cache.set_dataframe(CACHE_KEY_MARKET_SNAPSHOT, combined, meta)
    return combined, meta

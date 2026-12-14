"""個股深度籌碼面（三大法人連買、融資變化）、3~5年本益比/淨值比河流圖、毛利率與買進前快速檢核表模組。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from screener.cache import LocalCache
from screener.config import HISTORY_CACHE_TTL_SECONDS
from screener.market_history import fetch_stock_history

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 TWStockScreener/2.0"}


def _fetch_finmind(dataset: str, stock_id: str, start_date: str) -> pd.DataFrame:
    """呼叫 FinMind 免費公開 API 並回傳 DataFrame。"""
    params = {
        "dataset": dataset,
        "data_id": str(stock_id).strip(),
        "start_date": start_date,
    }
    resp = requests.get(FINMIND_URL, params=params, headers=REQUEST_HEADERS, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    data = payload.get("data", []) if isinstance(payload, dict) else []
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)


def _calc_streak(series: pd.Series) -> int:
    """計算序列尾端連續正值（連買天數，正數）或連續負值（連賣天數，負數）。"""
    vals = [float(v) for v in series.dropna().tolist()]
    if not vals:
        return 0
    last = vals[-1]
    if last == 0:
        return 0
    sign = 1 if last > 0 else -1
    streak = 0
    for v in reversed(vals):
        if (sign > 0 and v > 0) or (sign < 0 and v < 0):
            streak += 1
        else:
            break
    return sign * streak


def _describe_valuation_zone(pct: float) -> str:
    if pd.isna(pct):
        return "資料不足"
    if pct <= 25:
        return "歷史便宜區（安全邊際高）"
    if pct <= 45:
        return "歷史合理偏低"
    if pct <= 65:
        return "歷史合理區間"
    if pct <= 85:
        return "歷史偏貴區"
    return "歷史昂貴過熱區"


def fetch_pe_pb_river_data(
    code: str,
    ticker_yf: str,
    years: int = 4,
    cache: LocalCache | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    取得個股近 3~5 年每日歷史本益比（PE）、股價淨值比（PB）與股價，計算本益比河流圖帶狀區間。
    """
    cache = cache or LocalCache()
    cache_key = f"finmind_per:{code}:{years}y"
    start_date = (datetime.now() - timedelta(days=years * 365)).strftime("%Y-%m-%d")

    per_df, _ = cache.get_dataframe(cache_key, HISTORY_CACHE_TTL_SECONDS)
    if per_df is None or per_df.empty:
        try:
            per_df = _fetch_finmind("TaiwanStockPER", code, start_date)
            if not per_df.empty:
                cache.set_dataframe(cache_key, per_df, {"code": code})
        except Exception:
            per_df = pd.DataFrame()

    if per_df is None or per_df.empty or "date" not in per_df.columns:
        return pd.DataFrame(), {}

    per_df = per_df.copy()
    per_df["date"] = pd.to_datetime(per_df["date"])
    for col in ("PER", "PBR", "dividend_yield"):
        if col in per_df.columns:
            per_df[col] = pd.to_numeric(per_df[col], errors="coerce")
    per_df = per_df.sort_values("date").drop_duplicates(subset=["date"], keep="last")

    # 取得對應 5 年期歷史收盤價，反推滾動 TTM EPS 以繪製本益比河流圖
    price_df = fetch_stock_history(ticker_yf, period="5y", cache=cache)
    if not price_df.empty:
        p = price_df[["Close"]].reset_index()
        p.columns = ["date", "Close"]
        p["date"] = pd.to_datetime(p["date"]).dt.tz_localize(None)
        merged = pd.merge(per_df, p, on="date", how="inner").sort_values("date")
    else:
        merged = per_df.copy()
        merged["Close"] = np.nan

    valid_pe = merged["PER"][(merged["PER"] > 0) & (merged["PER"] <= 120)].dropna()
    valid_pb = merged["PBR"][(merged["PBR"] > 0) & (merged["PBR"] <= 50)].dropna()

    summary: dict[str, Any] = {
        "years_covered": round((merged["date"].max() - merged["date"].min()).days / 365.0, 1)
        if len(merged) >= 2
        else 0.0,
        "data_points": int(len(merged)),
    }

    if len(valid_pe) >= 20:
        q10, q25, q50, q75, q90 = np.percentile(valid_pe, [10, 25, 50, 75, 90])
        curr_pe = float(merged["PER"].dropna().iloc[-1]) if merged["PER"].notna().any() else np.nan
        pe_pct = float((valid_pe <= curr_pe).mean() * 100.0) if pd.notna(curr_pe) and curr_pe > 0 else np.nan
        summary.update(
            {
                "current_pe": curr_pe,
                "pe_q10": round(float(q10), 1),
                "pe_q25": round(float(q25), 1),
                "pe_q50": round(float(q50), 1),
                "pe_q75": round(float(q75), 1),
                "pe_q90": round(float(q90), 1),
                "pe_hist_pct": round(pe_pct, 1) if pd.notna(pe_pct) else np.nan,
                "pe_zone": _describe_valuation_zone(pe_pct),
            }
        )
        # 反推 TTM EPS 並建立 5 條河流帶（使用中位數平滑避免單日除權息跳動）
        valid_eps = np.where((merged["PER"] > 0) & (merged["Close"] > 0), merged["Close"] / merged["PER"], np.nan)
        ttm_eps = pd.Series(valid_eps, index=merged.index).rolling(5, min_periods=1).median()
        merged["ttm_eps"] = ttm_eps
        merged["river_10"] = ttm_eps * q10
        merged["river_25"] = ttm_eps * q25
        merged["river_50"] = ttm_eps * q50
        merged["river_75"] = ttm_eps * q75
        merged["river_90"] = ttm_eps * q90

    if len(valid_pb) >= 20:
        pb_q25, pb_q50, pb_q75 = np.percentile(valid_pb, [25, 50, 75])
        curr_pb = float(merged["PBR"].dropna().iloc[-1]) if merged["PBR"].notna().any() else np.nan
        pb_pct = float((valid_pb <= curr_pb).mean() * 100.0) if pd.notna(curr_pb) and curr_pb > 0 else np.nan
        summary.update(
            {
                "current_pb": curr_pb,
                "pb_q25": round(float(pb_q25), 2),
                "pb_q50": round(float(pb_q50), 2),
                "pb_q75": round(float(pb_q75), 2),
                "pb_hist_pct": round(pb_pct, 1) if pd.notna(pb_pct) else np.nan,
                "pb_zone": _describe_valuation_zone(pb_pct),
            }
        )

    return merged.reset_index(drop=True), summary


def fetch_stock_chip_history(
    code: str,
    days: int = 65,
    cache: LocalCache | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    取得個股近 60 天三大法人每日買賣超（張）與融資餘額走勢，計算連買天數與散戶融資發散警訊。
    """
    cache = cache or LocalCache()
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    inst_key = f"finmind_inst:{code}:{days}d"
    margin_key = f"finmind_margin:{code}:{days}d"

    inst_raw, _ = cache.get_dataframe(inst_key, HISTORY_CACHE_TTL_SECONDS)
    margin_raw, _ = cache.get_dataframe(margin_key, HISTORY_CACHE_TTL_SECONDS)

    def _load_inst() -> pd.DataFrame:
        try:
            df = _fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", code, start_date)
            if not df.empty:
                cache.set_dataframe(inst_key, df, {"code": code})
            return df
        except Exception:
            return pd.DataFrame()

    def _load_margin() -> pd.DataFrame:
        try:
            df = _fetch_finmind("TaiwanStockMarginPurchaseShortSale", code, start_date)
            if not df.empty:
                cache.set_dataframe(margin_key, df, {"code": code})
            return df
        except Exception:
            return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_inst = ex.submit(_load_inst) if (inst_raw is None or inst_raw.empty) else None
        f_margin = ex.submit(_load_margin) if (margin_raw is None or margin_raw.empty) else None
        if f_inst is not None:
            inst_raw = f_inst.result()
        if f_margin is not None:
            margin_raw = f_margin.result()

    summary: dict[str, Any] = {}

    # 整理三大法人每日淨買賣超（張）
    inst_daily = pd.DataFrame()
    if inst_raw is not None and not inst_raw.empty and {"date", "name", "buy", "sell"}.issubset(inst_raw.columns):
        df_i = inst_raw.copy()
        df_i["net_lots"] = (pd.to_numeric(df_i["buy"], errors="coerce") - pd.to_numeric(df_i["sell"], errors="coerce")) / 1000.0
        # 歸類：外資（含外資自營）、投信、自營商（自行＋避險）
        def _map_role(name: str) -> str:
            n = str(name)
            if "Foreign" in n:
                return "foreign_lots"
            if "Investment_Trust" in n:
                return "trust_lots"
            if "Dealer" in n:
                return "dealer_lots"
            return "other"

        df_i["role"] = df_i["name"].apply(_map_role)
        piv = df_i.pivot_table(index="date", columns="role", values="net_lots", aggfunc="sum", fill_value=0.0)
        for col in ("foreign_lots", "trust_lots", "dealer_lots"):
            if col not in piv.columns:
                piv[col] = 0.0
        piv["total_inst_lots"] = piv["foreign_lots"] + piv["trust_lots"] + piv["dealer_lots"]
        inst_daily = piv[["foreign_lots", "trust_lots", "dealer_lots", "total_inst_lots"]].reset_index()
        inst_daily["date"] = pd.to_datetime(inst_daily["date"])
        inst_daily = inst_daily.sort_values("date").reset_index(drop=True)

        summary.update(
            {
                "foreign_5d_lots": round(float(inst_daily["foreign_lots"].tail(5).sum()), 1),
                "foreign_10d_lots": round(float(inst_daily["foreign_lots"].tail(10).sum()), 1),
                "foreign_streak": _calc_streak(inst_daily["foreign_lots"]),
                "trust_5d_lots": round(float(inst_daily["trust_lots"].tail(5).sum()), 1),
                "trust_10d_lots": round(float(inst_daily["trust_lots"].tail(10).sum()), 1),
                "trust_streak": _calc_streak(inst_daily["trust_lots"]),
                "inst_5d_lots": round(float(inst_daily["total_inst_lots"].tail(5).sum()), 1),
            }
        )

    # 整理融資餘額日走勢（張）
    margin_daily = pd.DataFrame()
    if margin_raw is not None and not margin_raw.empty and "MarginPurchaseTodayBalance" in margin_raw.columns:
        df_m = margin_raw.copy()
        df_m["date"] = pd.to_datetime(df_m["date"])
        df_m["margin_balance"] = pd.to_numeric(df_m["MarginPurchaseTodayBalance"], errors="coerce")
        df_m["short_balance"] = pd.to_numeric(df_m.get("ShortSaleTodayBalance"), errors="coerce")
        margin_daily = df_m[["date", "margin_balance", "short_balance"]].sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

        if len(margin_daily) >= 2:
            curr_m = float(margin_daily["margin_balance"].iloc[-1])
            prev5_m = float(margin_daily["margin_balance"].iloc[max(0, len(margin_daily) - 6)])
            prev20_m = float(margin_daily["margin_balance"].iloc[max(0, len(margin_daily) - 21)])
            chg_5d = curr_m - prev5_m
            chg_20d_pct = ((curr_m / prev20_m) - 1.0) * 100.0 if prev20_m > 0 else np.nan
            summary.update(
                {
                    "margin_balance": round(curr_m, 0),
                    "margin_5d_chg_lots": round(chg_5d, 0),
                    "margin_20d_chg_pct": round(chg_20d_pct, 1) if pd.notna(chg_20d_pct) else np.nan,
                }
            )

    return inst_daily, margin_daily, summary


def fetch_stock_gross_margin(
    ticker_yf: str,
    cache: LocalCache | None = None,
) -> dict[str, Any]:
    """從 Yahoo Finance 取得個股最新毛利率與近 4 季毛利率變化趨勢（上升 / 穩定 / 下滑）。"""
    cache = cache or LocalCache()
    cache_key = f"yf_gm:{ticker_yf}"
    cached_df, cached_meta = cache.get_dataframe(cache_key, HISTORY_CACHE_TTL_SECONDS * 2)
    if cached_meta is not None and "gross_margin_pct" in cached_meta:
        return cached_meta

    result: dict[str, Any] = {
        "gross_margin_pct": np.nan,
        "gm_trend": "未知",
        "gm_quarters": [],
    }
    try:
        t = yf.Ticker(ticker_yf)
        info = t.info or {}
        gm = info.get("grossMargins")
        if gm is not None:
            result["gross_margin_pct"] = round(float(gm) * 100.0, 2)

        q_inc = t.quarterly_income_stmt
        if q_inc is not None and not q_inc.empty:
            gp_row = None
            rev_row = None
            for idx_name in q_inc.index:
                low = str(idx_name).lower()
                if low == "gross profit":
                    gp_row = q_inc.loc[idx_name]
                elif low == "total revenue":
                    rev_row = q_inc.loc[idx_name]
            if gp_row is not None and rev_row is not None:
                gm_series = (gp_row / rev_row * 100.0).dropna()
                # 按時間由舊到新排序
                gm_series = gm_series.sort_index().tail(4)
                if not gm_series.empty:
                    q_list = [
                        {"quarter": str(dt)[:10], "gm": round(float(v), 2)}
                        for dt, v in gm_series.items()
                    ]
                    result["gm_quarters"] = q_list
                    if pd.isna(result["gross_margin_pct"]):
                        result["gross_margin_pct"] = q_list[-1]["gm"]
                    if len(q_list) >= 2:
                        diff = q_list[-1]["gm"] - q_list[0]["gm"]
                        if diff >= 1.0:
                            result["gm_trend"] = "上升"
                        elif diff <= -1.0:
                            result["gm_trend"] = "下滑"
                        else:
                            result["gm_trend"] = "穩定"
    except Exception:
        pass

    cache.set_dataframe(cache_key, pd.DataFrame({"k": [1]}), result)
    return result


def build_prebuy_checklist(
    stock: pd.Series,
    tech_summary: dict[str, Any],
    river_summary: dict[str, Any],
    chip_summary: dict[str, Any],
    gm_summary: dict[str, Any],
) -> tuple[list[dict[str, str]], str]:
    """
    建立「買進前快速檢核表」（基本面、估值面、技術面、籌碼面）與綜合診斷結論。
    回傳 (檢核表列清單, 總結語)。
    """
    rows: list[dict[str, str]] = []
    pass_cnt = 0
    warn_cnt = 0

    # ---------- 1. 基本面：公司有賺錢嗎？ ----------
    f_pos: list[str] = []
    f_neg: list[str] = []

    rev_yoy = stock.get("rev_yoy")
    cum_yoy = stock.get("cum_rev_yoy")
    if pd.notna(cum_yoy):
        if cum_yoy >= 10:
            f_pos.append(f"累計營收年增 {cum_yoy:+.1f}%")
        elif cum_yoy <= -15:
            f_neg.append(f"累計營收大幅衰退 {cum_yoy:+.1f}%")
    if pd.notna(rev_yoy) and rev_yoy <= -20:
        f_neg.append(f"單月營收年減 {rev_yoy:+.1f}%")

    roe = stock.get("implied_roe")
    if pd.notna(roe):
        if roe >= 15:
            f_pos.append(f"ROE {roe:.1f}%（≥15% 優質體質）")
        elif roe < 5:
            f_neg.append(f"ROE 偏低（{roe:.1f}%）")

    core_ratio = stock.get("core_profit_ratio")
    non_op_warn = bool(stock.get("non_op_warning", False))
    if non_op_warn:
        f_neg.append(f"獲利高度依賴業外（本業占比僅 {core_ratio:.0f}%）" if pd.notna(core_ratio) else "獲利恐依賴業外")
    elif pd.notna(core_ratio) and core_ratio >= 75:
        f_pos.append(f"本業獲利占比 {core_ratio:.0f}%（獲利紮實）")

    gm_pct = gm_summary.get("gross_margin_pct")
    gm_trend = gm_summary.get("gm_trend", "未知")
    if pd.notna(gm_pct):
        if gm_trend in {"上升", "穩定"}:
            f_pos.append(f"毛利率 {gm_pct:.1f}%（趨勢{gm_trend}）")
        elif gm_trend == "下滑":
            f_neg.append(f"毛利率 {gm_pct:.1f}%（近季下滑）")
        elif gm_pct >= 20.0:
            f_pos.append(f"毛利率 {gm_pct:.1f}%")

    if f_neg and not f_pos:
        f_status = "🔴 避雷警訊"
        warn_cnt += 1
    elif f_neg:
        f_status = "🟡 留意警訊"
    elif len(f_pos) >= 2:
        f_status = "🟢 正向達標"
        pass_cnt += 1
    else:
        f_status = "🟡 中性觀察"

    rows.append(
        {
            "分析面向": "1. 基本面",
            "核心問題": "公司本業有賺錢嗎？",
            "檢核狀態": f_status,
            "正向訊號": "；".join(f_pos) if f_pos else "基本獲利維持水準",
            "避雷警訊": "；".join(f_neg) if f_neg else "無明顯業外或衰退警訊",
        }
    )

    # ---------- 2. 估值面：現在買划算嗎？（強制搭配 P/E + P/B） ----------
    v_pos: list[str] = []
    v_neg: list[str] = []
    is_cyclical = bool(stock.get("is_cyclical", False))
    pe = stock.get("pe")
    pb = stock.get("pb")
    pe_pct = river_summary.get("pe_hist_pct")
    pb_pct = river_summary.get("pb_hist_pct")
    pe_vs_ind = stock.get("pe_vs_industry")

    if pd.notna(pe_pct):
        if pe_pct <= 45:
            v_pos.append(f"本益比位於近 4 年 {pe_pct:.0f}% 低檔區（PE {pe:.1f} 倍）")
        elif pe_pct >= 80:
            v_neg.append(f"本益比位於近 4 年 {pe_pct:.0f}% 歷史高檔（偏貴）")
    elif pd.notna(pe):
        if 0 < pe <= 15:
            v_pos.append(f"本益比 {pe:.1f} 倍偏低")
        elif pe >= 35:
            v_neg.append(f"本益比 {pe:.1f} 倍偏高")

    if pd.notna(pe_vs_ind):
        if pe_vs_ind <= 0.9:
            v_pos.append(f"低於同業中位數（相對同業 {pe_vs_ind:.2f} 倍）")
        elif pe_vs_ind >= 1.5:
            v_neg.append(f"明顯高於同業本益比（{pe_vs_ind:.2f} 倍）")

    # 強制搭配 P/B 評估，景氣循環股與金融股特別強調
    if pd.notna(pb):
        pb_label = "景氣循環/金融股須重看 P/B：" if is_cyclical else "搭配 P/B 檢核："
        if pd.notna(pb_pct):
            if pb_pct <= 45:
                v_pos.append(f"{pb_label}PB {pb:.2f} 倍（近 4 年 {pb_pct:.0f}% 低檔）")
            elif pb_pct >= 80:
                v_neg.append(f"{pb_label}PB {pb:.2f} 倍（近 4 年 {pb_pct:.0f}% 高檔）")
            else:
                v_pos.append(f"{pb_label}PB {pb:.2f} 倍（歷史 {pb_pct:.0f}% 合理區）")
        else:
            if pb <= 1.5:
                v_pos.append(f"{pb_label}PB {pb:.2f} 倍具淨值保護")
            elif is_cyclical and pb >= 3.0:
                v_neg.append(f"{pb_label}PB {pb:.2f} 倍偏高")

    if v_neg and not v_pos:
        v_status = "🔴 估值過熱"
        warn_cnt += 1
    elif v_neg:
        v_status = "🟡 估值中性偏高"
    elif v_pos:
        v_status = "🟢 具備安全邊際"
        pass_cnt += 1
    else:
        v_status = "🟡 中性觀察"

    rows.append(
        {
            "分析面向": "2. 估值面",
            "核心問題": "現在買划算嗎？（PE＋PB）",
            "檢核狀態": v_status,
            "正向訊號": "；".join(v_pos) if v_pos else "估值介於歷史中位附近",
            "避雷警訊": "；".join(v_neg) if v_neg else "未見過度樂觀泡沫訊號",
        }
    )

    # ---------- 3. 技術面：趨勢站對邊嗎？ ----------
    t_pos: list[str] = []
    t_neg: list[str] = []
    if tech_summary:
        above_ma20 = bool(tech_summary.get("above_ma20", False))
        above_ma60 = bool(tech_summary.get("above_ma60", False))
        ma60_up = bool(tech_summary.get("ma60_slope_up", False))
        ma_score = tech_summary.get("ma_alignment_score")
        climax_black = bool(tech_summary.get("high_vol_black_bar", False))
        pullback_ok = bool(tech_summary.get("support_pullback_calm", False))

        if above_ma60 and ma60_up:
            t_pos.append("站穩季線 60MA 且季線向上")
        elif not above_ma60 and not ma60_up:
            t_neg.append("跌破季線 60MA 且季線下彎（避開接刀子）")
        elif not above_ma60:
            t_neg.append("目前位於季線 60MA 之下")

        if pd.notna(ma_score) and ma_score >= 80:
            t_pos.append(f"均線多頭排列（{ma_score:.0f} 分）")
        if pullback_ok:
            t_pos.append("回測月線/季線支撐且量縮止穩")
        if climax_black:
            t_neg.append("高檔爆巨量收黑（留意短線出貨賣壓）")
        if above_ma20 and not t_pos:
            t_pos.append("站上月線 20MA")

    if t_neg and not t_pos:
        t_status = "🔴 趨勢偏空/警訊"
        warn_cnt += 1
    elif t_neg:
        t_status = "🟡 震盪整理"
    elif t_pos:
        t_status = "🟢 趨勢站對邊"
        pass_cnt += 1
    else:
        t_status = "🟡 尚無 K 線資料"

    rows.append(
        {
            "分析面向": "3. 技術面",
            "核心問題": "趨勢站對邊嗎？",
            "檢核狀態": t_status,
            "正向訊號": "；".join(t_pos) if t_pos else "待站穩均線確認轉強",
            "避雷警訊": "；".join(t_neg) if t_neg else "未出現破季線下彎或高檔爆量黑K",
        }
    )

    # ---------- 4. 籌碼面：誰在買這檔股？ ----------
    c_pos: list[str] = []
    c_neg: list[str] = []
    f_5d = chip_summary.get("foreign_5d_lots")
    f_streak = chip_summary.get("foreign_streak", 0)
    tr_5d = chip_summary.get("trust_5d_lots")
    tr_streak = chip_summary.get("trust_streak", 0)
    inst_5d = chip_summary.get("inst_5d_lots")
    m_20d_pct = chip_summary.get("margin_20d_chg_pct")
    ret_20d = tech_summary.get("ret_20d") if tech_summary else np.nan

    if f_streak >= 2 and (pd.isna(f_5d) or f_5d > 0):
        c_pos.append(f"外資連 {f_streak} 日買超（近5日 {f_5d:+,.0f} 張）")
    elif pd.notna(f_5d) and f_5d > 0:
        c_pos.append(f"外資近5日累計買超 {f_5d:+,.0f} 張")
    elif f_streak <= -3:
        c_neg.append(f"外資連 {abs(f_streak)} 日賣超（近5日 {f_5d:+,.0f} 張）")
    elif pd.notna(f_5d) and f_5d < -500:
        c_neg.append(f"外資近5日累計賣超 {f_5d:+,.0f} 張")

    if tr_streak >= 2 and (pd.isna(tr_5d) or tr_5d > 0):
        c_pos.append(f"投信連 {tr_streak} 日買超（近5日 {tr_5d:+,.0f} 張）")
    elif pd.notna(tr_5d) and tr_5d > 0:
        c_pos.append(f"投信近5日累計買超 {tr_5d:+,.0f} 張")
    elif tr_streak <= -3:
        c_neg.append(f"投信連 {abs(tr_streak)} 日賣超（近5日 {tr_5d:+,.0f} 張）")
    elif pd.notna(tr_5d) and tr_5d < -300:
        c_neg.append(f"投信近5日累計賣超 {tr_5d:+,.0f} 張")

    if pd.notna(inst_5d) and inst_5d < -1000 and not c_neg:
        c_neg.append(f"三大法人近5日累計賣超 {inst_5d:+,.0f} 張")

    # 散戶融資背離警訊：股價沒漲但融資大增
    if pd.notna(m_20d_pct):
        if m_20d_pct >= 12.0 and (pd.isna(ret_20d) or ret_20d <= 2.0):
            c_neg.append(f"股價未漲但近20日融資暴增 {m_20d_pct:+.1f}%（籌碼凌亂發散）")
        elif m_20d_pct <= -5.0:
            c_pos.append(f"近20日融資減少 {m_20d_pct:+.1f}%（籌碼沉澱安定）")

    if c_neg and not c_pos:
        c_status = "🔴 籌碼轉弱/發散"
        warn_cnt += 1
    elif c_neg:
        c_status = "🟡 土洋對作/留意融資"
    elif c_pos:
        c_status = "🟢 法人偏多認同"
        pass_cnt += 1
    else:
        c_status = "🟡 籌碼中性"

    rows.append(
        {
            "分析面向": "4. 籌碼面",
            "核心問題": "誰在買這檔股？",
            "檢核狀態": c_status,
            "正向訊號": "；".join(c_pos) if c_pos else "近期法人進出平穩",
            "避雷警訊": "；".join(c_neg) if c_neg else "無法人連續倒貨或融資暴增警訊",
        }
    )

    if pass_cnt >= 3 and warn_cnt == 0:
        verdict = f"🟢 **四面向檢核優秀（{pass_cnt}/4 正向達標、0 避雷警訊）**：基本面、估值、趨勢與籌碼同步共振，具備良好進場評估條件。"
    elif warn_cnt >= 2:
        verdict = f"🔴 **觸發多項避雷警訊（{warn_cnt} 項紅燈）**：建議保守觀望，避免在基本面衰退、估值過熱或籌碼發散時急於進場。"
    else:
        verdict = f"🟡 **綜合評估中性偏審慎（{pass_cnt}/4 達標、{warn_cnt} 項警訊）**：建議逐項檢視下方警訊，等待較佳位階或法人轉買訊號。"

    return rows, verdict

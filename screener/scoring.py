"""台股五因子量化評分、風險過濾漏斗與亮點／避雷標籤引擎。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from screener.config import FactorWeights, RiskFilterConfig


@dataclass
class ScreeningResult:
    """選股結果封裝：包含排序後的股票清單與每一步過濾漏斗統計。"""

    ranked_df: pd.DataFrame
    funnel: list[tuple[str, int]]
    has_technicals: bool
    has_chips: bool


def _percentile_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """將序列轉換為 0~100 截面百分位分數（天然抗極端離群值）。"""
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=s.index)
    if len(valid) == 1:
        return pd.Series(np.where(s.notna(), 50.0, np.nan), index=s.index)
    return s.rank(pct=True, ascending=higher_is_better, method="average") * 100.0


def _rsi_health_score(rsi: pd.Series) -> pd.Series:
    """RSI 健康多頭區評分（55~70 最佳，避免 >80 嚴重過熱追高）。"""
    s = pd.to_numeric(rsi, errors="coerce")
    ideal = 62.0
    dist = (s - ideal).abs()
    score = (100.0 - dist * 2.2).clip(lower=10.0, upper=100.0)
    score = np.where(s > 80.0, np.maximum(10.0, score - (s - 80.0) * 2.5), score)
    return pd.Series(score, index=s.index).where(s.notna(), np.nan)


def _weighted_row_average(
    components: list[tuple[pd.Series, float]],
    index: pd.Index,
) -> pd.Series:
    """對多個因子分數進行缺值友善的加權平均。"""
    num = pd.Series(0.0, index=index, dtype=float)
    den = pd.Series(0.0, index=index, dtype=float)

    for series, weight in components:
        valid_mask = series.notna()
        num = num + series.fillna(0.0) * weight
        den = den + np.where(valid_mask, weight, 0.0)

    return pd.Series(np.where(den > 0, num / den, np.nan), index=index)


def apply_risk_filters(
    df: pd.DataFrame,
    filters: RiskFilterConfig,
) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """依序執行母體鎖定、流動性、本業獲利品質、估值、籌碼與技術面風險過濾，並回傳漏斗紀錄。"""
    if df.empty:
        return df.copy(), [("原始股票池", 0)]

    cur = df.copy()
    funnel: list[tuple[str, int]] = [("全市場上市櫃普通股", len(cur))]

    # 0. 若啟用「台灣前 N 大權值股」，先依上市市值排序鎖定母體
    if filters.top_twse_mcap_n and filters.top_twse_mcap_n > 0:
        cur = (
            cur[cur["market"] == "上市"]
            .dropna(subset=["market_cap_b"])
            .nlargest(filters.top_twse_mcap_n, "market_cap_b")
        )
        funnel.append((f"限定台灣前 {filters.top_twse_mcap_n} 大權值股（上市市值）", len(cur)))

    # 1. 市場別與產業別
    if filters.markets and not filters.top_twse_mcap_n:
        cur = cur[cur["market"].isin(filters.markets)]
    if filters.industries:
        cur = cur[cur["industry"].isin(filters.industries)]
    if filters.industries or not filters.top_twse_mcap_n:
        funnel.append(("市場 / 產業篩選後", len(cur)))

    if not filters.bypass_fundamental_filters:
        # 2. 股價與流動性門檻
        cur = cur[
            (cur["close"] >= filters.min_price)
            & (cur["close"] <= filters.max_price)
            & (cur["daily_turnover_m"].fillna(0.0) >= filters.min_daily_turnover_m)
            & (cur["market_cap_b"].fillna(0.0) >= filters.min_market_cap_b)
        ]
        funnel.append(("股價 / 流動性 / 市值門檻後", len(cur)))

        # 3. 獲利與本業品質門檻（過濾虧損股與業外灌水股）
        if filters.require_profitable:
            cur = cur[
                (cur["pe"].notna() & (cur["pe"] > 0))
                & (cur["eps"].isna() | (cur["eps"] > 0))
            ]
        if filters.min_implied_roe > 0:
            cur = cur[cur["implied_roe"].notna() & (cur["implied_roe"] >= filters.min_implied_roe)]
        if filters.min_op_margin > -999:
            cur = cur[cur["op_margin"].isna() | (cur["op_margin"] >= filters.min_op_margin)]
        if filters.min_core_profit_ratio > 0 and "core_profit_ratio" in cur.columns:
            # 金融保險業或缺值保留，一般產業要求本業獲利占比達標
            is_fin = cur["industry"] == "金融保險業"
            cur = cur[is_fin | cur["core_profit_ratio"].isna() | (cur["core_profit_ratio"] >= filters.min_core_profit_ratio)]
        funnel.append(("獲利 / ROE / 本業品質過濾後", len(cur)))

        # 4. 估值（PE＋PB）與營收成長門檻
        if filters.max_pe > 0:
            cur = cur[cur["pe"].isna() | (cur["pe"] <= filters.max_pe)]
        if filters.max_pb > 0:
            cur = cur[cur["pb"].isna() | ((cur["pb"] > 0) & (cur["pb"] <= filters.max_pb))]
        if filters.min_dividend_yield > 0:
            cur = cur[cur["dividend_yield"].fillna(0.0) >= filters.min_dividend_yield]
        if filters.min_cum_rev_yoy > -999:
            cur = cur[cur["cum_rev_yoy"].isna() | (cur["cum_rev_yoy"] >= filters.min_cum_rev_yoy)]
        funnel.append(("估值（PE/PB）/ 股息 / 營收過濾後", len(cur)))

        # 5. 籌碼面硬性條件（選填：要求法人買超）
        if filters.require_inst_net_buy and "inst_total_lots" in cur.columns:
            cur = cur[cur["inst_total_lots"].notna() & (cur["inst_total_lots"] > 0)]
            funnel.append(("三大法人買超篩選後", len(cur)))

    # 6. 技術面風控（已載入技術指標時套用）
    has_tech = "ma_alignment_score" in cur.columns and cur["ma_alignment_score"].notna().any()
    if has_tech:
        if filters.require_above_ma60 and "above_ma60" in cur.columns:
            cur = cur[cur["above_ma60"] == True]  # noqa: E712
        if filters.max_volatility_60d > 0 and "volatility_60d" in cur.columns:
            cur = cur[
                cur["volatility_60d"].isna()
                | (cur["volatility_60d"] <= filters.max_volatility_60d)
            ]
        funnel.append(("技術面趨勢與波動率風控後", len(cur)))

    return cur.reset_index(drop=True), funnel


def _assign_grade(score: float) -> str:
    if pd.isna(score):
        return "-"
    if score >= 85:
        return "S"
    if score >= 75:
        return "A+"
    if score >= 65:
        return "A"
    if score >= 55:
        return "B+"
    if score >= 45:
        return "B"
    return "C"


def _build_highlights(row: pd.Series) -> str:
    tags: list[str] = []
    if bool(row.get("non_op_warning", False)):
        tags.append("⚠️業外偏高")
    if pd.notna(row.get("implied_roe")) and row["implied_roe"] >= 15:
        tags.append("ROE≥15%")
    if pd.notna(row.get("core_profit_ratio")) and row["core_profit_ratio"] >= 85 and not bool(row.get("non_op_warning", False)):
        tags.append("本業紮實")
    if pd.notna(row.get("dividend_yield")) and row["dividend_yield"] >= 4.5:
        tags.append("高殖利率")
    if pd.notna(row.get("pe_vs_industry")) and row["pe_vs_industry"] <= 0.85:
        tags.append("低於同業PE")
    elif pd.notna(row.get("pe")) and 0 < row["pe"] <= 15:
        tags.append("低本益比")
    if (
        pd.notna(row.get("rev_yoy"))
        and row["rev_yoy"] >= 15
        and pd.notna(row.get("rev_mom"))
        and row["rev_mom"] > 0
    ):
        tags.append("營收雙增")
    elif pd.notna(row.get("cum_rev_yoy")) and row["cum_rev_yoy"] >= 20:
        tags.append("累計高成長")
    if pd.notna(row.get("trust_net_lots")) and row["trust_net_lots"] >= 100:
        tags.append("投信買超")
    elif pd.notna(row.get("inst_total_lots")) and row["inst_total_lots"] >= 500:
        tags.append("法人買超")
    if pd.notna(row.get("ma_alignment_score")) and row["ma_alignment_score"] >= 80:
        tags.append("均線多頭")
    if pd.notna(row.get("volatility_60d")) and row["volatility_60d"] <= 28:
        tags.append("低波動")
    return " / ".join(tags[:4]) if tags else "均衡達標"


def score_and_rank_stocks(
    df: pd.DataFrame,
    weights: FactorWeights,
    filters: RiskFilterConfig,
) -> ScreeningResult:
    """
    執行完整五因子量化選股（品質、成長、估值 PE+PB、技術動能、籌碼面）：
    - 景氣循環與金融產業自動強化 P/B 股價淨值比權重，避免單看本益比誤判
    - 本業獲利占比納入品質評分並標記業外依賴警訊
    - 籌碼面整合外資、投信、三大法人合計買賣超與融資使用率
    """
    filtered, funnel = apply_risk_filters(df, filters)
    has_tech = (
        "ma_alignment_score" in filtered.columns
        and filtered["ma_alignment_score"].notna().any()
    )
    has_chips = (
        "inst_total_lots" in filtered.columns
        and filtered["inst_total_lots"].notna().any()
    )

    if filtered.empty:
        return ScreeningResult(
            ranked_df=filtered,
            funnel=funnel,
            has_technicals=has_tech,
            has_chips=has_chips,
        )

    out = filtered.copy()

    # 1. 基本面品質分數（0~100）：ROE、營益率、淨利率、本業獲利占比、EPS
    q_roe = _percentile_score(out["implied_roe"], higher_is_better=True)
    q_opm = _percentile_score(out["op_margin"], higher_is_better=True)
    q_npm = _percentile_score(out["net_margin"], higher_is_better=True)
    q_eps = _percentile_score(out["eps"], higher_is_better=True)
    quality_parts = [(q_roe, 0.35), (q_opm, 0.25), (q_npm, 0.15), (q_eps, 0.10)]
    if "core_profit_ratio" in out.columns and out["core_profit_ratio"].notna().any():
        # 超過 100% 截斷避免業外虧損反而拉高分母
        q_core = _percentile_score(out["core_profit_ratio"].clip(upper=100.0), higher_is_better=True)
        quality_parts.append((q_core, 0.15))
    out["score_quality"] = _weighted_row_average(quality_parts, out.index)

    # 2. 成長動能分數（0~100）
    g_cum = _percentile_score(out["cum_rev_yoy"], higher_is_better=True)
    g_yoy = _percentile_score(out["rev_yoy"], higher_is_better=True)
    g_mom = _percentile_score(out["rev_mom"], higher_is_better=True)
    out["score_growth"] = _weighted_row_average(
        [(g_cum, 0.45), (g_yoy, 0.35), (g_mom, 0.20)],
        out.index,
    )

    # 3. 估值與股息分數（0~100）：PE + 同業相對 PE + PB + 殖利率
    # 針對景氣循環與金融產業自動加重 PB 權重（不可單看本益比！）
    valid_pe = out["pe"].where(out["pe"] > 0, np.nan)
    valid_pb = out["pb"].where(out["pb"] > 0, np.nan)
    v_pe = _percentile_score(valid_pe, higher_is_better=False)
    v_pb = _percentile_score(valid_pb, higher_is_better=False)
    v_dy = _percentile_score(out["dividend_yield"], higher_is_better=True)
    v_rel_pe = (
        _percentile_score(out["pe_vs_industry"], higher_is_better=False)
        if "pe_vs_industry" in out.columns and out["pe_vs_industry"].notna().any()
        else pd.Series(np.nan, index=out.index)
    )

    val_normal = _weighted_row_average(
        [(v_pe, 0.30), (v_rel_pe, 0.15), (v_pb, 0.25), (v_dy, 0.30)],
        out.index,
    )
    val_cyclical = _weighted_row_average(
        [(v_pe, 0.15), (v_rel_pe, 0.05), (v_pb, 0.50), (v_dy, 0.30)],
        out.index,
    )
    is_cyc = out["is_cyclical"].fillna(False) if "is_cyclical" in out.columns else pd.Series(False, index=out.index)
    out["score_valuation"] = np.where(is_cyc, val_cyclical, val_normal)

    # 4. 技術面動能與風控分數（0~100）
    if has_tech:
        m_ma = pd.to_numeric(out["ma_alignment_score"], errors="coerce")
        m_ret60 = _percentile_score(out["ret_60d"], higher_is_better=True)
        m_high = _percentile_score(out["dist_52w_high"], higher_is_better=True)
        m_rsi = _rsi_health_score(out["rsi_14"])
        m_vol = _percentile_score(out["volatility_60d"], higher_is_better=False)
        out["score_momentum"] = _weighted_row_average(
            [(m_ma, 0.30), (m_ret60, 0.20), (m_high, 0.15), (m_rsi, 0.15), (m_vol, 0.20)],
            out.index,
        )
    else:
        out["score_momentum"] = np.nan

    # 5. 籌碼面分數（0~100）：三大法人買賣超占量比、外資/投信動向、低融資使用率與融資沉澱
    if has_chips:
        c_inst_ratio = _percentile_score(out.get("inst_vol_ratio", pd.Series(np.nan, index=out.index)), higher_is_better=True)
        c_foreign = _percentile_score(out.get("foreign_net_lots", pd.Series(np.nan, index=out.index)), higher_is_better=True)
        c_trust = _percentile_score(out.get("trust_net_lots", pd.Series(np.nan, index=out.index)), higher_is_better=True)
        c_m_util = _percentile_score(out.get("margin_util_pct", pd.Series(np.nan, index=out.index)), higher_is_better=False)
        c_m_chg = _percentile_score(out.get("margin_change_lots", pd.Series(np.nan, index=out.index)), higher_is_better=False)
        out["score_chips"] = _weighted_row_average(
            [(c_inst_ratio, 0.35), (c_foreign, 0.20), (c_trust, 0.20), (c_m_util, 0.15), (c_m_chg, 0.10)],
            out.index,
        )
    else:
        out["score_chips"] = np.nan

    # 綜合五因子總分（缺值自動歸一化權重）
    w = weights.normalized()
    pillar_components = [
        (out["score_quality"], w["quality"]),
        (out["score_growth"], w["growth"]),
        (out["score_valuation"], w["valuation"]),
    ]
    if has_tech:
        pillar_components.append((out["score_momentum"], w["momentum"]))
    if has_chips:
        pillar_components.append((out["score_chips"], w["chips"]))

    out["total_score"] = _weighted_row_average(pillar_components, out.index).round(1)
    for col in ["score_quality", "score_growth", "score_valuation", "score_momentum", "score_chips"]:
        out[col] = out[col].round(1)

    out["grade"] = out["total_score"].apply(_assign_grade)
    out["highlights"] = out.apply(_build_highlights, axis=1)

    out = out.sort_values(
        by=["total_score", "daily_turnover_m"],
        ascending=[False, False],
    ).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))

    return ScreeningResult(
        ranked_df=out,
        funnel=funnel,
        has_technicals=has_tech,
        has_chips=has_chips,
    )


def screen_high_pe_low_pb_gems(
    df: pd.DataFrame,
    min_pe: float = 20.0,
    max_pe: float = 120.0,
    max_pb: float = 1.8,
    min_op_margin: float = 5.0,
    min_core_profit_ratio: float = 60.0,
    min_cum_rev_yoy: float = 5.0,
    min_daily_turnover_m: float = 15.0,
    min_market_cap_b: float = 20.0,
    min_price: float = 10.0,
    require_inst_buy: bool = False,
) -> pd.DataFrame:
    """
    專為「高本益比 ＋ 低淨值比 ＋ 基本面極佳（績優轉機／價值修復股）」設計的篩選與評分引擎。

    投資邏輯：
    - 過去四季獲利處於谷底或剛復甦，使歷史本益比（PE）偏高
    - 但股價淨值比（PB）仍低，具備淨資產安全邊際
    - 同時本業營業利益率佳、本業獲利占比高（非靠業外）、營收明顯正成長，代表基本面強勁好轉
    """
    if df.empty:
        return pd.DataFrame()

    cur = df.copy()
    is_fin = cur["industry"] == "金融保險業"

    mask = (
        cur["close"].notna()
        & (cur["close"] >= min_price)
        & cur["pe"].notna()
        & (cur["pe"] >= min_pe)
        & (cur["pe"] <= max_pe)
        & cur["pb"].notna()
        & (cur["pb"] > 0)
        & (cur["pb"] <= max_pb)
        & (cur["daily_turnover_m"].fillna(0.0) >= min_daily_turnover_m)
        & (cur["market_cap_b"].fillna(0.0) >= min_market_cap_b)
        & (cur["eps"].isna() | (cur["eps"] > 0))
        & (cur["op_margin"].fillna(-999.0) >= min_op_margin)
        & (
            cur["cum_rev_yoy"].fillna(-999.0) >= min_cum_rev_yoy
        )
    )

    if "core_profit_ratio" in cur.columns and min_core_profit_ratio > 0:
        mask &= is_fin | cur["core_profit_ratio"].isna() | (cur["core_profit_ratio"] >= min_core_profit_ratio)

    if require_inst_buy and "inst_total_lots" in cur.columns:
        mask &= cur["inst_total_lots"].notna() & (cur["inst_total_lots"] > 0)

    out = cur[mask].copy()
    if out.empty:
        return out

    # 專屬評分（0~100）：低PB安全邊際 30% ＋ 本業基本面強度 35% ＋ 營收成長動能 25% ＋ 配息與法人籌碼 10%
    s_pb = _percentile_score(out["pb"], higher_is_better=False)

    s_opm = _percentile_score(out["op_margin"], higher_is_better=True)
    s_npm = _percentile_score(out["net_margin"], higher_is_better=True)
    s_core = (
        _percentile_score(out["core_profit_ratio"].clip(upper=100.0), higher_is_better=True)
        if "core_profit_ratio" in out.columns
        else pd.Series(np.nan, index=out.index)
    )
    s_fundamental = _weighted_row_average([(s_opm, 0.45), (s_npm, 0.25), (s_core, 0.30)], out.index)

    s_cum = _percentile_score(out["cum_rev_yoy"], higher_is_better=True)
    s_yoy = _percentile_score(out["rev_yoy"], higher_is_better=True)
    s_mom = _percentile_score(out["rev_mom"], higher_is_better=True)
    s_growth = _weighted_row_average([(s_cum, 0.50), (s_yoy, 0.35), (s_mom, 0.15)], out.index)

    s_dy = _percentile_score(out["dividend_yield"], higher_is_better=True)
    s_inst = (
        _percentile_score(out["inst_vol_ratio"], higher_is_better=True)
        if "inst_vol_ratio" in out.columns and out["inst_vol_ratio"].notna().any()
        else pd.Series(np.nan, index=out.index)
    )
    s_bonus = _weighted_row_average([(s_dy, 0.60), (s_inst, 0.40)], out.index)

    out["gem_score"] = _weighted_row_average(
        [(s_pb, 0.30), (s_fundamental, 0.35), (s_growth, 0.25), (s_bonus, 0.10)],
        out.index,
    ).round(1)
    out["gem_grade"] = out["gem_score"].apply(_assign_grade)

    def _gem_reason(r: pd.Series) -> str:
        parts: list[str] = [f"低PB({r['pb']:.2f})"]
        if pd.notna(r.get("op_margin")) and r["op_margin"] >= 10:
            parts.append(f"高營益率({r['op_margin']:.1f}%)")
        elif pd.notna(r.get("op_margin")):
            parts.append(f"營益率{r['op_margin']:.1f}%")
        if pd.notna(r.get("core_profit_ratio")) and r["core_profit_ratio"] >= 80:
            parts.append("本業紮實")
        if pd.notna(r.get("rev_yoy")) and r["rev_yoy"] >= 20:
            parts.append(f"月營收+{r['rev_yoy']:.0f}%")
        elif pd.notna(r.get("cum_rev_yoy")) and r["cum_rev_yoy"] >= 15:
            parts.append(f"累計營收+{r['cum_rev_yoy']:.0f}%")
        if pd.notna(r.get("dividend_yield")) and r["dividend_yield"] >= 3.5:
            parts.append(f"殖利率{r['dividend_yield']:.1f}%")
        if pd.notna(r.get("inst_total_lots")) and r["inst_total_lots"] > 0:
            parts.append("法人買超")
        return " / ".join(parts[:4])

    out["buy_reason"] = out.apply(_gem_reason, axis=1)
    out = out.sort_values(by=["gem_score", "cum_rev_yoy"], ascending=[False, False]).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


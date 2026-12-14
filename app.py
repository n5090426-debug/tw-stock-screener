"""台股五因子量化選股系統 — Streamlit 互動儀表板（含籌碼面、本益比河流圖與買進前快速檢核表）。"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from screener.cache import LocalCache
from screener.charts import (
    create_candlestick_chart,
    create_chip_flow_chart,
    create_factor_radar_chart,
    create_industry_bar_chart,
    create_pe_river_chart,
    create_scatter_overview,
)
from screener.chips_and_valuation import (
    build_prebuy_checklist,
    fetch_pe_pb_river_data,
    fetch_stock_chip_history,
    fetch_stock_gross_margin,
)
from screener.config import FactorWeights, RiskFilterConfig, STRATEGY_PRESETS
from screener.market_history import fetch_batch_technicals, fetch_stock_history, summarize_technicals
from screener.scoring import score_and_rank_stocks, screen_high_pe_low_pb_gems
from screener.tw_data import fetch_tw_market_snapshot

st.set_page_config(
    page_title="台股五因子量化選股系統",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.55rem; }
    @media (max-width: 768px) {
        .block-container { padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 0.9rem; }
        h1 { font-size: 1.55rem !important; }
        h2, h3 { font-size: 1.2rem !important; }
        div[data-testid="stMetricValue"] { font-size: 1.25rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _apply_preset_to_state(preset_key: str) -> None:
    preset = STRATEGY_PRESETS[preset_key]
    st.session_state["w_quality"] = int(preset.weights.quality)
    st.session_state["w_growth"] = int(preset.weights.growth)
    st.session_state["w_valuation"] = int(preset.weights.valuation)
    st.session_state["w_momentum"] = int(preset.weights.momentum)
    st.session_state["w_chips"] = int(preset.weights.chips)

    f = preset.filters
    st.session_state["f_min_price"] = float(f.min_price)
    st.session_state["f_min_turnover"] = float(f.min_daily_turnover_m)
    st.session_state["f_min_mcap"] = float(f.min_market_cap_b)
    st.session_state["f_profitable"] = bool(f.require_profitable)
    st.session_state["f_min_core_ratio"] = float(f.min_core_profit_ratio)
    st.session_state["f_max_pe"] = float(f.max_pe)
    st.session_state["f_max_pb"] = float(f.max_pb)
    st.session_state["f_min_dy"] = float(f.min_dividend_yield)
    st.session_state["f_min_roe"] = float(f.min_implied_roe)
    st.session_state["f_min_opm"] = float(f.min_op_margin)
    st.session_state["f_min_cum_yoy"] = float(f.min_cum_rev_yoy)
    st.session_state["f_inst_buy"] = bool(f.require_inst_net_buy)
    st.session_state["f_above_ma60"] = bool(f.require_above_ma60)
    st.session_state["f_max_vol"] = float(f.max_volatility_60d)


def _init_session_state() -> None:
    if "preset_key" not in st.session_state or "w_chips" not in st.session_state:
        st.session_state["preset_key"] = "balanced"
        _apply_preset_to_state("balanced")
    if "tech_df" not in st.session_state:
        st.session_state["tech_df"] = pd.DataFrame()
    if "force_market_refresh" not in st.session_state:
        st.session_state["force_market_refresh"] = False
    if "refresh_token" not in st.session_state:
        st.session_state["refresh_token"] = 0


@st.cache_data(ttl=1800, show_spinner=False)
def _load_market_data(refresh_token: int) -> tuple[pd.DataFrame, dict]:
    force = refresh_token > 0 and st.session_state.get("force_market_refresh", False)
    return fetch_tw_market_snapshot(force_refresh=force, cache=LocalCache())


def _format_timestamp(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def main() -> None:
    _init_session_state()

    st.title("📈 台股五因子量化選股系統")
    st.caption(
        "整合「基本面（本業品質／ROE／毛利率）＋估值（PE 河流圖＋PB 搭配）＋技術面（均線／KD）＋籌碼面（三大法人／融資）」，內建個股「買進前快速檢核表」。"
    )

    with st.spinner("正在載入全台股上市櫃官方基本面與三大法人／融資資料..."):
        try:
            raw_df, market_meta = _load_market_data(st.session_state["refresh_token"])
            st.session_state["force_market_refresh"] = False
        except Exception as exc:
            st.error(f"資料載入失敗：{exc}")
            st.stop()

    if market_meta.get("warning"):
        st.warning(market_meta["warning"])

    # ===================== 側邊欄：策略與風險過濾控制台 =====================
    with st.sidebar:
        st.header("⚙️ 選股策略設定")

        preset_keys = list(STRATEGY_PRESETS.keys())
        selected_preset = st.selectbox(
            "策略範本（一鍵套用建議參數）",
            options=preset_keys,
            format_func=lambda k: STRATEGY_PRESETS[k].name,
            key="preset_key",
            on_change=lambda: _apply_preset_to_state(st.session_state["preset_key"]),
        )
        st.caption(STRATEGY_PRESETS[selected_preset].description)

        st.divider()
        st.subheader("1. 五大構面權重")
        w_quality = st.slider("基本面品質（ROE / 營益率 / 本業占比）", 0, 100, key="w_quality")
        w_growth = st.slider("成長動能（單月 / 累計營收 YoY）", 0, 100, key="w_growth")
        w_valuation = st.slider("估值與股息（PE / 同業PE / PB / 殖利率）", 0, 100, key="w_valuation")
        w_momentum = st.slider("技術面趨勢（均線 / 報酬 / 低波動）", 0, 100, key="w_momentum")
        w_chips = st.slider("籌碼面（外資 / 投信買超 / 融資安定）", 0, 100, key="w_chips")

        weights = FactorWeights(
            quality=float(w_quality),
            growth=float(w_growth),
            valuation=float(w_valuation),
            momentum=float(w_momentum),
            chips=float(w_chips),
        )
        nw = weights.normalized()
        st.caption(
            f"有效比例：品質 {nw['quality']*100:.0f}%｜成長 {nw['growth']*100:.0f}%｜"
            f"估值 {nw['valuation']*100:.0f}%｜技術 {nw['momentum']*100:.0f}%｜籌碼 {nw['chips']*100:.0f}%"
        )

        st.divider()
        st.subheader("2. 選股範圍與風險過濾")

        only_top50 = st.toggle(
            "🏆 僅看台灣前 50 大權值股",
            value=False,
            key="f_only_top50",
            help="依證交所最新市值動態鎖定上市前 50 大權值股（台積電、聯發科、鴻海、台達電、金控龍頭等）。",
        )
        rank_all_top50 = False
        if only_top50:
            rank_all_top50 = st.checkbox(
                "顯示全部 50 檔完整排名（跳過下方基本面門檻）",
                value=False,
                key="f_rank_all_top50",
                help="勾選後不依 PE/殖利率/ROE 剔除任何權值股，直接針對全部 50 檔依五因子評分排序比較。",
            )

        markets = st.multiselect(
            "市場別",
            options=["上市", "上櫃"],
            default=["上市"] if only_top50 else ["上市", "上櫃"],
            disabled=only_top50,
        )
        all_industries = sorted(raw_df["industry"].dropna().unique().tolist())
        selected_industries = st.multiselect(
            "限定產業別（留空＝全產業）",
            options=all_industries,
            default=[],
        )

        with st.expander("💧 流動性與股本門檻", expanded=False):
            min_price = st.number_input("最低股價（元）", min_value=1.0, max_value=1000.0, step=5.0, key="f_min_price")
            min_turnover = st.number_input("最低日成交金額（百萬元）", min_value=0.0, max_value=5000.0, step=10.0, key="f_min_turnover")
            min_mcap = st.number_input("最低市值（億元）", min_value=0.0, max_value=5000.0, step=10.0, key="f_min_mcap")

        with st.expander("💰 基本面本業品質與估值（PE＋PB）", expanded=True):
            require_profitable = st.checkbox("排除虧損股（PE > 0 且 EPS > 0）", key="f_profitable")
            min_core_ratio = st.slider(
                "最低本業獲利占比（%）",
                0.0,
                100.0,
                step=5.0,
                key="f_min_core_ratio",
                help="排除獲利主要來自賣地、匯兌等「業外一次性收益」的公司（金融股自動豁免）。",
            )
            min_roe = st.slider("最低隱含 ROE（%）", 0.0, 40.0, step=1.0, key="f_min_roe")
            min_opm = st.slider("最低營業利益率（%）", -20.0, 40.0, step=1.0, key="f_min_opm")
            max_pe = st.slider("本益比 PE 上限", 5.0, 100.0, step=1.0, key="f_max_pe")
            max_pb = st.slider("股價淨值比 PB 上限", 0.5, 20.0, step=0.5, key="f_max_pb")
            min_dy = st.slider("最低現金殖利率（%）", 0.0, 12.0, step=0.5, key="f_min_dy")
            min_cum_yoy = st.slider("最低累計營收年增率（%）", -50.0, 100.0, step=5.0, key="f_min_cum_yoy")

        with st.expander("🏦 籌碼面與技術面風控", expanded=False):
            require_inst_buy = st.checkbox("僅保留最新日三大法人合計買超", key="f_inst_buy")
            require_above_ma60 = st.checkbox("僅保留站上季線（60MA）標的（需精算技術面）", key="f_above_ma60")
            max_vol = st.slider("60日年化波動率上限（%）", 15.0, 120.0, step=5.0, key="f_max_vol")

        filters = RiskFilterConfig(
            markets=tuple(markets),
            industries=tuple(selected_industries),
            top_twse_mcap_n=50 if only_top50 else None,
            bypass_fundamental_filters=bool(only_top50 and rank_all_top50),
            min_price=float(min_price),
            min_daily_turnover_m=float(min_turnover),
            min_market_cap_b=float(min_mcap),
            require_profitable=bool(require_profitable),
            min_core_profit_ratio=float(min_core_ratio),
            max_pe=float(max_pe),
            max_pb=float(max_pb),
            min_dividend_yield=float(min_dy),
            min_implied_roe=float(min_roe),
            min_op_margin=float(min_opm),
            min_cum_rev_yoy=float(min_cum_yoy),
            require_inst_net_buy=bool(require_inst_buy),
            require_above_ma60=bool(require_above_ma60),
            max_volatility_60d=float(max_vol),
        )

        st.divider()
        st.subheader("3. 資料來源與快取")
        src_tag = "本地 SQLite 快取" if market_meta.get("from_cache") else "即時抓取官方 API"
        st.caption(
            f"狀態：{src_tag}\n\n"
            f"行情日期：{market_meta.get('latest_trade_date', '-')}｜營收年月：{market_meta.get('latest_rev_ym', '-')}\n\n"
            f"更新時間：{_format_timestamp(market_meta.get('cached_at') or market_meta.get('fetched_at'))}"
        )
        if st.button("🔄 重新抓取全市場官方資料", width="stretch"):
            st.session_state["force_market_refresh"] = True
            st.session_state["refresh_token"] += 1
            st.cache_data.clear()
            st.rerun()

    # ===================== 合併技術面並執行五因子選股 =====================
    working_df = raw_df.copy()
    if only_top50:
        working_df = (
            working_df[working_df["market"] == "上市"]
            .dropna(subset=["market_cap_b"])
            .nlargest(50, "market_cap_b")
            .copy()
        )
    tech_df: pd.DataFrame = st.session_state["tech_df"]
    if not tech_df.empty:
        working_df = working_df.merge(tech_df, on="ticker_yf", how="left")
        if (
            st.session_state.get("only_with_tech", True)
            and working_df["ma_alignment_score"].notna().any()
        ):
            working_df = working_df[working_df["ma_alignment_score"].notna()].copy()

    result = score_and_rank_stocks(working_df, weights=weights, filters=filters)
    ranked_df = result.ranked_df

    # ===================== 第二階段：技術面精算觸發列 =====================
    with st.container(border=True):
        c1, c2, c3 = st.columns([3.2, 1.3, 1.5])
        with c1:
            if result.has_technicals:
                covered = int(ranked_df["ma_alignment_score"].notna().sum()) if not ranked_df.empty else 0
                st.markdown(
                    f"✅ **已完成五因子完整評分**（排行榜中有 **{covered}/{len(ranked_df)}** 檔含均線趨勢、9日 KD、RSI、波動率與法人籌碼）"
                )
                st.checkbox(
                    "僅顯示已完成技術面精算之標的（確保五因子同基準公平比較）",
                    value=st.session_state.get("only_with_tech", True),
                    key="only_with_tech",
                )
            else:
                st.markdown(
                    "⚡ **目前已完成全市場「品質＋成長＋估值(PE/PB)＋法人籌碼」評分**。點右側按鈕可批次計算前 N 檔 1 年期均線趨勢與波動率！"
                )
        with c2:
            top_n_options = [50, 30] if only_top50 else [30, 60, 100, 150]
            default_idx = 0 if only_top50 else 1
            tech_top_n = st.selectbox(
                "精算檔數",
                options=top_n_options,
                index=default_idx,
                label_visibility="collapsed",
                format_func=lambda n: "針對全部前 50 大權值股計算技術面" if (only_top50 and n == 50) else f"針對前 {n} 名計算技術面",
            )
        with c3:
            run_tech_btn = st.button(
                "🚀 加入技術面趨勢精算",
                type="primary",
                width="stretch",
                disabled=ranked_df.empty,
            )

    if run_tech_btn and not ranked_df.empty:
        base_filters = RiskFilterConfig(
            markets=filters.markets,
            industries=filters.industries,
            top_twse_mcap_n=filters.top_twse_mcap_n,
            bypass_fundamental_filters=filters.bypass_fundamental_filters,
            min_price=filters.min_price,
            max_price=filters.max_price,
            min_daily_turnover_m=filters.min_daily_turnover_m,
            min_market_cap_b=filters.min_market_cap_b,
            require_profitable=filters.require_profitable,
            min_core_profit_ratio=filters.min_core_profit_ratio,
            max_pe=filters.max_pe,
            max_pb=filters.max_pb,
            min_dividend_yield=filters.min_dividend_yield,
            min_implied_roe=filters.min_implied_roe,
            min_op_margin=filters.min_op_margin,
            min_cum_rev_yoy=filters.min_cum_rev_yoy,
            require_inst_net_buy=filters.require_inst_net_buy,
            require_above_ma60=False,
            max_volatility_60d=999.0,
        )
        base_res = score_and_rank_stocks(raw_df, weights=weights, filters=base_filters)
        target_tickers = base_res.ranked_df["ticker_yf"].head(tech_top_n).tolist()

        prog = st.progress(0.0, text="準備下載歷史 K 線資料...")
        new_tech = fetch_batch_technicals(
            target_tickers,
            period="1y",
            cache=LocalCache(),
            progress_callback=lambda p, msg: prog.progress(min(max(p, 0.0), 1.0), text=msg),
        )
        prog.empty()

        if not new_tech.empty:
            if not st.session_state["tech_df"].empty:
                merged_tech = pd.concat([st.session_state["tech_df"], new_tech], ignore_index=True)
                merged_tech = merged_tech.drop_duplicates(subset=["ticker_yf"], keep="last")
                st.session_state["tech_df"] = merged_tech
            else:
                st.session_state["tech_df"] = new_tech
            st.rerun()
        else:
            st.warning("未能取得技術面資料，請確認網路連線後再試。")

    # ===================== 頂部 KPI 摘要 =====================
    k1, k2, k3, k4, k5 = st.columns(5)
    if only_top50:
        k1.metric("選股母體", "台灣前 50 大", help="依上市市值即時取前 50 大權值股")
    else:
        k1.metric("全市場掃描家數", f"{len(raw_df):,} 檔")
    k2.metric("符合條件入選", f"{len(ranked_df):,} 檔")
    if not ranked_df.empty:
        k3.metric("入選中位 PE / PB", f"{ranked_df['pe'].median():.1f} / {ranked_df['pb'].median():.2f}")
        k4.metric("入選平均殖利率", f"{ranked_df['dividend_yield'].mean():.2f}%")
        k5.metric("入選平均隱含 ROE", f"{ranked_df['implied_roe'].mean():.1f}%")
    else:
        k3.metric("入選中位 PE / PB", "-")
        k4.metric("入選平均殖利率", "-")
        k5.metric("入選平均隱含 ROE", "-")

    # ===================== 主功能分頁 =====================
    tab_rank, tab_gems, tab_detail, tab_insights, tab_guide = st.tabs(
        [
            "🏆 選股排行榜",
            "💎 高PE低PB績優股",
            "✅ 個股診斷・河流圖・買進檢核",
            "📊 市場洞察與漏斗",
            "📖 選股邏輯與檢核說明",
        ]
    )

    # ---------- Tab 1: 選股排行榜 ----------
    with tab_rank:
        if ranked_df.empty:
            st.warning("目前篩選條件較嚴格，沒有股票同時符合所有條件。請適度放寬左側門檻（例如降低本業占比或提高本益比上限）。")
        else:
            search_col, export_col = st.columns([3, 1])
            with search_col:
                keyword = st.text_input(
                    "快速搜尋排行榜（輸入代碼、名稱、產業或亮點標籤）",
                    placeholder="例如：2330、台積電、投信買超、ROE≥15%、半導體...",
                ).strip()
            view_df = ranked_df.copy()
            if keyword:
                mask = (
                    view_df["code"].astype(str).str.contains(keyword, case=False, na=False)
                    | view_df["name"].astype(str).str.contains(keyword, case=False, na=False)
                    | view_df["industry"].astype(str).str.contains(keyword, case=False, na=False)
                    | view_df["highlights"].astype(str).str.contains(keyword, case=False, na=False)
                )
                view_df = view_df[mask]

            display_cols = [
                "rank",
                "code",
                "name",
                "market",
                "industry",
                "grade",
                "total_score",
                "highlights",
                "close",
                "change_pct",
                "market_cap_b",
                "pe",
                "pe_vs_industry",
                "pb",
                "dividend_yield",
                "implied_roe",
                "core_profit_ratio",
                "op_margin",
                "rev_yoy",
                "cum_rev_yoy",
                "foreign_net_lots",
                "trust_net_lots",
                "inst_total_lots",
                "margin_change_lots",
                "score_quality",
                "score_growth",
                "score_valuation",
                "score_chips",
            ]
            if result.has_technicals:
                display_cols.extend(
                    ["score_momentum", "ma_alignment_score", "ret_60d", "rsi_14", "k9", "volatility_60d"]
                )

            existing_display = [c for c in display_cols if c in view_df.columns]
            table_df = view_df[existing_display].copy()

            rename_map = {
                "rank": "排名",
                "code": "代號",
                "name": "名稱",
                "market": "市場",
                "industry": "產業別",
                "grade": "評級",
                "total_score": "總分",
                "highlights": "亮點／警訊",
                "close": "收盤價",
                "change_pct": "漲跌幅(%)",
                "market_cap_b": "市值(億)",
                "pe": "本益比",
                "pe_vs_industry": "相對同業PE",
                "pb": "淨值比PB",
                "dividend_yield": "殖利率(%)",
                "implied_roe": "隱含ROE(%)",
                "core_profit_ratio": "本業占比(%)",
                "op_margin": "營益率(%)",
                "rev_yoy": "月營收YoY(%)",
                "cum_rev_yoy": "累計營收YoY(%)",
                "foreign_net_lots": "外資(張)",
                "trust_net_lots": "投信(張)",
                "inst_total_lots": "三大法人(張)",
                "margin_change_lots": "融資增減(張)",
                "score_quality": "品質分",
                "score_growth": "成長分",
                "score_valuation": "估值分",
                "score_chips": "籌碼分",
                "score_momentum": "技術分",
                "ma_alignment_score": "均線多頭分",
                "ret_60d": "60日報酬(%)",
                "rsi_14": "RSI14",
                "k9": "K9",
                "volatility_60d": "60日波動(%)",
            }
            table_zh = table_df.rename(columns=rename_map)

            with export_col:
                st.write("")
                st.write("")
                csv_bytes = table_zh.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 匯出 CSV（Excel 相容）",
                    data=csv_bytes,
                    file_name=f"tw_stock_screener_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.dataframe(
                table_zh,
                width="stretch",
                height=560,
                hide_index=True,
                column_config={
                    "總分": st.column_config.ProgressColumn("總分", min_value=0, max_value=100, format="%.1f"),
                    "收盤價": st.column_config.NumberColumn(format="%.2f"),
                    "漲跌幅(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "市值(億)": st.column_config.NumberColumn(format="%.1f"),
                    "本益比": st.column_config.NumberColumn(format="%.1f"),
                    "相對同業PE": st.column_config.NumberColumn(format="%.2fx", help="< 1.0 代表比同產業中位數便宜"),
                    "淨值比PB": st.column_config.NumberColumn(format="%.2f"),
                    "殖利率(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "隱含ROE(%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "本業占比(%)": st.column_config.NumberColumn(format="%.0f%%"),
                    "營益率(%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "月營收YoY(%)": st.column_config.NumberColumn(format="%+.1f%%"),
                    "累計營收YoY(%)": st.column_config.NumberColumn(format="%+.1f%%"),
                    "外資(張)": st.column_config.NumberColumn(format="%+.0f"),
                    "投信(張)": st.column_config.NumberColumn(format="%+.0f"),
                    "三大法人(張)": st.column_config.NumberColumn(format="%+.0f"),
                    "融資增減(張)": st.column_config.NumberColumn(format="%+.0f"),
                    "60日報酬(%)": st.column_config.NumberColumn(format="%+.1f%%"),
                    "60日波動(%)": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

    # ---------- Tab 2: 💎 高PE低PB＋強基本面績優股專區 ----------
    with tab_gems:
        st.subheader("💎 高本益比 ＋ 低淨值比 ＋ 強基本面（績優轉機／價值修復股）")
        st.caption(
            "專為尋找「過去四季獲利剛走出谷底使本益比（PE）偏高，但股價淨值比（PB）仍低、下檔有淨資產保護，且本業營益率高、本業獲利紮實、營收強勁成長」的潛力轉機買點標的。"
        )

        gc1, gc2, gc3, gc4, gc5, gc6 = st.columns(6)
        with gc1:
            g_min_pe = st.number_input("最低本益比 PE", min_value=10.0, max_value=80.0, value=20.0, step=2.0, key="g_min_pe")
        with gc2:
            g_max_pb = st.number_input("最高淨值比 PB", min_value=0.5, max_value=4.0, value=1.8, step=0.1, key="g_max_pb")
        with gc3:
            g_min_opm = st.number_input("最低營益率 (%)", min_value=0.0, max_value=40.0, value=5.0, step=1.0, key="g_min_opm")
        with gc4:
            g_min_core = st.number_input("最低本業占比 (%)", min_value=0.0, max_value=100.0, value=60.0, step=5.0, key="g_min_core")
        with gc5:
            g_min_cum_yoy = st.number_input("最低累計營收YoY (%)", min_value=-20.0, max_value=100.0, value=5.0, step=5.0, key="g_min_cum_yoy")
        with gc6:
            g_min_turn = st.number_input("最低日成交額(百萬)", min_value=0.0, max_value=500.0, value=15.0, step=5.0, key="g_min_turn")

        g_opt1, g_opt2 = st.columns([2, 3])
        with g_opt1:
            g_only_inst = st.checkbox("僅顯示最新日三大法人買超標的", value=False, key="g_only_inst")
        with g_opt2:
            g_scope_top50 = st.checkbox("僅在台灣前 50 大權值股中尋找", value=bool(only_top50), key="g_scope_top50")

        gem_source = raw_df.copy()
        if g_scope_top50:
            gem_source = (
                gem_source[gem_source["market"] == "上市"]
                .dropna(subset=["market_cap_b"])
                .nlargest(50, "market_cap_b")
            )

        gem_df = screen_high_pe_low_pb_gems(
            gem_source,
            min_pe=float(g_min_pe),
            max_pe=120.0,
            max_pb=float(g_max_pb),
            min_op_margin=float(g_min_opm),
            min_core_profit_ratio=float(g_min_core),
            min_cum_rev_yoy=float(g_min_cum_yoy),
            min_daily_turnover_m=float(g_min_turn),
            min_market_cap_b=20.0,
            min_price=10.0,
            require_inst_buy=bool(g_only_inst),
        )

        if gem_df.empty:
            st.warning("目前條件下沒有符合「高本益比＋低淨值比＋強基本面」的標的，可嘗試調高「最高淨值比 PB」（如 2.0）或調降「最低營益率／累計營收 YoY」。")
        else:
            gk1, gk2, gk3, gk4 = st.columns(4)
            gk1.metric("符合條件家數", f"{len(gem_df)} 檔")
            gk2.metric("平均股價淨值比 PB", f"{gem_df['pb'].mean():.2f} 倍")
            gk3.metric("平均營業利益率", f"{gem_df['op_margin'].mean():.1f}%")
            gk4.metric("平均累計營收 YoY", f"{gem_df['cum_rev_yoy'].mean():+.1f}%")

            gem_cols = [
                "rank",
                "code",
                "name",
                "market",
                "industry",
                "gem_grade",
                "gem_score",
                "buy_reason",
                "close",
                "change_pct",
                "pe",
                "pb",
                "dividend_yield",
                "op_margin",
                "net_margin",
                "core_profit_ratio",
                "rev_yoy",
                "cum_rev_yoy",
                "inst_total_lots",
                "market_cap_b",
            ]
            gem_view = gem_df[[c for c in gem_cols if c in gem_df.columns]].rename(
                columns={
                    "rank": "排名",
                    "code": "代號",
                    "name": "名稱",
                    "market": "市場",
                    "industry": "產業別",
                    "gem_grade": "評級",
                    "gem_score": "推薦評分",
                    "buy_reason": "買進亮點",
                    "close": "收盤價",
                    "change_pct": "漲跌幅(%)",
                    "pe": "本益比PE",
                    "pb": "淨值比PB",
                    "dividend_yield": "殖利率(%)",
                    "op_margin": "營益率(%)",
                    "net_margin": "淨利率(%)",
                    "core_profit_ratio": "本業占比(%)",
                    "rev_yoy": "月營收YoY(%)",
                    "cum_rev_yoy": "累計營收YoY(%)",
                    "inst_total_lots": "三大法人(張)",
                    "market_cap_b": "市值(億)",
                }
            )

            gem_csv = gem_view.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 匯出「高PE低PB績優股」CSV",
                data=gem_csv,
                file_name=f"tw_high_pe_low_pb_gems_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

            st.dataframe(
                gem_view,
                width="stretch",
                height=480,
                hide_index=True,
                column_config={
                    "推薦評分": st.column_config.ProgressColumn("推薦評分", min_value=0, max_value=100, format="%.1f"),
                    "收盤價": st.column_config.NumberColumn(format="%.2f"),
                    "漲跌幅(%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "本益比PE": st.column_config.NumberColumn(format="%.1f"),
                    "淨值比PB": st.column_config.NumberColumn(format="%.2f"),
                    "殖利率(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "營益率(%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "淨利率(%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "本業占比(%)": st.column_config.NumberColumn(format="%.0f%%"),
                    "月營收YoY(%)": st.column_config.NumberColumn(format="%+.1f%%"),
                    "累計營收YoY(%)": st.column_config.NumberColumn(format="%+.1f%%"),
                    "三大法人(張)": st.column_config.NumberColumn(format="%+.0f"),
                    "市值(億)": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            st.caption("💡 提示：看到感興趣的代號（例如上表前幾名），可直接切換到隔壁「✅ 個股診斷・河流圖・買進檢核」分頁輸入代號，進行近 4 年河流圖與三大法人／融資完整檢核！")

    # ---------- Tab 3: 個股深度診斷・本益比河流圖・買進前快速檢核表 ----------
    with tab_detail:
        sel_col1, sel_col2, sel_col3 = st.columns([2.2, 1.5, 1.3])
        with sel_col1:
            if not ranked_df.empty:
                options = [
                    f"#{int(r['rank'])} {r['code']} {r['name']}（總分 {r['total_score']:.1f}｜{r['grade']}）"
                    for _, r in ranked_df.head(100).iterrows()
                ]
                chosen_label = st.selectbox("從入選清單選擇個股", options=options)
                chosen_code = chosen_label.split()[1]
            else:
                chosen_code = "2330"
        with sel_col2:
            custom_code = st.text_input(
                "或直接輸入任意台股代號查詢",
                placeholder="例如：2330、2317、2603、2881",
            ).strip()
        with sel_col3:
            lookback_days = st.selectbox(
                "K 線顯示天數",
                options=[60, 120, 240],
                index=1,
                format_func=lambda d: f"近 {d} 個交易日",
            )

        target_code = str(custom_code if custom_code else chosen_code).strip()
        row_match = ranked_df[ranked_df["code"].astype(str) == target_code]
        if row_match.empty:
            row_match = raw_df[raw_df["code"].astype(str) == target_code]

        if row_match.empty:
            st.warning(f"找不到台股代號 `{target_code}`，請確認為 4 位數上市櫃普通股代號。")
        else:
            stock = row_match.iloc[0]
            cyc_badge = "｜🌊 景氣循環／金融股（重看 P/B）" if bool(stock.get("is_cyclical", False)) else ""
            st.subheader(f"{stock['code']} {stock['name']}（{stock['market']}｜{stock['industry']}{cyc_badge}）")
            if "highlights" in stock and pd.notna(stock["highlights"]):
                st.caption(
                    f"量化評級：**{stock.get('grade', '-')}**｜五因子總分：**{stock.get('total_score', '-')}**｜標籤：`{stock['highlights']}`"
                )

            # 載入個股深度資料（1 年 K 線、近 4 年本益比河流、60 天法人與融資、毛利率趨勢）
            cache_inst = LocalCache()
            with st.spinner(f"正在載入 {stock['code']} {stock['name']} 完整診斷（K 線／本益比河流圖／三大法人與融資／毛利率）..."):
                hist_1y = fetch_stock_history(stock["ticker_yf"], period="1y", cache=cache_inst)
                tech_summary = summarize_technicals(hist_1y) if not hist_1y.empty else {}
                river_df, river_summary = fetch_pe_pb_river_data(stock["code"], stock["ticker_yf"], years=4, cache=cache_inst)
                inst_df, margin_df, chip_summary = fetch_stock_chip_history(stock["code"], days=65, cache=cache_inst)
                gm_summary = fetch_stock_gross_margin(stock["ticker_yf"], cache=cache_inst)

            # 頂部關鍵卡片
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            chg_str = f"{stock['change_pct']:+.2f}%" if pd.notna(stock["change_pct"]) else None
            m1.metric("最新收盤價", f"{stock['close']:.2f} 元", delta=chg_str)
            m2.metric(
                "本益比 / 淨值比",
                f"{stock['pe']:.1f} / {stock['pb']:.2f}" if pd.notna(stock["pe"]) and pd.notna(stock["pb"]) else "-",
                delta=f"同業 {stock['pe_vs_industry']:.2f}x" if pd.notna(stock.get("pe_vs_industry")) else None,
                delta_color="off",
            )
            m3.metric(
                "隱含 ROE / 本業占比",
                f"{stock['implied_roe']:.1f}%" if pd.notna(stock["implied_roe"]) else "-",
                delta=f"本業 {stock['core_profit_ratio']:.0f}%" if pd.notna(stock.get("core_profit_ratio")) else None,
                delta_color="off",
            )
            gm_val = gm_summary.get("gross_margin_pct")
            m4.metric(
                "最新毛利率",
                f"{gm_val:.1f}%" if pd.notna(gm_val) else "-",
                delta=f"近季{gm_summary.get('gm_trend', '未知')}",
                delta_color="off",
            )
            f_streak = chip_summary.get("foreign_streak", 0)
            tr_streak = chip_summary.get("trust_streak", 0)
            m5.metric(
                "外資近5日(張)",
                f"{chip_summary['foreign_5d_lots']:+,.0f}" if "foreign_5d_lots" in chip_summary else "-",
                delta=f"連{abs(f_streak)}日{'買' if f_streak > 0 else '賣'}" if f_streak != 0 else "平盤",
                delta_color="normal" if f_streak >= 0 else "inverse",
            )
            m6.metric(
                "投信近5日(張)",
                f"{chip_summary['trust_5d_lots']:+,.0f}" if "trust_5d_lots" in chip_summary else "-",
                delta=f"連{abs(tr_streak)}日{'買' if tr_streak > 0 else '賣'}" if tr_streak != 0 else "無連續動向",
                delta_color="normal" if tr_streak >= 0 else "inverse",
            )

            # ===================== ✅ 買進前快速檢核表 =====================
            st.markdown("#### ✅ 買進前快速檢核表（基本面・估值面・技術面・籌碼面）")
            checklist_rows, verdict = build_prebuy_checklist(
                stock, tech_summary, river_summary, chip_summary, gm_summary
            )
            st.info(verdict)
            st.dataframe(
                pd.DataFrame(checklist_rows),
                width="stretch",
                hide_index=True,
            )

            # ===================== 本益比河流圖 ＋ 五因子雷達 =====================
            st.markdown("---")
            river_col, radar_col = st.columns([2.5, 1.1])
            with river_col:
                fig_river = create_pe_river_chart(river_df, river_summary, stock["code"], stock["name"])
                st.plotly_chart(fig_river, width="stretch")
                if "pb_hist_pct" in river_summary and pd.notna(river_summary["pb_hist_pct"]):
                    st.caption(
                        f"💡 **搭配股價淨值比（P/B）歷史位階**：目前 PB `{river_summary.get('current_pb', '-'):.2f}` 倍，"
                        f"近 4 年 25%/中位/75% 區間為 `{river_summary.get('pb_q25', '-')} / {river_summary.get('pb_q50', '-')} / {river_summary.get('pb_q75', '-')}` 倍，"
                        f"目前位於歷史 **{river_summary['pb_hist_pct']:.0f}%（{river_summary.get('pb_zone', '')}）**。"
                    )

            with radar_col:
                if "score_quality" in stock and pd.notna(stock["score_quality"]):
                    st.markdown("#### 🎯 五大構面雷達圖")
                    st.plotly_chart(create_factor_radar_chart(stock), width="stretch")
                    st.markdown(
                        f"- **基本面品質**：`{stock['score_quality']}` 分\n"
                        f"- **營收成長**：`{stock['score_growth']}` 分\n"
                        f"- **估值(PE+PB)**：`{stock['score_valuation']}` 分\n"
                        f"- **法人籌碼**：`{stock['score_chips'] if pd.notna(stock.get('score_chips')) else '-'}` 分\n"
                        f"- **技術動能**：`{stock['score_momentum'] if pd.notna(stock.get('score_momentum')) else '尚未精算'}`"
                    )
                else:
                    st.info("此標的未通過目前左側硬性濾網，若要查看雷達評分請放寬左側門檻或開啟全部 50 檔排名。")

            # ===================== K 線圖 ＋ 三大法人與融資走勢 =====================
            st.markdown("---")
            k_col, chip_col = st.columns([1.4, 1.1])
            with k_col:
                if hist_1y.empty:
                    st.info("Yahoo Finance 暫時無法取得此檔個股歷史 K 線。")
                else:
                    fig_k = create_candlestick_chart(
                        hist_1y,
                        title=f"{stock['code']} {stock['name']} 日K線（紅漲綠跌）與 MA5/20/60",
                        lookback_days=lookback_days,
                    )
                    st.plotly_chart(fig_k, width="stretch")

            with chip_col:
                fig_chip = create_chip_flow_chart(inst_df, margin_df, stock["code"], stock["name"], lookback=30)
                st.plotly_chart(fig_chip, width="stretch")
                if chip_summary:
                    st.markdown(
                        f"- **近 10 日外資累計**：`{chip_summary.get('foreign_10d_lots', 0):+,.0f}` 張\n"
                        f"- **近 10 日投信累計**：`{chip_summary.get('trust_10d_lots', 0):+,.0f}` 張\n"
                        f"- **融資餘額**：`{chip_summary.get('margin_balance', 0):,.0f}` 張（近 20 日 `{chip_summary.get('margin_20d_chg_pct', 0):+.1f}%`）"
                    )

    # ---------- Tab 3: 市場洞察與漏斗 ----------
    with tab_insights:
        f_col, i_col = st.columns([1.0, 1.6])
        with f_col:
            st.markdown("#### 🔍 風險過濾漏斗")
            funnel_df = pd.DataFrame(result.funnel, columns=["過濾階段", "剩餘家數"])
            st.dataframe(funnel_df, width="stretch", hide_index=True)

            if not ranked_df.empty:
                st.markdown("#### 🏅 評級分布")
                grade_counts = (
                    ranked_df["grade"]
                    .value_counts()
                    .reindex(["S", "A+", "A", "B+", "B", "C"], fill_value=0)
                    .rename_axis("評級")
                    .reset_index(name="家數")
                )
                st.dataframe(grade_counts, width="stretch", hide_index=True)

        with i_col:
            if not ranked_df.empty:
                st.plotly_chart(create_industry_bar_chart(ranked_df), width="stretch")

        if not ranked_df.empty:
            st.plotly_chart(create_scatter_overview(ranked_df), width="stretch")

    # ---------- Tab 4: 選股邏輯與買進前快速檢核說明 ----------
    with tab_guide:
        st.markdown(
            """
            ### 🧠 台股實戰五因子選股與「買進前快速檢核」架構

            本系統完整落實 **「基本面決定能不能買 → 估值面決定划不划算 → 技術與籌碼面決定什麼時候買」** 的投資流程：

            | 分析面向 | 核心問題 | 正向買進訊號 | 系統自動避雷警訊 |
            | --- | --- | --- | --- |
            | **1. 基本面** | 公司本業有賺錢嗎？ | 月營收 YoY 成長、本業獲利占比高、毛利率穩定或向上、ROE ≥ 15% | 獲利高度依賴賣地／匯兌等業外收益（本業占比 < 50%）、營收大幅衰退 |
            | **2. 估值面** | 現在買划算嗎？ | 本益比位於近 3～5 年河流圖中下緣、低於同業中位數，**並搭配 P/B 檢核（景氣循環／金融股加重 P/B 權重）** | 本益比或 P/B 處於近 4 年 80% 以上歷史過熱區 |
            | **3. 技術面** | 趨勢站對邊嗎？ | 站穩月線 20MA / 季線 60MA、季線向上、均線多頭排列、回測支撐量縮止穩 | 跌破季線且季線下彎（避開接刀子）、高檔爆巨量收黑 K |
            | **4. 籌碼面** | 誰在買這檔股？ | 外資或投信連續買超、近 5/10 日法人積極偏多、融資減少籌碼沉澱 | 法人連續賣超、股價未漲但融資暴增（散戶進場、籌碼發散） |

            #### 為什麼「不能只看本益比，而要搭配股價淨值比（P/B）」？
            - 針對 **航運、塑膠、鋼鐵、水泥、油電燃氣、金融保險、營建** 等景氣循環或高資本密集產業，景氣高峰時本益比往往極低（反而接近高點陷阱），因此本系統會自動識別景氣循環產業，在估值評分中將 **P/B 權重提高至 50%**，並在個股檢核表中同時呈現近 4 年 **本益比河流圖** 與 **P/B 歷史位階**。

            > **⚠️ 免責聲明**：本系統資料來源為證交所（TWSE）、櫃買中心（TPEx）、FinMind 與 Yahoo Finance 公開資料，僅供量化研究與輔助決策參考，不構成任何買賣建議。
            """
        )


if __name__ == "__main__":
    main()

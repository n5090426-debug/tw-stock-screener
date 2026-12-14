"""Plotly 台股互動視覺化圖表模組（紅漲綠跌 K 線、本益比河流圖、籌碼走勢、五因子雷達圖）。"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from screener.market_history import compute_technical_series

# 台股標準配色：紅漲綠跌
TW_UP_COLOR = "#ef5350"
TW_DOWN_COLOR = "#26a69a"


def create_candlestick_chart(
    ohlcv: pd.DataFrame,
    title: str = "",
    lookback_days: int = 120,
) -> go.Figure:
    """繪製台股紅漲綠跌日 K 線圖，整合 MA5/20/60、成交量與 9 日 KD 指標。"""
    df = compute_technical_series(ohlcv).tail(lookback_days).copy()
    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="暫無歷史 K 線資料")
        return fig

    dates = df.index.strftime("%Y-%m-%d")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.20, 0.22],
        subplot_titles=(title, "成交量（張）", "9日 KD 指標"),
    )

    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            increasing_line_color=TW_UP_COLOR,
            increasing_fillcolor=TW_UP_COLOR,
            decreasing_line_color=TW_DOWN_COLOR,
            decreasing_fillcolor=TW_DOWN_COLOR,
            name="日K",
        ),
        row=1,
        col=1,
    )

    for col, color, width in [("MA5", "#ffa726", 1.2), ("MA20", "#42a5f5", 1.6), ("MA60", "#ab47bc", 1.8)]:
        if col in df.columns and df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=df[col],
                    mode="lines",
                    name=col,
                    line=dict(color=color, width=width),
                ),
                row=1,
                col=1,
            )

    vol_colors = [TW_UP_COLOR if c >= o else TW_DOWN_COLOR for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(
        go.Bar(
            x=dates,
            y=(df["Volume"] / 1000.0).round(0),
            marker_color=vol_colors,
            name="成交張數",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=dates, y=df["K9"], mode="lines", name="K9", line=dict(color="#ef5350", width=1.6)),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=df["D9"], mode="lines", name="D9", line=dict(color="#29b6f6", width=1.6)),
        row=3,
        col=1,
    )
    fig.add_hline(y=80, line_dash="dot", line_color="rgba(239,83,80,0.5)", row=3, col=1)
    fig.add_hline(y=20, line_dash="dot", line_color="rgba(38,166,154,0.5)", row=3, col=1)

    fig.update_layout(
        height=640,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        template="plotly_dark",
    )
    fig.update_xaxes(type="category", nticks=10)
    fig.update_yaxes(title_text="股價 (元)", row=1, col=1)
    fig.update_yaxes(title_text="張", row=2, col=1)
    fig.update_yaxes(title_text="KD", range=[0, 100], row=3, col=1)
    return fig


def create_pe_river_chart(
    river_df: pd.DataFrame,
    river_summary: dict[str, Any],
    code: str,
    name: str,
) -> go.Figure:
    """繪製 3~5 年本益比河流圖（P/E River Chart），視覺化歷史便宜區～昂貴區安全邊際。"""
    fig = go.Figure()
    required = {"date", "Close", "river_10", "river_25", "river_50", "river_75", "river_90"}
    if river_df.empty or not required.issubset(river_df.columns):
        fig.update_layout(title="此標的暫無足夠歷史本益比資料可繪製河流圖（可能曾虧損或上市未滿 1 年）", template="plotly_dark")
        return fig

    df = river_df.dropna(subset=["Close", "river_50"]).copy()
    if df.empty:
        fig.update_layout(title="此標的暫無有效本益比河流資料", template="plotly_dark")
        return fig

    dates = df["date"]
    bands = [
        ("river_10", f"便宜區 {river_summary.get('pe_q10', '-')}x (10%)", "rgba(38,166,154,0.9)", None),
        ("river_25", f"合理偏低 {river_summary.get('pe_q25', '-')}x (25%)", "rgba(102,187,106,0.9)", "rgba(38,166,154,0.18)"),
        ("river_50", f"歷史中位 {river_summary.get('pe_q50', '-')}x (50%)", "rgba(255,202,40,0.95)", "rgba(102,187,106,0.16)"),
        ("river_75", f"偏貴區 {river_summary.get('pe_q75', '-')}x (75%)", "rgba(255,167,38,0.9)", "rgba(255,202,40,0.16)"),
        ("river_90", f"昂貴過熱 {river_summary.get('pe_q90', '-')}x (90%)", "rgba(239,83,80,0.9)", "rgba(239,83,80,0.18)"),
    ]

    for col, label, line_color, fill_color in bands:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df[col].round(2),
                mode="lines",
                name=label,
                line=dict(color=line_color, width=1.2, dash="dot"),
                fill="tonexty" if fill_color else None,
                fillcolor=fill_color,
            )
        )

    # 實際股價線（粗白線醒目顯示）
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["Close"].round(2),
            mode="lines",
            name="實際股價",
            line=dict(color="#ffffff", width=2.6),
        )
    )

    zone = river_summary.get("pe_zone", "")
    pct = river_summary.get("pe_hist_pct")
    pct_str = f"｜目前位階 {pct:.0f}%（{zone}）" if pd.notna(pct) else ""

    fig.update_layout(
        title=f"{code} {name} 近 {river_summary.get('years_covered', 4)} 年本益比河流圖{pct_str}",
        yaxis_title="股價（元）",
        height=440,
        margin=dict(l=20, r=20, t=50, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        template="plotly_dark",
    )
    return fig


def create_chip_flow_chart(
    inst_df: pd.DataFrame,
    margin_df: pd.DataFrame,
    code: str,
    name: str,
    lookback: int = 30,
) -> go.Figure:
    """繪製近 30 日三大法人買賣超（外資／投信／自營商，張）與融資餘額走勢雙圖。"""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.6, 0.4],
        subplot_titles=(f"{code} {name} 近 {lookback} 日三大法人買賣超（張）", "融資餘額走勢（張）"),
    )

    if not inst_df.empty:
        sub_i = inst_df.tail(lookback).copy()
        d_i = sub_i["date"].dt.strftime("%Y-%m-%d")
        fig.add_trace(
            go.Bar(x=d_i, y=sub_i["foreign_lots"].round(0), name="外資", marker_color="#42a5f5"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(x=d_i, y=sub_i["trust_lots"].round(0), name="投信", marker_color="#ef5350"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(x=d_i, y=sub_i["dealer_lots"].round(0), name="自營商", marker_color="#ffa726"),
            row=1,
            col=1,
        )

    if not margin_df.empty:
        sub_m = margin_df.tail(lookback).copy()
        d_m = sub_m["date"].dt.strftime("%Y-%m-%d")
        fig.add_trace(
            go.Scatter(
                x=d_m,
                y=sub_m["margin_balance"].round(0),
                mode="lines+markers",
                name="融資餘額",
                line=dict(color="#ab47bc", width=2.2),
                marker=dict(size=4),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        barmode="relative",
        height=460,
        margin=dict(l=20, r=20, t=45, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_dark",
    )
    fig.update_xaxes(type="category", nticks=8)
    fig.update_yaxes(title_text="買賣超 (張)", row=1, col=1)
    fig.update_yaxes(title_text="融資張數", row=2, col=1)
    return fig


def create_factor_radar_chart(row: pd.Series) -> go.Figure:
    """繪製單檔個股的五大因子雷達圖（品質、成長、估值、動能、籌碼）。"""
    categories = ["基本面品質", "營收成長", "估值(PE+PB)", "技術面動能", "法人籌碼"]
    values = [
        float(row["score_quality"]) if pd.notna(row.get("score_quality")) else 0.0,
        float(row["score_growth"]) if pd.notna(row.get("score_growth")) else 0.0,
        float(row["score_valuation"]) if pd.notna(row.get("score_valuation")) else 0.0,
        float(row["score_momentum"]) if pd.notna(row.get("score_momentum")) else 50.0,
        float(row["score_chips"]) if pd.notna(row.get("score_chips")) else 50.0,
    ]
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(66, 165, 245, 0.28)",
            line=dict(color="#42a5f5", width=2.5),
            name=f"{row.get('code', '')} {row.get('name', '')}",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10))),
        showlegend=False,
        height=320,
        margin=dict(l=40, r=40, t=30, b=30),
        template="plotly_dark",
    )
    return fig


def create_industry_bar_chart(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """繪製入選個股的產業分布長條圖。"""
    if df.empty or "industry" not in df.columns:
        return go.Figure()

    counts = df["industry"].value_counts().head(top_n).sort_values(ascending=True)
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker_color="#42a5f5",
            text=counts.values,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"入選個股產業分布（前 {len(counts)} 大產業）",
        xaxis_title="入選家數",
        yaxis_title="",
        height=380,
        margin=dict(l=20, r=30, t=45, b=20),
        template="plotly_dark",
    )
    return fig


def create_scatter_overview(df: pd.DataFrame) -> go.Figure:
    """繪製 估值(PE) vs 隱含ROE 氣泡散點圖（顏色代表總分、大小代表市值）。"""
    plot_df = df.dropna(subset=["pe", "implied_roe", "total_score"]).copy()
    plot_df = plot_df[(plot_df["pe"] > 0) & (plot_df["pe"] <= 60) & (plot_df["implied_roe"] <= 80)]
    if plot_df.empty:
        return go.Figure()

    sizes = plot_df["market_cap_b"].fillna(30).clip(lower=20, upper=3000)
    marker_size = (sizes ** 0.35) * 3.0

    fig = go.Figure(
        go.Scatter(
            x=plot_df["pe"],
            y=plot_df["implied_roe"],
            mode="markers+text",
            text=plot_df["name"].where(plot_df["rank"] <= 15, ""),
            textposition="top center",
            marker=dict(
                size=marker_size,
                color=plot_df["total_score"],
                colorscale="Turbo",
                showscale=True,
                colorbar=dict(title="總分"),
                opacity=0.85,
                line=dict(width=1, color="rgba(255,255,255,0.4)"),
            ),
            customdata=plot_df[["code", "name", "industry", "pb", "dividend_yield", "total_score"]],
            hovertemplate=(
                "<b>%{customdata[0]} %{customdata[1]}</b> (%{customdata[2]})<br>"
                "本益比 PE: %{x:.1f}<br>"
                "股價淨值比 PB: %{customdata[3]:.2f}<br>"
                "隱含 ROE: %{y:.1f}%<br>"
                "殖利率: %{customdata[4]:.2f}%<br>"
                "五因子總分: <b>%{customdata[5]:.1f}</b><extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="估值（PE）vs 獲利能力（ROE）分布圖（越左上角越便宜且越會賺）",
        xaxis_title="本益比 PE（倍）",
        yaxis_title="隱含 ROE（%）",
        height=420,
        margin=dict(l=20, r=20, t=45, b=20),
        template="plotly_dark",
    )
    return fig

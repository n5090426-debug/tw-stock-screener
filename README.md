# 台股多因子量化選股系統（TW Stock Screener）

專為台灣股市（上市 TWSE ＋ 上櫃 TPEx）設計的**多因子量化選股程式**，結合官方免費公開資料與 Streamlit 互動網頁儀表板。

## 核心特色

1. **全台股上市櫃官方資料秒掃**：平行串接證交所（TWSE）與櫃買中心（TPEx）10 個官方 OpenAPI，自動整合近 1,900 檔上市櫃普通股的股價、成交額、市值、本益比、淨值比、殖利率、月營收（MoM / YoY / 累計 YoY）與損益表（EPS / 營益率 / 淨利率），並自動排除 ETF、權證與 TDR。
2. **四大構面量化評分引擎**：
   - **基本面品質**：隱含 TTM ROE（`PB / PE`）、營業利益率、稅後淨利率、累計 EPS
   - **營收成長**：累計營收 YoY、單月營收 YoY、單月營收 MoM
   - **估值與股息**：本益比 PE、股價淨值比 PB、現金殖利率
   - **技術動能與風控**：均線排列（MA5/20/60/120）、60日波段報酬、距 52 週高點、健康區間 RSI(14)、9日 KD、60日年化波動率
3. **內建 4 套策略範本**：均衡多因子（推薦）、價值高息存股、成長動能強勢股、高品質低波動防禦。
4. **本地 SQLite 快取**：大幅減少重複抓 API 時間，重新調整篩選門檻與權重時即時更新排行。
5. **台股原生視覺化與匯出**：紅漲綠跌日 K 線圖（MA + 成交量 + 9日 KD）、四大構面雷達圖、估值 vs ROE 氣泡圖、過濾漏斗，以及 Excel 不亂碼 CSV 匯出。

## 快速啟動

### 方式一：Windows 一鍵啟動
直接雙擊專案資料夾內的 `run_app.bat`，或於 PowerShell 執行：
```powershell
.\run_app.ps1
```

### 方式二：手動指令啟動
```powershell
cd C:\Users\Tsai\.gemini\antigravity\scratch\tw-stock-screener
.\.venv\Scripts\streamlit.exe run app.py
```

## 執行自動化測試
```powershell
.\.venv\Scripts\pytest.exe -v
```

## 專案結構
```text
tw-stock-screener/
├── app.py                     # Streamlit 網頁互動儀表板
├── run_app.bat / run_app.ps1  # Windows 一鍵啟動腳本
├── requirements.txt           # Python 套件相依清單
├── screener/
│   ├── config.py              # 策略範本、權重與硬性風險門檻設定
│   ├── cache.py               # SQLite 本地快取模組
│   ├── tw_data.py             # TWSE + TPEx 官方 OpenAPI 抓取與整合
│   ├── market_history.py      # Yahoo Finance 歷史 K 線與台股技術指標（MA/RSI/MACD/KD）
│   ├── scoring.py             # 風險過濾漏斗與多因子百分位評分引擎
│   └── charts.py              # Plotly 台股紅漲綠跌圖表模組
└── tests/
    └── test_scoring.py        # 單元測試
```

> **免責聲明**：本程式僅供量化研究與輔助篩選用途，不構成任何投資買賣建議。

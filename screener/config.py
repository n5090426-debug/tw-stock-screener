"""選股策略範本、權重與系統常數設定。"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

if getattr(sys, "frozen", False):
    # 打包成 EXE 後，快取資料夾固定放在 .exe 旁邊，確保可寫入且重啟後保留快取
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CACHE_DB_PATH = DATA_DIR / "screener_cache.db"

# 快取過期時間（秒）
MARKET_SNAPSHOT_TTL_SECONDS = 4 * 3600   # 全市場基本面/日行情/籌碼快取 4 小時
HISTORY_CACHE_TTL_SECONDS = 12 * 3600    # 個股歷史 K 線 / 河流圖 / 籌碼快取 12 小時

# 景氣循環與金融產業（估值時須提高 P/B 股價淨值比權重，不可單看本益比）
CYCLICAL_INDUSTRIES: frozenset[str] = frozenset(
    {
        "航運業",
        "塑膠工業",
        "鋼鐵工業",
        "水泥工業",
        "油電燃氣業",
        "金融保險業",
        "建材營造",
        "橡膠工業",
        "造紙工業",
        "玻璃陶瓷",
    }
)


@dataclass(frozen=True)
class FactorWeights:
    """五大構面權重設定（會自動正規化為總和 100%）。"""

    quality: float = 25.0     # 基本面品質（ROE、營業利益率、本業獲利占比、EPS）
    growth: float = 20.0      # 成長動能（單月營收 YoY、累計營收 YoY、MoM）
    valuation: float = 25.0   # 估值與股息（PE、同業相對PE、PB、殖利率）
    momentum: float = 15.0    # 技術面動能與風控（均線排列、波段報酬、KD/RSI、低波動）
    chips: float = 15.0       # 籌碼面（三大法人買賣超、外資/投信動向、融資籌碼安定度）

    def normalized(self) -> dict[str, float]:
        total = self.quality + self.growth + self.valuation + self.momentum + self.chips
        if total <= 0:
            return {
                "quality": 0.20,
                "growth": 0.20,
                "valuation": 0.20,
                "momentum": 0.20,
                "chips": 0.20,
            }
        return {
            "quality": self.quality / total,
            "growth": self.growth / total,
            "valuation": self.valuation / total,
            "momentum": self.momentum / total,
            "chips": self.chips / total,
        }


@dataclass(frozen=True)
class RiskFilterConfig:
    """風險與流動性硬性過濾條件。"""

    markets: tuple[str, ...] = ("上市", "上櫃")
    industries: tuple[str, ...] = ()          # 空 tuple 表示全部產業
    top_twse_mcap_n: int | None = None        # 設定為 50 表示僅看台灣上市市值前 50 大權值股
    bypass_fundamental_filters: bool = False  # 僅排序不剔除基本面門檻（常用於前 50 大全體評分比較）
    min_price: float = 10.0                   # 排除雞蛋水餃股（< 10 元）
    max_price: float = 50000.0                # 支援高價千金股（如信驊、創意、川湖）
    min_daily_turnover_m: float = 20.0        # 最新日成交金額下限（百萬元，確保流動性）
    min_market_cap_b: float = 30.0            # 市值下限（億元）
    require_profitable: bool = True           # 排除虧損股（PE <= 0 或 EPS <= 0）
    min_core_profit_ratio: float = 50.0       # 本業獲利占比下限 (%)，過濾靠賣地/業外撐獲利的公司
    max_pe: float = 40.0                      # 本益比上限
    max_pb: float = 8.0                       # 股價淨值比上限
    min_dividend_yield: float = 0.0           # 最低現金殖利率 (%)
    min_implied_roe: float = 5.0              # 最低隱含 ROE (%)
    min_op_margin: float = 0.0                # 最低營業利益率 (%)
    min_cum_rev_yoy: float = -10.0            # 最低累計營收年增率 (%)
    require_inst_net_buy: bool = False        # 僅保留最新日三大法人合計買超標的
    require_above_ma60: bool = False          # 是否要求股價站上季線（60日均線，需啟用技術面）
    max_volatility_60d: float = 65.0          # 60日年化波動率上限 (%)（啟用技術面時生效）


@dataclass(frozen=True)
class StrategyPreset:
    """預設量化選股策略範本。"""

    key: str
    name: str
    description: str
    weights: FactorWeights
    filters: RiskFilterConfig = field(default_factory=RiskFilterConfig)


STRATEGY_PRESETS: dict[str, StrategyPreset] = {
    "balanced": StrategyPreset(
        key="balanced",
        name="均衡五因子（推薦）",
        description="兼顧本業品質、營收成長、PE+PB 合理估值、技術趨勢與法人籌碼，適合中長線與波段選股。",
        weights=FactorWeights(quality=25, growth=20, valuation=25, momentum=15, chips=15),
        filters=RiskFilterConfig(
            min_price=15.0,
            min_daily_turnover_m=30.0,
            min_market_cap_b=30.0,
            require_profitable=True,
            min_core_profit_ratio=50.0,
            max_pe=35.0,
            max_pb=6.0,
            min_dividend_yield=1.5,
            min_implied_roe=8.0,
            min_op_margin=3.0,
            min_cum_rev_yoy=-5.0,
            require_inst_net_buy=False,
            require_above_ma60=False,
            max_volatility_60d=60.0,
        ),
    ),
    "value_dividend": StrategyPreset(
        key="value_dividend",
        name="價值高息存股",
        description="偏重低本益比、低股價淨值比、高殖利率與本業穩定獲利，避開高估與業外地雷股。",
        weights=FactorWeights(quality=25, growth=10, valuation=40, momentum=10, chips=15),
        filters=RiskFilterConfig(
            min_price=15.0,
            min_daily_turnover_m=20.0,
            min_market_cap_b=50.0,
            require_profitable=True,
            min_core_profit_ratio=60.0,
            max_pe=20.0,
            max_pb=3.0,
            min_dividend_yield=4.0,
            min_implied_roe=8.0,
            min_op_margin=5.0,
            min_cum_rev_yoy=-10.0,
            require_inst_net_buy=False,
            require_above_ma60=False,
            max_volatility_60d=45.0,
        ),
    ),
    "growth_momentum": StrategyPreset(
        key="growth_momentum",
        name="成長動能＋法人波段",
        description="鎖定營收高成長、技術多頭排列且法人站在買方的強勢標的，捕捉主升段。",
        weights=FactorWeights(quality=15, growth=30, valuation=10, momentum=25, chips=20),
        filters=RiskFilterConfig(
            min_price=20.0,
            min_daily_turnover_m=50.0,
            min_market_cap_b=30.0,
            require_profitable=True,
            min_core_profit_ratio=50.0,
            max_pe=50.0,
            max_pb=10.0,
            min_dividend_yield=0.0,
            min_implied_roe=10.0,
            min_op_margin=5.0,
            min_cum_rev_yoy=10.0,
            require_inst_net_buy=True,
            require_above_ma60=True,
            max_volatility_60d=75.0,
        ),
    ),
    "quality_defensive": StrategyPreset(
        key="quality_defensive",
        name="高 ROE 本業龍頭防禦",
        description="精選 ROE ≥ 15%、高營益率、本業紮實的中大型龍頭企業，兼顧防禦性與籌碼安定。",
        weights=FactorWeights(quality=40, growth=15, valuation=20, momentum=10, chips=15),
        filters=RiskFilterConfig(
            min_price=20.0,
            min_daily_turnover_m=30.0,
            min_market_cap_b=100.0,
            require_profitable=True,
            min_core_profit_ratio=70.0,
            max_pe=28.0,
            max_pb=5.0,
            min_dividend_yield=2.5,
            min_implied_roe=15.0,
            min_op_margin=10.0,
            min_cum_rev_yoy=-5.0,
            require_inst_net_buy=False,
            require_above_ma60=False,
            max_volatility_60d=40.0,
        ),
    ),
}

"""SQLite 本地資料快取管理模組。"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from screener.config import CACHE_DB_PATH


class LocalCache:
    """使用 SQLite 儲存全市場快照與個股歷史 K 線，避免重複抓取 API。"""

    def __init__(self, db_path: Path = CACHE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
        except OSError:
            # 雲端環境若專案目錄為唯讀，自動退回系統暫存資料夾
            self.db_path = Path(tempfile.gettempdir()) / "tw_stock_screener_cache.db"
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS df_cache (
                    cache_key TEXT PRIMARY KEY,
                    updated_at REAL NOT NULL,
                    meta_json TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_dataframe(
        self, cache_key: str, ttl_seconds: int
    ) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
        """讀取未過期的 DataFrame 快取與附帶中繼資料。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT updated_at, meta_json, payload_json FROM df_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()

        if row is None:
            return None, None

        updated_at, meta_json, payload_json = row
        if (time.time() - float(updated_at)) > ttl_seconds:
            return None, None

        try:
            df = pd.read_json(
                StringIO(payload_json),
                orient="split",
                dtype={
                    "code": "string",
                    "name": "string",
                    "market": "string",
                    "industry": "string",
                    "ticker_yf": "string",
                    "rev_ym": "string",
                    "fin_period": "string",
                    "trade_date": "string",
                },
            )
            for str_col in ("code", "name", "market", "industry", "ticker_yf", "rev_ym", "fin_period", "trade_date"):
                if str_col in df.columns:
                    df[str_col] = df[str_col].fillna("").astype(str)
            meta = json.loads(meta_json) if meta_json else {}
            meta["cached_at"] = float(updated_at)
            return df, meta
        except Exception:
            return None, None

    def set_dataframe(
        self, cache_key: str, df: pd.DataFrame, meta: dict[str, Any] | None = None
    ) -> None:
        """寫入 DataFrame 至本地 SQLite 快取。"""
        payload_json = df.to_json(orient="split", date_format="iso")
        meta_json = json.dumps(meta or {}, ensure_ascii=False)
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO df_cache (cache_key, updated_at, meta_json, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, now, meta_json, payload_json),
            )
            conn.commit()

    def clear(self, prefix: str | None = None) -> int:
        """清除全部或指定前綴的快取項目，回傳刪除筆數。"""
        with self._connect() as conn:
            if prefix:
                cur = conn.execute(
                    "DELETE FROM df_cache WHERE cache_key LIKE ?", (f"{prefix}%",)
                )
            else:
                cur = conn.execute("DELETE FROM df_cache")
            conn.commit()
            return cur.rowcount

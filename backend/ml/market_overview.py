import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime


class MarketOverview:
    """
    Extended market overview:
    - Core indices, commodities, crypto
    - Sector ETF performance
    - 52-week high / low + distance
    - Volume analysis (vs 20-day avg)
    - Market breadth sentiment score
    - Forex / currency pairs
    """

    def __init__(self):
        self.symbols = {
            "S&P500": "^GSPC",
            "NASDAQ": "^IXIC",
            "DOW":    "^DJI",
            "VIX":    "^VIX",
            "BTC":    "BTC-USD",
            "Gold":   "GC=F",
            "Oil":    "CL=F",
        }

        self.sector_etfs = {
            "Technology":       "XLK",
            "Healthcare":       "XLV",
            "Financials":       "XLF",
            "Energy":           "XLE",
            "Consumer Disc.":   "XLY",
            "Consumer Staples": "XLP",
            "Industrials":      "XLI",
            "Materials":        "XLB",
            "Real Estate":      "XLRE",
            "Utilities":        "XLU",
            "Communication":    "XLC",
        }

        self.forex_pairs = {
            "EUR/USD": "EURUSD=X",
            "GBP/USD": "GBPUSD=X",
            "USD/JPY": "JPY=X",
            "USD/CHF": "CHF=X",
            "AUD/USD": "AUDUSD=X",
            "USD/CAD": "CAD=X",
            "USD/INR": "INR=X",
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_float(val) -> float | None:
        try:
            v = float(val)
            return None if (np.isnan(v) or np.isinf(v)) else v
        except Exception:
            return None

    def _fetch_ticker_stats(self, symbol: str, period: str = "1y") -> dict:
        """
        Downloads up to 1 year of daily data and computes full stats.
        Returns a stats dict or an error dict.
        """
        try:
            ticker = yf.Ticker(symbol)
            hist   = ticker.history(period=period)

            if hist.empty or len(hist) < 2:
                return {"error": "Insufficient data"}

            close  = hist["Close"]
            volume = hist["Volume"] if "Volume" in hist.columns else None

            price    = self._safe_float(close.iloc[-1])
            prev     = self._safe_float(close.iloc[-2])
            change   = (price - prev) / prev if (price and prev) else None

            # Week / month performance
            w1_price  = self._safe_float(close.iloc[-6])  if len(close) >= 6   else None
            m1_price  = self._safe_float(close.iloc[-22]) if len(close) >= 22  else None
            m3_price  = self._safe_float(close.iloc[-66]) if len(close) >= 66  else None
            m6_price  = self._safe_float(close.iloc[-126])if len(close) >= 126 else None

            def pct(new, old):
                return round((new - old) / old, 6) if (new and old) else None

            # 52-week high / low
            week52_high = self._safe_float(close.rolling(252).max().iloc[-1])
            week52_low  = self._safe_float(close.rolling(252).min().iloc[-1])
            dist_high   = round((price - week52_high) / week52_high, 4) if (price and week52_high) else None
            dist_low    = round((price - week52_low)  / week52_low,  4) if (price and week52_low)  else None

            # Volatility (annualised 20-day)
            log_ret = np.log(close / close.shift(1)).dropna()
            vol_20  = self._safe_float(log_ret.rolling(20).std().iloc[-1] * np.sqrt(252))
            vol_60  = self._safe_float(log_ret.rolling(60).std().iloc[-1] * np.sqrt(252))

            # RSI-14
            delta     = close.diff()
            gain      = delta.clip(lower=0).rolling(14).mean()
            loss      = (-delta.clip(upper=0)).rolling(14).mean()
            rsi       = 100 - 100 / (1 + gain / (loss + 1e-9))
            rsi_val   = self._safe_float(rsi.iloc[-1])

            # Volume stats
            vol_today  = None
            vol_avg20  = None
            vol_ratio  = None
            if volume is not None and len(volume) >= 20:
                vol_today = self._safe_float(volume.iloc[-1])
                vol_avg20 = self._safe_float(volume.rolling(20).mean().iloc[-1])
                vol_ratio = round(vol_today / vol_avg20, 3) if (vol_today and vol_avg20) else None

            return {
                "price":        round(price, 4) if price else None,
                "change":       round(change, 6) if change is not None else None,
                "change_pct":   round(change * 100, 3) if change is not None else None,

                "performance": {
                    "1w":  pct(price, w1_price),
                    "1m":  pct(price, m1_price),
                    "3m":  pct(price, m3_price),
                    "6m":  pct(price, m6_price),
                },

                "52w": {
                    "high":      round(week52_high, 4) if week52_high else None,
                    "low":       round(week52_low,  4) if week52_low  else None,
                    "dist_high": dist_high,
                    "dist_low":  dist_low,
                },

                "volatility": {
                    "vol_20d": round(vol_20, 4) if vol_20 else None,
                    "vol_60d": round(vol_60, 4) if vol_60 else None,
                },

                "rsi_14":  round(rsi_val, 2) if rsi_val else None,

                "volume": {
                    "today":    int(vol_today)  if vol_today  else None,
                    "avg_20d":  int(vol_avg20)  if vol_avg20  else None,
                    "ratio":    vol_ratio,
                    "high":     vol_ratio > 1.5 if vol_ratio else False,
                },
            }

        except Exception as e:
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # Market breadth / sentiment score
    # ------------------------------------------------------------------

    def _breadth_score(self, sector_data: dict) -> dict:
        """
        Simple market breadth indicator:
        - % of sectors advancing
        - Average sector RSI
        - Breadth label
        """
        changes = []
        rsis    = []

        for v in sector_data.values():
            if isinstance(v, dict) and not v.get("error"):
                if v.get("change") is not None:
                    changes.append(v["change"])
                if v.get("rsi_14") is not None:
                    rsis.append(v["rsi_14"])

        if not changes:
            return {"score": None, "label": "Unknown", "advancing_pct": None}

        advancing_pct  = round(sum(1 for c in changes if c > 0) / len(changes), 3)
        avg_rsi        = round(float(np.mean(rsis)), 2) if rsis else None
        avg_change_pct = round(float(np.mean(changes)) * 100, 3)

        # Composite breadth score [-1, 1]
        score = (advancing_pct - 0.5) * 2  # normalise advancing pct
        if avg_rsi:
            rsi_component = (avg_rsi - 50) / 50   # [-1, 1]
            score = score * 0.6 + rsi_component * 0.4

        score = round(float(np.clip(score, -1, 1)), 4)

        if score > 0.3:
            label = "Bullish"
        elif score > 0.0:
            label = "Mildly Bullish"
        elif score > -0.3:
            label = "Mildly Bearish"
        else:
            label = "Bearish"

        return {
            "score":           score,
            "label":           label,
            "advancing_pct":   advancing_pct,
            "avg_rsi":         avg_rsi,
            "avg_change_pct":  avg_change_pct,
        }

    # ------------------------------------------------------------------
    # Public fetch methods
    # ------------------------------------------------------------------

    def fetch(self) -> dict:
        """Core indices + commodities + crypto."""
        data = {}
        for name, symbol in self.symbols.items():
            data[name] = self._fetch_ticker_stats(symbol)
        return data

    def fetch_sectors(self) -> dict:
        """Sector ETF performance with full stats."""
        data = {}
        for name, symbol in self.sector_etfs.items():
            data[name] = self._fetch_ticker_stats(symbol)
        return data

    def fetch_forex(self) -> dict:
        """Major forex pairs."""
        data = {}
        for name, symbol in self.forex_pairs.items():
            stats = self._fetch_ticker_stats(symbol, period="6mo")
            # Forex has no volume – clean up
            if isinstance(stats, dict):
                stats.pop("volume", None)
            data[name] = stats
        return data

    def fetch_all(self) -> dict:
        """
        Full market overview: indices + sectors + forex + breadth score.
        Single method for the API layer to call.
        """
        overview = self.fetch()
        sectors  = self.fetch_sectors()
        forex    = self.fetch_forex()
        breadth  = self._breadth_score(sectors)

        return {
            "timestamp":      datetime.utcnow().isoformat() + "Z",
            "overview":       overview,
            "sectors":        sectors,
            "forex":          forex,
            "market_breadth": breadth,
        }
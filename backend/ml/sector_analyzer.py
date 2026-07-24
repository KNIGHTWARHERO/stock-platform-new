import yfinance as yf
import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import datetime


class SectorAnalyzer:
    """
    Extended sector analysis:
    - Sector grouping of analysed stocks
    - Sector ETF momentum (1w, 1m, 3m relative performance)
    - Sector rotation signal (which sectors are accelerating/decelerating)
    - Sector valuation proxy (avg P/E via yfinance info)
    - Sector risk (avg volatility of holdings)
    - Best/worst stock within each sector
    """

    # Sector ETF mapping
    SECTOR_ETFS = {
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

    def __init__(self):
        self._sector_cache: dict[str, str]   = {}    # ticker → sector
        self._etf_cache:    dict[str, dict]  = {}    # sector → momentum dict

    # ------------------------------------------------------------------
    # Ticker → Sector resolution
    # ------------------------------------------------------------------

    def get_sector(self, ticker: str) -> str:
        if ticker in self._sector_cache:
            return self._sector_cache[ticker]
        try:
            info   = yf.Ticker(ticker).info
            sector = info.get("sector") or "Unknown"
        except Exception:
            sector = "Unknown"

        self._sector_cache[ticker] = sector
        return sector

    def enrich_with_sectors(self, analyses: list[dict]) -> list[dict]:
        """Adds 'sector' field to each analysis dict in-place."""
        for a in analyses:
            ticker = a.get("ticker", "")
            a["sector"] = self.get_sector(ticker)
        return analyses

    # ------------------------------------------------------------------
    # Group stocks by sector
    # ------------------------------------------------------------------

    def group_by_sector(self, analyses: list[dict]) -> dict[str, list[dict]]:
        sectors: dict[str, list] = defaultdict(list)
        for stock in analyses:
            sector = stock.get("sector") or self.get_sector(stock.get("ticker", ""))
            sectors[sector].append(stock)
        return dict(sectors)

    # ------------------------------------------------------------------
    # Sector ETF momentum
    # ------------------------------------------------------------------

    def _etf_momentum(self, etf_symbol: str) -> dict:
        """Returns performance over multiple horizons for one ETF."""
        if etf_symbol in self._etf_cache:
            return self._etf_cache[etf_symbol]

        try:
            hist  = yf.Ticker(etf_symbol).history(period="6mo")
            close = hist["Close"]

            def pct(n_days):
                if len(close) >= n_days + 1:
                    old = float(close.iloc[-(n_days + 1)])
                    new = float(close.iloc[-1])
                    return round((new - old) / old, 4)
                return None

            log_ret = np.log(close / close.shift(1)).dropna()
            vol_20  = float(log_ret.rolling(20).std().iloc[-1] * np.sqrt(252)) \
                      if len(log_ret) >= 20 else None

            result = {
                "1w":  pct(5),
                "1m":  pct(21),
                "3m":  pct(63),
                "6m":  pct(126),
                "vol": round(vol_20, 4) if vol_20 else None,
            }
        except Exception:
            result = {"1w": None, "1m": None, "3m": None, "6m": None, "vol": None}

        self._etf_cache[etf_symbol] = result
        return result

    def sector_momentum(self) -> dict[str, dict]:
        """Returns momentum stats for all tracked sector ETFs."""
        output = {}
        for sector, etf in self.SECTOR_ETFS.items():
            output[sector] = {"etf": etf, **self._etf_momentum(etf)}
        return output

    # ------------------------------------------------------------------
    # Sector rotation signal
    # ------------------------------------------------------------------

    def rotation_signal(self) -> dict:
        """
        Compares 1-month vs 3-month performance to detect acceleration.
        Sectors with 1m > 3m are accelerating (bullish rotation).
        """
        momentum = self.sector_momentum()
        signals  = {}

        for sector, data in momentum.items():
            m1 = data.get("1m")
            m3 = data.get("3m")
            if m1 is None or m3 is None:
                signals[sector] = "Unknown"
                continue

            diff = m1 - m3
            if diff > 0.02:
                signals[sector] = "Accelerating ↑"
            elif diff > 0:
                signals[sector] = "Mildly Accelerating"
            elif diff > -0.02:
                signals[sector] = "Decelerating"
            else:
                signals[sector] = "Rotating Out ↓"

        # Best and worst sectors by 1-month performance
        valid = {s: d["1m"] for s, d in momentum.items() if d.get("1m") is not None}
        best  = max(valid, key=valid.get) if valid else None
        worst = min(valid, key=valid.get) if valid else None

        return {
            "sector_signals": signals,
            "best_sector_1m": best,
            "worst_sector_1m": worst,
            "timestamp":       datetime.utcnow().isoformat() + "Z",
        }

    # ------------------------------------------------------------------
    # Per-sector summary from ranked stock data
    # ------------------------------------------------------------------

    def sector_summary(self, analyses: list[dict]) -> dict[str, dict]:
        """
        Given a list of full_analysis dicts (with 'sector' field populated),
        returns per-sector aggregated stats.
        """
        grouped = self.group_by_sector(analyses)
        summary = {}

        for sector, stocks in grouped.items():
            returns = []
            sentiment_scores = []
            var_95s  = []
            signals  = []

            for s in stocks:
                forecast = s.get("forecast") or {}
                risk     = s.get("risk") or {}

                er = forecast.get("expected_return")
                ss = s.get("sentiment_score")
                v  = risk.get("var_95")
                sig = s.get("signal", "HOLD")

                if er  is not None: returns.append(float(er))
                if ss  is not None: sentiment_scores.append(float(ss))
                if v   is not None: var_95s.append(float(v))
                signals.append(sig)

            buy_pct  = signals.count("BUY")  / len(signals) if signals else 0
            sell_pct = signals.count("SELL") / len(signals) if signals else 0

            # Best and worst stock by expected return
            sorted_by_return = sorted(
                stocks,
                key=lambda x: float((x.get("forecast") or {}).get("expected_return") or 0),
                reverse=True,
            )
            best  = sorted_by_return[0]["ticker"]  if sorted_by_return else None
            worst = sorted_by_return[-1]["ticker"] if sorted_by_return else None

            summary[sector] = {
                "stock_count":          len(stocks),
                "tickers":              [s["ticker"] for s in stocks],
                "avg_expected_return":  round(float(np.mean(returns)), 4)        if returns else None,
                "avg_sentiment":        round(float(np.mean(sentiment_scores)), 4) if sentiment_scores else None,
                "avg_var_95":           round(float(np.mean(var_95s)), 4)        if var_95s else None,
                "buy_pct":              round(buy_pct,  3),
                "sell_pct":             round(sell_pct, 3),
                "best_stock":           best,
                "worst_stock":          worst,
                "sector_signal":        "BUY" if buy_pct >= 0.6 else
                                        "SELL" if sell_pct >= 0.6 else "HOLD",
            }

        return summary

    # ------------------------------------------------------------------
    # Build sector_map dict for RankingEngine
    # ------------------------------------------------------------------

    def build_sector_map(self, tickers: list[str]) -> dict[str, str]:
        """Returns {ticker: sector} for use by RankingEngine."""
        return {t: self.get_sector(t) for t in tickers}
import numpy as np
from collections import defaultdict


class RankingEngine:
    """
    Extended ranking engine:
    - Composite score (sentiment + return + risk + momentum + MC probability)
    - Kelly criterion position sizing
    - Sector-adjusted scores (avoid over-concentrating in one sector)
    - Confidence-weighted ranking
    - Portfolio weight allocation
    """

    def __init__(self):
        self.weights = {
            "sentiment":       0.25,
            "expected_return": 0.30,
            "risk":           -0.15,
            "momentum":        0.15,
            "mc_prob_profit":  0.10,
            "uncertainty":    -0.05,   # penalise high model uncertainty
        }

        self.kelly_fraction = 0.25    # fractional Kelly (conservative)
        self.max_position   = 0.20    # cap any single position at 20%
        self.sector_penalty = 0.10    # penalty per additional stock in same sector

    # ------------------------------------------------------------------
    # Feature extractors
    # ------------------------------------------------------------------

    def _safe(self, val, default=0.0) -> float:
        try:
            v = float(val)
            return default if (v != v or abs(v) == float("inf")) else v
        except (TypeError, ValueError):
            return default

    def _momentum_score(self, forecast: dict) -> float:
        """Uses LSTM vs XGBoost agreement as momentum signal."""
        lstm_r = self._safe(forecast.get("lstm_return"))
        xgb_r  = self._safe(forecast.get("xgb_return"))
        # Agreement between models amplifies confidence
        if lstm_r * xgb_r > 0:           # same direction
            return abs(lstm_r + xgb_r) / 2
        return 0.0                        # disagreement → neutral

    def _mc_prob(self, mc: dict) -> float:
        return self._safe(mc.get("prob_profit")) if isinstance(mc, dict) else 0.5

    def _uncertainty(self, forecast: dict) -> float:
        return self._safe(forecast.get("uncertainty"), 0.05)

    # ------------------------------------------------------------------
    # Core scoring
    # ------------------------------------------------------------------

    def compute_score(self, analysis: dict) -> float:
        forecast  = analysis.get("forecast") or {}
        risk_dict = analysis.get("risk") or {}
        mc_dict   = analysis.get("monte_carlo") or {}

        sentiment       = self._safe(analysis.get("sentiment_score"))
        expected_return = self._safe(forecast.get("expected_return"))
        risk            = abs(self._safe(risk_dict.get("var_95")))
        momentum        = self._momentum_score(forecast)
        mc_prob         = self._mc_prob(mc_dict)
        uncertainty     = self._uncertainty(forecast)

        score = (
            sentiment       * self.weights["sentiment"]       +
            expected_return * self.weights["expected_return"] +
            risk            * self.weights["risk"]            +
            momentum        * self.weights["momentum"]        +
            mc_prob         * self.weights["mc_prob_profit"]  +
            uncertainty     * self.weights["uncertainty"]
        )
        return float(score)

    # ------------------------------------------------------------------
    # Kelly criterion position size
    # ------------------------------------------------------------------

    def kelly_size(self, analysis: dict) -> float:
        """
        Fractional Kelly criterion for position sizing.
        Kelly f* = (p*b - q) / b
          p = probability of profit (from MC)
          b = expected gain / expected loss (from VaR)
          q = 1 - p
        """
        mc       = analysis.get("monte_carlo") or {}
        risk     = analysis.get("risk") or {}
        forecast = analysis.get("forecast") or {}

        p  = self._safe(mc.get("prob_profit"), 0.5)
        q  = 1 - p
        er = abs(self._safe(forecast.get("expected_return"), 0.01))
        el = abs(self._safe(risk.get("var_95"), 0.02))

        if el < 1e-6:
            return 0.0

        b       = er / el
        kelly_f = (p * b - q) / (b + 1e-9)
        kelly_f = max(0.0, kelly_f)                       # no short positions here
        sized   = kelly_f * self.kelly_fraction            # fractional Kelly
        return round(min(sized, self.max_position), 4)     # cap at max_position

    # ------------------------------------------------------------------
    # Sector concentration penalty
    # ------------------------------------------------------------------

    def apply_sector_penalty(self, ranked: list[dict], sector_map: dict) -> list[dict]:
        """
        sector_map: {ticker: sector_name}
        Penalises stocks beyond the first in each sector.
        """
        seen_sectors = defaultdict(int)
        for item in ranked:
            sector = sector_map.get(item["ticker"], "Unknown")
            if seen_sectors[sector] > 0:
                penalty = self.sector_penalty * seen_sectors[sector]
                item["score"]            = round(item["score"] - penalty, 6)
                item["sector_penalty"]   = round(penalty, 4)
            else:
                item["sector_penalty"]   = 0.0
            item["sector"]           = sector
            seen_sectors[sector]    += 1
        return sorted(ranked, key=lambda x: x["score"], reverse=True)

    # ------------------------------------------------------------------
    # Portfolio weight allocation
    # ------------------------------------------------------------------

    def allocate_weights(self, ranked: list[dict]) -> list[dict]:
        """
        Normalise Kelly sizes to sum to ≤ 1.
        Stocks with SELL signal get 0 weight.
        """
        total_kelly = sum(
            item["kelly_size"]
            for item in ranked
            if item.get("signal") != "SELL" and item["kelly_size"] > 0
        )

        for item in ranked:
            if item.get("signal") == "SELL" or item["kelly_size"] <= 0:
                item["portfolio_weight"] = 0.0
            else:
                raw_w = item["kelly_size"] / (total_kelly + 1e-9)
                item["portfolio_weight"] = round(min(raw_w, self.max_position), 4)

        return ranked

    # ------------------------------------------------------------------
    # Confidence band
    # ------------------------------------------------------------------

    def _confidence_label(self, uncertainty: float) -> str:
        if uncertainty < 0.02:
            return "Very High"
        elif uncertainty < 0.05:
            return "High"
        elif uncertainty < 0.10:
            return "Moderate"
        return "Low"

    # ------------------------------------------------------------------
    # Main rank method
    # ------------------------------------------------------------------

    def rank(self, analyses: list[dict],
             sector_map: dict = None) -> list[dict]:
        """
        Parameters
        ----------
        analyses   : list of full_analysis() dicts
        sector_map : optional {ticker: sector} for sector penalty

        Returns
        -------
        Sorted list of ranked stock dicts with scores, signals, sizing.
        """
        valid = [
            s for s in (analyses or [])
            if s
            and not s.get("error")
            and isinstance(s.get("forecast"), dict)
            and isinstance(s.get("risk"), dict)
            and s.get("ticker")
        ]

        ranked = []
        for stock in valid:
            forecast = stock.get("forecast") or {}
            risk     = stock.get("risk") or {}
            mc       = stock.get("monte_carlo") or {}

            kelly = self.kelly_size(stock)
            uncertainty = self._uncertainty(forecast)

            ranked.append({
                "ticker":            stock["ticker"],
                "score":             round(self.compute_score(stock), 6),
                "signal":            stock.get("signal", "HOLD"),
                "expected_return":   self._safe(forecast.get("expected_return")),
                "predicted_price":   self._safe(forecast.get("predicted_price")),
                "lower_bound":       self._safe(forecast.get("lower_bound")),
                "upper_bound":       self._safe(forecast.get("upper_bound")),
                "sentiment_score":   self._safe(stock.get("sentiment_score")),
                "risk_level":        risk.get("level", "Unknown"),
                "var_95":            self._safe(risk.get("var_95")),
                "cvar_95":           self._safe(risk.get("cvar_95")),
                "mc_prob_profit":    self._safe(mc.get("prob_profit")),
                "mc_expected_30d":   self._safe(mc.get("expected_price_30d")),
                "kelly_size":        kelly,
                "uncertainty":       round(uncertainty, 4),
                "confidence":        self._confidence_label(uncertainty),
                "rank":              0,
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)

        # Sector penalty (optional)
        if sector_map:
            ranked = self.apply_sector_penalty(ranked, sector_map)

        # Portfolio weights
        ranked = self.allocate_weights(ranked)

        # Final rank numbers
        for i, item in enumerate(ranked):
            item["rank"] = i + 1

        return ranked

    # ------------------------------------------------------------------
    # Summary stats for the portfolio
    # ------------------------------------------------------------------

    def portfolio_summary(self, ranked: list[dict]) -> dict:
        """High-level summary of the ranked portfolio."""
        buys  = [r for r in ranked if r.get("signal") == "BUY"]
        sells = [r for r in ranked if r.get("signal") == "SELL"]
        holds = [r for r in ranked if r.get("signal") == "HOLD"]

        allocated = [r for r in ranked if r.get("portfolio_weight", 0) > 0]
        total_w   = sum(r["portfolio_weight"] for r in allocated)

        avg_return = float(np.mean([r["expected_return"] for r in ranked])) \
                     if ranked else 0.0
        avg_risk   = float(np.mean([abs(r["var_95"]) for r in ranked])) \
                     if ranked else 0.0

        return {
            "total_stocks":    len(ranked),
            "buy_count":       len(buys),
            "sell_count":      len(sells),
            "hold_count":      len(holds),
            "allocated_count": len(allocated),
            "total_weight":    round(total_w, 4),
            "cash_reserve":    round(1 - total_w, 4),
            "avg_expected_return": round(avg_return, 4),
            "avg_var_95":          round(avg_risk, 4),
            "top_pick":        ranked[0]["ticker"] if ranked else None,
        }
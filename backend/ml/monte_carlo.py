import numpy as np
import yfinance as yf
import pandas as pd
from scipy.stats import norm, t as student_t


class MonteCarloSimulator:
    """
    Geometric Brownian Motion simulation extended with:
    - Fat-tailed Student-t shocks
    - Conditional Value at Risk (CVaR / Expected Shortfall)
    - Regime detection (low/high volatility)
    - Probability of profit / loss thresholds
    - Path statistics
    """

    def __init__(self, simulations: int = 5000, days: int = 30,
                 use_fat_tails: bool = True, df_t: float = 5.0):
        self.simulations   = simulations
        self.days          = days
        self.use_fat_tails = use_fat_tails
        self.df_t          = df_t            # degrees of freedom for Student-t

    # ------------------------------------------------------------------
    # Regime detection via realised volatility
    # ------------------------------------------------------------------

    def detect_regime(self, ticker: str) -> str:
        """
        Downloads recent data and computes 20-day vs 60-day realised vol.
        Returns 'low_vol' | 'high_vol' | 'unknown'.
        """
        try:
            df      = yf.download(ticker, period="6mo", interval="1d", progress=False)
            close   = df["Close"].squeeze()
            log_ret = np.log(close / close.shift(1)).dropna()

            vol_20  = log_ret.rolling(20).std().iloc[-1] * np.sqrt(252)
            vol_60  = log_ret.rolling(60).std().iloc[-1] * np.sqrt(252)

            return "high_vol" if vol_20 > vol_60 * 1.2 else "low_vol"
        except Exception:
            return "unknown"

    # ------------------------------------------------------------------
    # Core simulation
    # ------------------------------------------------------------------

    def simulate(self, current_price: float, expected_return: float,
                 volatility: float, ticker: str = None) -> dict:
        """
        Simulates `self.simulations` price paths of `self.days` trading days.

        Parameters
        ----------
        current_price   : latest closing price
        expected_return : annualised expected return (daily drift = / 252)
        volatility      : annualised volatility
        ticker          : optional – used for regime detection

        Returns
        -------
        dict with rich simulation statistics
        """

        # Regime-adjusted volatility
        regime = "unknown"
        if ticker:
            regime = self.detect_regime(ticker)
            if regime == "high_vol":
                volatility *= 1.25   # inflate vol in high-vol regime

        dt    = 1 / 252
        drift = (expected_return - 0.5 * volatility ** 2) * dt
        sigma = volatility * np.sqrt(dt)

        # Build price paths
        price_paths    = np.zeros((self.simulations, self.days))
        price_paths[:, 0] = current_price

        for t in range(1, self.days):
            if self.use_fat_tails:
                # Student-t shocks: heavier tails than Gaussian
                z = student_t.rvs(df=self.df_t, size=self.simulations)
                # Rescale to unit variance
                z = z / np.sqrt(self.df_t / (self.df_t - 2))
            else:
                z = np.random.normal(0, 1, self.simulations)

            price_paths[:, t] = price_paths[:, t - 1] * np.exp(drift + sigma * z)

        final_prices = price_paths[:, -1]

        # ---------- Statistics ----------
        expected_price = float(np.mean(final_prices))
        median_price   = float(np.median(final_prices))
        std_price      = float(np.std(final_prices))

        # Percentile confidence bands
        p5   = float(np.percentile(final_prices, 5))
        p25  = float(np.percentile(final_prices, 25))
        p75  = float(np.percentile(final_prices, 75))
        p95  = float(np.percentile(final_prices, 95))

        # VaR (loss relative to current price)
        var_95 = float((current_price - p5)  / current_price)
        var_99 = float((current_price - np.percentile(final_prices, 1)) / current_price)

        # CVaR / Expected Shortfall at 95 %
        tail_95  = final_prices[final_prices <= p5]
        cvar_95  = float((current_price - tail_95.mean()) / current_price) \
                   if len(tail_95) > 0 else var_95

        # Probability metrics
        prob_profit      = float(np.mean(final_prices > current_price))
        prob_5pct_gain   = float(np.mean(final_prices > current_price * 1.05))
        prob_10pct_loss  = float(np.mean(final_prices < current_price * 0.90))

        # Max drawdown across all paths (average)
        peak       = np.maximum.accumulate(price_paths, axis=1)
        drawdowns  = (price_paths - peak) / (peak + 1e-9)
        avg_max_dd = float(drawdowns.min(axis=1).mean())

        # Representative paths for charting (sample 200 paths)
        sample_idx   = np.random.choice(self.simulations, size=min(200, self.simulations),
                                        replace=False)
        sample_paths = price_paths[sample_idx].tolist()

        return {
            # Core outputs
            "expected_price_30d": round(expected_price, 4),
            "median_price_30d":   round(median_price,   4),
            "std_price_30d":      round(std_price,      4),

            # Confidence bands
            "percentile_5":       round(p5,  4),
            "percentile_25":      round(p25, 4),
            "percentile_75":      round(p75, 4),
            "percentile_95":      round(p95, 4),

            # Legacy keys (backwards compatible)
            "worst_case_5pct":    round(p5,  4),
            "best_case_95pct":    round(p95, 4),

            # Risk metrics
            "var_95":             round(var_95,  4),
            "var_99":             round(var_99,  4),
            "cvar_95":            round(cvar_95, 4),
            "avg_max_drawdown":   round(avg_max_dd, 4),

            # Probabilities
            "prob_profit":        round(prob_profit,     4),
            "prob_5pct_gain":     round(prob_5pct_gain,  4),
            "prob_10pct_loss":    round(prob_10pct_loss, 4),

            # Meta
            "simulations":        self.simulations,
            "days":               self.days,
            "regime":             regime,
            "fat_tails":          self.use_fat_tails,

            # For charting
            "sample_paths":       sample_paths,
        }
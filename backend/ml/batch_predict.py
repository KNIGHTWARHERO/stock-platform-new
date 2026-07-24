"""
batch_predict.py
----------------
High-level orchestration layer.
Runs the full ML pipeline across a list of tickers, ranks results,
adds sector context, and returns a portfolio-ready report.
"""

import os
from ml.stock_ai       import AdvancedStockAI
from ml.ranking_engine import RankingEngine
from ml.sector_analyzer import SectorAnalyzer
from ml.market_overview import MarketOverview


def run_batch(
    tickers:      list[str],
    alpha_key:    str = None,
    finnhub_key:  str = None,
    guardian_key: str = None,
    max_workers:  int = 4,
    run_backtest: bool = False,
    sector_penalty: bool = True,
) -> dict:
    """
    Full pipeline for a list of tickers.

    Parameters
    ----------
    tickers       : list of ticker symbols e.g. ["AAPL", "MSFT", "TSLA"]
    alpha_key     : AlphaVantage API key  (falls back to ALPHA_KEY env var)
    finnhub_key   : Finnhub API key       (falls back to FINNHUB_KEY env var)
    guardian_key  : Guardian API key      (falls back to GUARDIAN_KEY env var)
    max_workers   : parallel threads for batch analysis
    run_backtest  : include 60-day walk-forward backtest per stock
    sector_penalty: apply sector concentration penalty in ranking

    Returns
    -------
    {
        "market":       { market overview snapshot },
        "analyses":     [ full_analysis per ticker ],
        "ranked":       [ ranked + sized stocks ],
        "sector_summary":  { per-sector aggregated stats },
        "rotation":        { sector rotation signals },
        "portfolio":       { portfolio-level summary },
        "correlation":     { correlation matrix },
    }
    """

    # API keys
    alpha_key    = alpha_key    or os.getenv("ALPHA_KEY",    "demo")
    finnhub_key  = finnhub_key  or os.getenv("FINNHUB_KEY",  "demo")
    guardian_key = guardian_key or os.getenv("GUARDIAN_KEY", "test")

    # Initialise components
    ai       = AdvancedStockAI(alpha_key, finnhub_key, guardian_key)
    ranker   = RankingEngine()
    sector   = SectorAnalyzer()
    market   = MarketOverview()

    # 1. Market snapshot
    market_data = market.fetch_all()

    # 2. Full per-stock analysis (parallel)
    analyses = ai.batch_analysis(tickers, max_workers=max_workers,
                                  run_backtest=run_backtest)

    # 3. Enrich with sectors
    analyses = sector.enrich_with_sectors(analyses)

    # 4. Build sector map for ranking
    sector_map = {a["ticker"]: a.get("sector", "Unknown") for a in analyses}

    # 5. Rank + size
    ranked = ranker.rank(
        analyses,
        sector_map=sector_map if sector_penalty else None,
    )

    # 6. Sector summary + rotation
    sector_summary  = sector.sector_summary(analyses)
    rotation        = sector.rotation_signal()

    # 7. Portfolio summary
    portfolio_stats = ranker.portfolio_summary(ranked)

    # 8. Correlation matrix
    correlation = ai.portfolio_correlation(tickers)

    return {
        "market":          market_data,
        "analyses":        analyses,
        "ranked":          ranked,
        "sector_summary":  sector_summary,
        "rotation":        rotation,
        "portfolio":       portfolio_stats,
        "correlation":     correlation,
    }


# ------------------------------------------------------------------
# Quick CLI usage: python -m ml.batch_predict AAPL MSFT TSLA GOOGL
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys, json

    tickers = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL", "MSFT", "TSLA"]
    print(f"Running batch analysis for: {tickers}\n")

    report = run_batch(tickers)

    # Pretty print ranked results
    print("=== RANKED RESULTS ===")
    for r in report["ranked"]:
        print(
            f"#{r['rank']:>2} {r['ticker']:<6} | {r['signal']:<4} | "
            f"score={r['score']:+.4f} | return={r['expected_return']:+.2%} | "
            f"risk={r['risk_level']:<8} | weight={r['portfolio_weight']:.1%}"
        )

    print("\n=== PORTFOLIO SUMMARY ===")
    print(json.dumps(report["portfolio"], indent=2))

    print("\n=== SECTOR ROTATION ===")
    for s, sig in report["rotation"]["sector_signals"].items():
        print(f"  {s:<20} {sig}")
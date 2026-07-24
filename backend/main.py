import os
import time
import threading
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import requests as http_requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

load_dotenv()

from ml.stock_ai import AdvancedStockAI
from ml.ranking_engine import RankingEngine
from ml.sector_analyzer import SectorAnalyzer
from ml.market_overview import MarketOverview

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("yfinance").setLevel(logging.ERROR)

# ── ENV ──────────────────────────────────────────────────────────────────────
ALPHA_KEY    = os.getenv("ALPHA_VANTAGE", os.getenv("ALPHA_KEY",    ""))
FINNHUB_KEY  = os.getenv("FINNHUB",       os.getenv("NEXT_PUBLIC_FINNHUB_API_KEY", os.getenv("FINNHUB_KEY", "")))
GUARDIAN_KEY = os.getenv("GUARDIAN",      os.getenv("NEXT_PUBLIC_GUARDIAN_KEY",    os.getenv("GUARDIAN_KEY", "")))

logger.info(f"API Keys — Finnhub: {'✓' if FINNHUB_KEY else '✗'} | Alpha: {'✓' if ALPHA_KEY else '✗'} | Guardian: {'✓' if GUARDIAN_KEY else '✗'}")

# ── APP ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "StockSphere — AI Quant Engine",
    description = "News-driven stock discovery + ML prediction engine",
    version     = "3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ── AI SYSTEMS ───────────────────────────────────────────────────────────────
logger.info("Initializing AI systems...")
ai              = AdvancedStockAI(ALPHA_KEY, FINNHUB_KEY, GUARDIAN_KEY)
ranker          = RankingEngine()
sector_analyzer = SectorAnalyzer()
market_overview = MarketOverview()
logger.info("AI systems initialized successfully")

# ── COMPANY NAME LOOKUP ───────────────────────────────────────────────────────
# Simple dict cache — no lru_cache, no module-level yfinance import
# yfinance is imported lazily inside the function to avoid Windows DLL crash
_company_name_cache: Dict[str, str] = {}

def get_company_name(ticker: str) -> str:
    """
    Fetches full company name for ANY ticker in the world via yfinance.
    Imported lazily to avoid Windows C-extension crash at module load.
    Cached in a plain dict for the session lifetime.
    """
    if not ticker:
        return ticker
    if ticker in _company_name_cache:
        return _company_name_cache[ticker]
    try:
        import yfinance as yf  # lazy import — avoids module-level crash on Windows
        info = yf.Ticker(ticker).info
        name = (
            info.get("longName") or
            info.get("shortName") or
            info.get("displayName") or
            ""
        )
        result = name.strip() if name else ticker
    except Exception:
        result = ticker
    _company_name_cache[ticker] = result
    return result

def enrich_with_company_names(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add company_name to a list of dicts that have a 'ticker' key."""
    tickers = [a.get("ticker", "") for a in items]
    with ThreadPoolExecutor(max_workers=8) as ex:
        names = list(ex.map(get_company_name, tickers))
    for item, name in zip(items, names):
        item["company_name"] = name
    return items

# ── CACHES ───────────────────────────────────────────────────────────────────
_batch_cache:     dict           = {}
_batch_lock:      threading.Lock = threading.Lock()
_BATCH_TTL:       int            = 120

_news_cache:      dict           = {}
_NEWS_TTL:        int            = 600

_discovery_cache: dict           = {}
_DISCOVERY_TTL:   int            = 900

# ── KEYWORD → TICKER MAP ─────────────────────────────────────────────────────
KEYWORD_TICKER_MAP: Dict[str, List[str]] = {
    "war":               ["LMT", "RTX", "NOC", "BA", "GD", "HII"],
    "conflict":          ["LMT", "RTX", "NOC", "BA", "GD"],
    "ukraine":           ["LMT", "RTX", "NOC", "XOM", "CVX"],
    "russia":            ["XOM", "CVX", "LMT", "RTX", "GOLD"],
    "israel":            ["LMT", "RTX", "NOC", "BA"],
    "china":             ["AAPL", "NVDA", "TSM", "BABA", "JD", "NIO"],
    "taiwan":            ["TSM", "NVDA", "AMAT", "ASML", "INTC"],
    "iran":              ["XOM", "CVX", "COP", "LMT", "RTX"],
    "sanctions":         ["XOM", "CVX", "GOLD", "GLD", "SLV"],
    "nato":              ["LMT", "RTX", "NOC", "BA", "GD"],
    "middle east":       ["XOM", "CVX", "COP", "LMT", "RTX"],
    "oil":               ["XOM", "CVX", "COP", "SLB", "BP", "SHEL"],
    "opec":              ["XOM", "CVX", "COP", "BP", "SHEL"],
    "gas":               ["LNG", "COP", "XOM", "CVX", "SRE"],
    "energy":            ["XOM", "CVX", "NEE", "DUK", "SO", "D"],
    "solar":             ["ENPH", "SEDG", "FSLR", "RUN", "SPWR"],
    "nuclear":           ["CCJ", "UEC", "NNE", "LEU"],
    "gold":              ["GLD", "GDX", "GOLD", "NEM", "AEM"],
    "silver":            ["SLV", "WPM", "PAAS", "AG"],
    "copper":            ["FCX", "SCCO", "TECK", "RIO"],
    "lithium":           ["ALB", "SQM", "LTHM", "LAC", "PLL"],
    "ai":                ["NVDA", "MSFT", "GOOGL", "META", "AMD", "SMCI"],
    "artificial intelligence": ["NVDA", "MSFT", "GOOGL", "META", "AMD"],
    "semiconductor":     ["NVDA", "AMD", "INTC", "TSM", "ASML", "AMAT", "LRCX"],
    "chips":             ["NVDA", "AMD", "INTC", "TSM", "QCOM", "AVGO"],
    "chatgpt":           ["MSFT", "NVDA", "GOOGL", "META"],
    "cloud":             ["MSFT", "AMZN", "GOOGL", "CRM", "SNOW"],
    "cyber":             ["CRWD", "PANW", "ZS", "FTNT", "S"],
    "cybersecurity":     ["CRWD", "PANW", "ZS", "FTNT", "S"],
    "drone":             ["AVAV", "KTOS", "HEI", "BA", "LMT"],
    "space":             ["SPCE", "RKT", "RKLB", "ASTR", "LMT", "BA"],
    "electric vehicle":  ["TSLA", "RIVN", "LCID", "GM", "F", "NIO"],
    "ev":                ["TSLA", "RIVN", "LCID", "GM", "F", "NIO", "XPEV"],
    "autonomous":        ["TSLA", "GOOGL", "UBER", "MBLY"],
    "federal reserve":   ["JPM", "BAC", "GS", "MS", "C", "WFC"],
    "fed":               ["JPM", "BAC", "GS", "MS", "SPY", "TLT"],
    "interest rate":     ["JPM", "BAC", "GS", "MS", "TLT", "BND"],
    "inflation":         ["GLD", "TIP", "XOM", "CVX", "WMT", "COST"],
    "recession":         ["GLD", "TLT", "WMT", "COST", "JNJ", "PG"],
    "bank":              ["JPM", "BAC", "WFC", "C", "GS", "MS"],
    "banking":           ["JPM", "BAC", "WFC", "C", "GS", "MS"],
    "tariff":            ["AAPL", "TSLA", "NIO", "BABA", "AMZN"],
    "trade war":         ["AAPL", "NVDA", "TSM", "BABA", "CAT", "DE"],
    "vaccine":           ["PFE", "MRNA", "JNJ", "BNTX", "AZN"],
    "drug":              ["PFE", "MRNA", "LLY", "ABBV", "BMY", "GILD"],
    "fda":               ["PFE", "MRNA", "LLY", "ABBV", "BMY", "GILD"],
    "cancer":            ["BMY", "MRK", "LLY", "GILD", "REGN"],
    "obesity":           ["LLY", "NVO", "VKTX", "AMGN"],
    "ozempic":           ["NVO", "LLY", "VKTX"],
    "pandemic":          ["PFE", "MRNA", "JNJ", "BNTX", "GILD"],
    "bitcoin":           ["MSTR", "COIN", "MARA", "RIOT", "CLSK"],
    "crypto":            ["COIN", "MSTR", "MARA", "RIOT", "SQ", "PYPL"],
    "ethereum":          ["COIN", "MARA", "RIOT", "MSTR"],
    "blockchain":        ["COIN", "SQ", "IBM", "MSTR"],
    "fintech":           ["SQ", "PYPL", "SOFI", "AFRM", "UPST"],
    "earnings":          ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA"],
    "retail":            ["AMZN", "WMT", "TGT", "COST", "HD"],
    "ecommerce":         ["AMZN", "SHOP", "EBAY", "ETSY"],
    "housing":           ["DHI", "LEN", "PHM", "TOL", "HD", "LOW"],
    "travel":            ["DAL", "UAL", "AAL", "MAR", "HLT", "BKNG"],
    "airline":           ["DAL", "UAL", "AAL", "LUV", "JBLU"],
    "election":          ["LMT", "GEO", "CXW", "PFE", "AMGN"],
    "merger":            ["GS", "MS", "JPM"],
    "acquisition":       ["GS", "MS", "JPM"],
    "layoffs":           ["MSFT", "GOOGL", "META", "AMZN", "ORCL"],
    "strike":            ["UAL", "DAL", "F", "GM", "UPS", "AMZN"],
}

DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "TSLA", "JPM",  "LMT",   "XOM",
]


# ── TICKER DISCOVERY ENGINE ──────────────────────────────────────────────────

class NewsTickerDiscovery:
    def __init__(self, finnhub_key: str, guardian_key: str, alpha_key: str):
        self.finnhub_key  = finnhub_key
        self.guardian_key = guardian_key
        self.alpha_key    = alpha_key

    def _fetch_finnhub_headlines(self) -> List[str]:
        try:
            url  = f"https://finnhub.io/api/v1/news?category=general&token={self.finnhub_key}"
            data = http_requests.get(url, timeout=8).json()
            return [item.get("headline", "") for item in data[:50] if isinstance(item, dict)]
        except Exception:
            return []

    def _fetch_guardian_headlines(self) -> List[str]:
        try:
            url  = (f"https://content.guardianapis.com/search"
                    f"?section=business,technology,world&api-key={self.guardian_key}&page-size=50")
            data = http_requests.get(url, timeout=8).json()
            return [item.get("webTitle", "")
                    for item in data.get("response", {}).get("results", [])]
        except Exception:
            return []

    def _fetch_alpha_headlines(self) -> List[str]:
        try:
            url  = (f"https://www.alphavantage.co/query"
                    f"?function=NEWS_SENTIMENT&topics=financial_markets"
                    f"&apikey={self.alpha_key}&limit=50")
            data = http_requests.get(url, timeout=8).json()
            return [item.get("title", "") for item in data.get("feed", [])]
        except Exception:
            return []

    def discover(self, max_tickers: int = 25) -> Dict[str, Any]:
        headlines = []
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = [
                ex.submit(self._fetch_finnhub_headlines),
                ex.submit(self._fetch_guardian_headlines),
                ex.submit(self._fetch_alpha_headlines),
            ]
            for f in futures:
                try:
                    headlines.extend(f.result())
                except Exception:
                    pass

        if not headlines:
            return {"tickers": DEFAULT_TICKERS, "themes": [], "source": "default"}

        ticker_scores : Dict[str, float] = {}
        ticker_themes : Dict[str, set]   = {}
        matched_themes: List[str]        = []

        for keyword, tickers in KEYWORD_TICKER_MAP.items():
            count = sum(1 for h in headlines if keyword in h.lower())
            if count == 0:
                continue
            matched_themes.append(keyword)
            weight = min(count * 0.5, 3.0)
            for ticker in tickers:
                ticker_scores[ticker] = ticker_scores.get(ticker, 0) + weight
                if ticker not in ticker_themes:
                    ticker_themes[ticker] = set()
                ticker_themes[ticker].add(keyword)

        if not ticker_scores:
            return {"tickers": DEFAULT_TICKERS, "themes": [], "source": "default"}

        ranked       = sorted(ticker_scores.items(), key=lambda x: x[1], reverse=True)
        top_tickers  = [t for t, _ in ranked[:max_tickers]]
        for t in ["AAPL", "MSFT", "NVDA"]:
            if t not in top_tickers:
                top_tickers.append(t)

        return {
            "tickers":        top_tickers,
            "themes":         list(set(matched_themes))[:15],
            "scores":         {t: round(s, 2) for t, s in ranked[:max_tickers]},
            "ticker_themes":  {t: list(v) for t, v in ticker_themes.items()},
            "source":         "news_discovery",
            "headline_count": len(headlines),
        }


discoverer = NewsTickerDiscovery(FINNHUB_KEY, GUARDIAN_KEY, ALPHA_KEY)


def get_discovered_tickers() -> Dict[str, Any]:
    now = time.time()
    if "result" in _discovery_cache:
        if now - _discovery_cache["ts"] < _DISCOVERY_TTL:
            return _discovery_cache["result"]
    result = discoverer.discover(max_tickers=25)
    # Add company names for discovered tickers
    result["company_names"] = {
        t: get_company_name(t) for t in result.get("tickers", [])
    }
    _discovery_cache["result"] = result
    _discovery_cache["ts"]     = now
    return result


# ── NEWS FETCHING HELPERS ────────────────────────────────────────────────────

def _fetch_news_for_ticker(ticker: str) -> List[Dict[str, Any]]:
    now       = time.time()
    cache_key = ticker

    if cache_key in _news_cache:
        if now - _news_cache[cache_key]["ts"] < _NEWS_TTL:
            return _news_cache[cache_key]["articles"]

    articles     = ai.fetch_all_news(ticker)
    company_name = get_company_name(ticker)

    for article in articles:
        title            = (article.get("title", "") + " " + article.get("description", "")).lower()
        themes           = [kw for kw in KEYWORD_TICKER_MAP if kw in title]
        tickers_affected = []
        for kw in themes:
            tickers_affected.extend(KEYWORD_TICKER_MAP[kw])
        article["ticker"]           = ticker
        article["company_name"]     = company_name
        article["themes"]           = themes[:5]
        article["tickers_affected"] = list(set(tickers_affected))[:8]

    _news_cache[cache_key] = {"articles": articles, "ts": now}
    return articles


def _fetch_news_for_tickers(tickers: List[str], max_workers: int = 6) -> List[Dict[str, Any]]:
    all_articles: List[Dict[str, Any]] = []
    seen_titles:  set                  = set()

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_fetch_news_for_ticker, t): t for t in tickers}
        for future in as_completed(futures):
            try:
                articles = future.result()
                for article in articles:
                    title = article.get("title", "")
                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        all_articles.append(article)
            except Exception as e:
                logger.warning(f"News fetch failed for {futures[future]}: {e}")

    all_articles.sort(key=lambda a: str(a.get("publishedAt", "")), reverse=True)
    return all_articles


def _group_news_by_ticker(
    articles: List[Dict[str, Any]],
    analyses: List[Dict[str, Any]],
) -> Dict[str, Any]:
    analysis_map = {a.get("ticker"): a for a in analyses if a.get("ticker")}
    grouped: Dict[str, Dict[str, Any]] = {}

    for article in articles:
        ticker = article.get("ticker", "UNKNOWN")
        if ticker not in grouped:
            analysis = analysis_map.get(ticker, {})
            grouped[ticker] = {
                "ticker":          ticker,
                "company_name":    get_company_name(ticker),
                "signal":          analysis.get("signal", "HOLD"),
                "forecast":        analysis.get("forecast", {}),
                "risk":            analysis.get("risk", {}),
                "sentiment_score": analysis.get("sentiment_score", 0),
                "articles":        [],
            }
        grouped[ticker]["articles"].append(article)

    return dict(sorted(grouped.items(), key=lambda x: len(x[1]["articles"]), reverse=True))


# ── CORE PIPELINE ────────────────────────────────────────────────────────────

def _run_batch_with_ai(
    tickers:      List[str],
    max_workers:  int  = 6,
    run_backtest: bool = False,
) -> Dict[str, Any]:
    cache_key = ",".join(sorted(tickers))
    now       = time.time()

    if cache_key in _batch_cache:
        if now - _batch_cache[cache_key]["ts"] < _BATCH_TTL:
            logger.info("Cache hit — returning batch result instantly")
            return _batch_cache[cache_key]["result"]

    with _batch_lock:
        now = time.time()
        if cache_key in _batch_cache:
            if now - _batch_cache[cache_key]["ts"] < _BATCH_TTL:
                logger.info("Cache hit after lock")
                return _batch_cache[cache_key]["result"]

        logger.info(f"Running full pipeline for {len(tickers)} tickers")

        analyses = ai.batch_analysis(
            tickers      = tickers,
            max_workers  = max_workers,
            run_backtest = run_backtest,
        )

        # Enrich with full company names (lazy yfinance import inside get_company_name)
        analyses = enrich_with_company_names(analyses)

        analyses = sector_analyzer.enrich_with_sectors(analyses)

        valid = [
            s for s in analyses
            if s and not s.get("error")
            and isinstance(s.get("forecast"), dict)
            and isinstance(s.get("risk"),     dict)
        ]

        sector_map = {a.get("ticker"): a.get("sector", "Unknown") for a in valid}
        ranked     = ranker.rank(valid, sector_map=sector_map) if valid else []

        # Enrich ranked with company names
        for r in ranked:
            r["company_name"] = get_company_name(r.get("ticker", ""))

        portfolio_stats = ranker.portfolio_summary(ranked) if ranked else {}

        result = {
            "analyses":  analyses,
            "ranked":    ranked,
            "portfolio": portfolio_stats,
            "sectors":   sector_analyzer.sector_summary(analyses),
            "rotation":  sector_analyzer.rotation_signal(),
            "count":     len(analyses),
            "tickers":   tickers,
        }

        _batch_cache[cache_key] = {"result": result, "ts": time.time()}
        logger.info(f"Pipeline complete — {len(analyses)} analysed, {len(ranked)} ranked")
        return result


def _safe_batch(tickers: List[str]) -> List[Dict[str, Any]]:
    try:
        return _run_batch_with_ai(tickers).get("analyses", [])
    except Exception as e:
        logger.error(f"[batch error] {e}")
        return []


# ── REQUEST MODELS ───────────────────────────────────────────────────────────

class BatchRequest(BaseModel):
    tickers:      List[str]
    max_workers:  int  = 6
    run_backtest: bool = False


class DiscoverAndAnalyzeRequest(BaseModel):
    max_tickers:  int  = 20
    max_workers:  int  = 6
    run_backtest: bool = False


class NewsRequest(BaseModel):
    tickers:     List[str]
    limit:       int = 10
    max_workers: int = 6


# ── ROUTES ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"service": "StockSphere", "version": "3.0.0", "status": "running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/discover")
def discover_stocks():
    return get_discovered_tickers()


@app.post("/discover/analyze")
def discover_and_analyze(data: DiscoverAndAnalyzeRequest):
    discovery = get_discovered_tickers()
    tickers   = discovery["tickers"][:data.max_tickers] or DEFAULT_TICKERS
    result              = _run_batch_with_ai(tickers, data.max_workers, data.run_backtest)
    result["discovery"] = discovery
    return result


@app.post("/predict/batch")
def predict_batch(data: BatchRequest):
    if not data.tickers:
        raise HTTPException(status_code=400, detail="tickers list is empty")
    try:
        return _run_batch_with_ai(data.tickers, data.max_workers, data.run_backtest)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predict/{ticker}")
def predict_stock(ticker: str):
    try:
        result = ai.full_analysis(ticker.upper())
        result["company_name"] = get_company_name(ticker.upper())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rank")
def rank_stocks(data: BatchRequest):
    if not data.tickers:
        raise HTTPException(status_code=400, detail="tickers list is empty")
    try:
        analyses = _safe_batch(data.tickers)
        if not analyses:
            return {"ranked": [], "portfolio": {}, "count": 0}
        valid = [s for s in analyses if s and not s.get("error")
                 and isinstance(s.get("forecast"), dict)
                 and isinstance(s.get("risk"), dict)]
        if not valid:
            return {"ranked": [], "portfolio": {}, "count": 0}
        sector_map      = {a.get("ticker"): a.get("sector", "Unknown") for a in valid}
        ranked          = ranker.rank(valid, sector_map=sector_map)
        for r in ranked:
            r["company_name"] = get_company_name(r.get("ticker", ""))
        portfolio_stats = ranker.portfolio_summary(ranked)
        return {"ranked": ranked, "portfolio": portfolio_stats, "count": len(ranked)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sectors")
def sector_dashboard(data: BatchRequest):
    if not data.tickers:
        raise HTTPException(status_code=400, detail="tickers list is empty")
    try:
        analyses       = _safe_batch(data.tickers)
        if not analyses:
            return {"sectors": {}, "rotation": {}, "count": 0}
        analyses       = sector_analyzer.enrich_with_sectors(analyses)
        sector_summary = sector_analyzer.sector_summary(analyses)
        rotation       = sector_analyzer.rotation_signal()
        return {"sectors": sector_summary, "rotation": rotation, "count": len(sector_summary)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/market")
def get_market():
    try:
        return {"status": "success", "data": market_overview.fetch_all()}
    except Exception as e:
        return {"status": "error", "error": str(e), "data": {}}


@app.get("/market/regime")
def market_regime():
    try:
        return {
            "regime":          market_overview.get_market_regime(),
            "yield_curve":     market_overview.get_yield_curve_signal(),
            "sector_momentum": market_overview.get_sector_momentum(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/news")
def global_news(limit: int = 20):
    try:
        finnhub_news, guardian_news = [], []
        try:
            finnhub_news  = ai.fetch_finnhub_news("market") or []
        except Exception:
            pass
        try:
            guardian_news = ai.fetch_guardian_news("stocks") or []
        except Exception:
            pass
        news = finnhub_news + guardian_news
        for article in news:
            title            = (article.get("title", "") + " " + article.get("description", "")).lower()
            themes           = [kw for kw in KEYWORD_TICKER_MAP if kw in title]
            tickers_affected = []
            for kw in themes:
                tickers_affected.extend(KEYWORD_TICKER_MAP[kw])
            article["themes"]           = themes[:5]
            article["tickers_affected"] = list(set(tickers_affected))[:8]
        return {"count": len(news), "news": news[:limit],
                "finnhub_count": len(finnhub_news), "guardian_count": len(guardian_news)}
    except Exception as e:
        return {"count": 0, "news": [], "error": str(e)}


@app.post("/news/for-tickers")
def news_for_tickers(data: NewsRequest):
    if not data.tickers:
        raise HTTPException(status_code=400, detail="tickers list is empty")
    try:
        logger.info(f"Fetching targeted news for {len(data.tickers)} tickers")
        cached   = _batch_cache.get(",".join(sorted(data.tickers)), {})
        analyses = cached.get("result", {}).get("analyses", []) if cached else []

        all_articles = _fetch_news_for_tickers(data.tickers, data.max_workers)

        # Fallback to general market news if per-ticker APIs returned nothing
        if not all_articles:
            logger.warning("No per-ticker news — falling back to general market news")
            try:
                fallback = ai.fetch_finnhub_news("market") or []
                for article in fallback:
                    title    = (article.get("title", "") + " " + article.get("description", "")).lower()
                    themes   = [kw for kw in KEYWORD_TICKER_MAP if kw in title]
                    relevant = []
                    for kw in themes:
                        relevant.extend([t for t in KEYWORD_TICKER_MAP[kw] if t in data.tickers])
                    if relevant:
                        article["ticker"]           = relevant[0]
                        article["company_name"]     = get_company_name(relevant[0])
                        article["themes"]           = themes[:5]
                        article["tickers_affected"] = list(set(relevant))[:8]
                        all_articles.append(article)
            except Exception as e:
                logger.warning(f"Fallback news failed: {e}")

        # Per-ticker article limit
        ticker_counts: Dict[str, int] = {}
        limited: List[Dict]           = []
        for article in all_articles:
            t = article.get("ticker", "")
            if ticker_counts.get(t, 0) < data.limit:
                limited.append(article)
                ticker_counts[t] = ticker_counts.get(t, 0) + 1
        all_articles = limited

        grouped = _group_news_by_ticker(all_articles, analyses)
        return {"flat": all_articles, "grouped": grouped, "total": len(all_articles), "tickers": data.tickers}
    except Exception as e:
        logger.error(f"News for tickers error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/company/{ticker}")
def company_info(ticker: str):
    """Get full company name for any ticker in the world."""
    t = ticker.upper()
    return {"ticker": t, "company_name": get_company_name(t)}


@app.post("/companies")
def bulk_company_names(data: BatchRequest):
    """Bulk company name lookup."""
    with ThreadPoolExecutor(max_workers=8) as ex:
        names = list(ex.map(get_company_name, [t.upper() for t in data.tickers]))
    return {t: n for t, n in zip(data.tickers, names)}


@app.get("/themes")
def get_active_themes():
    try:
        discovery     = get_discovered_tickers()
        scores        = discovery.get("scores", {})
        themes        = discovery.get("themes", [])
        theme_details = {theme: {"tickers": KEYWORD_TICKER_MAP.get(theme, []), "ticker_count": len(KEYWORD_TICKER_MAP.get(theme, []))} for theme in themes}
        return {"active_themes": theme_details, "top_tickers": list(scores.keys())[:10],
                "headline_count": discovery.get("headline_count", 0), "discovery_source": discovery.get("source", "unknown")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/portfolio/analyze")
def analyze_portfolio(data: BatchRequest):
    if not data.tickers:
        raise HTTPException(status_code=400, detail="tickers list is empty")
    try:
        return _run_batch_with_ai(data.tickers, data.max_workers, data.run_backtest)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── STARTUP / SHUTDOWN ───────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("StockSphere AI Quant Engine v3.0 — Starting")
    logger.info("=" * 60)

    def warm_up():
        try:
            logger.info("[warmup] Discovering tickers from live news...")
            discovery = get_discovered_tickers()
            tickers   = discovery["tickers"][:15]
            logger.info(f"[warmup] Discovered: {tickers}")
            logger.info(f"[warmup] Themes: {discovery.get('themes', [])[:5]}")

            logger.info("[warmup] Fetching company names...")
            with ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(get_company_name, tickers))
            logger.info("[warmup] Company names cached")

            logger.info("[warmup] Pre-training models...")
            _run_batch_with_ai(tickers=tickers, max_workers=6)

            logger.info("[warmup] Pre-fetching news...")
            _fetch_news_for_tickers(tickers, max_workers=6)

            logger.info("[warmup] Complete — all models, names and news cached")
        except Exception as e:
            logger.warning(f"[warmup] Failed: {e}")

    threading.Thread(target=warm_up, daemon=True).start()


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("StockSphere shutting down")
    _batch_cache.clear()
    _news_cache.clear()
    _discovery_cache.clear()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, log_level="info")
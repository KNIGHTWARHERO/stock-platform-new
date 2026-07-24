import os


os.environ["TRANSFORMERS_OFFLINE"] = "1"  
os.environ["HF_DATASETS_OFFLINE"]  = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  


import threading
import requests
import torch
import numpy as np
import math
import yfinance as yf
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from ml.lstm_model import EnsemblePredictor, Backtester
from ml.monte_carlo import MonteCarloSimulator


class AdvancedStockAI:
    """
    Full pipeline:
      1. Multi-source news fetching (AlphaVantage, Finnhub, Guardian)
      2. Weighted FinBERT sentiment (recency × source credibility × attention)
         - Batched inference: all articles scored in ONE GPU forward pass
         - Thread lock: safe for concurrent batch_analysis calls
      3. Ensemble price forecast (Bidirectional LSTM + XGBoost)
      4. Monte Carlo simulation (GBM + fat-tailed shocks, regime detection)
      5. Risk metrics (VaR 95/99, CVaR, volatility)
      6. Signal generation
      7. Portfolio-level analysis (correlation, diversification score)
      8. Backtesting
    """

    def __init__(self, alpha_key: str, finnhub_key: str, guardian_key: str):
        self.alpha_key    = alpha_key
        self.finnhub_key  = finnhub_key
        self.guardian_key = guardian_key

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[AdvancedStockAI] Loading FinBERT on {self.device}...")
        self.tokenizer  = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        self.bert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        self.bert_model.to(self.device)
        self.bert_model.eval()

        # Prevents concurrent threads from corrupting GPU state during inference
        self._bert_lock = threading.Lock()

        self.ensemble   = EnsemblePredictor()
        self.mc         = MonteCarloSimulator(simulations=5000, days=30, use_fat_tails=True)
        self.backtester = Backtester(test_days=60)

        self.source_weights = {
            "Reuters":         1.4,
            "Bloomberg":       1.4,
            "Financial Times": 1.3,
            "The Guardian":    1.1,
            "Alpha Vantage":   1.0,
            "Finnhub":         1.0,
        }

    # =========================================================
    # NEWS FETCHERS
    # =========================================================

    def fetch_alpha_news(self, ticker: str) -> list[dict]:
        url = (
            f"https://www.alphavantage.co/query"
            f"?function=NEWS_SENTIMENT&tickers={ticker}&apikey={self.alpha_key}"
        )
        try:
            data = requests.get(url, timeout=10).json()
        except Exception:
            return []

        articles = []
        for item in data.get("feed", [])[:15]:
            articles.append({
                "title":       item.get("title", ""),
                "description": item.get("summary", ""),
                "source":      "Alpha Vantage",
                "publishedAt": item.get("time_published", ""),
            })
        return articles

    def fetch_finnhub_news(self, ticker: str) -> list[dict]:
        today = datetime.now().date()
        url = (
            f"https://finnhub.io/api/v1/company-news"
            f"?symbol={ticker}&from={today}&to={today}&token={self.finnhub_key}"
        )
        try:
            data = requests.get(url, timeout=10).json()
        except Exception:
            return []

        if not isinstance(data, list):
            return []

        articles = []
        for item in data[:15]:
            articles.append({
                "title":       item.get("headline", ""),
                "description": item.get("summary", ""),
                "source":      "Finnhub",
                "publishedAt": str(item.get("datetime", "")),
            })
        return articles

    def fetch_guardian_news(self, ticker: str) -> list[dict]:
        url = (
            f"https://content.guardianapis.com/search"
            f"?q={ticker}&api-key={self.guardian_key}"
        )
        try:
            data = requests.get(url, timeout=10).json()
        except Exception:
            return []

        articles = []
        for item in data.get("response", {}).get("results", [])[:15]:
            articles.append({
                "title":       item.get("webTitle", ""),
                "description": "",
                "source":      "The Guardian",
                "publishedAt": item.get("webPublicationDate", ""),
            })
        return articles

    def fetch_all_news(self, ticker: str) -> list[dict]:
        """Fetch from all 3 sources in parallel."""
        fetchers     = [self.fetch_alpha_news, self.fetch_finnhub_news, self.fetch_guardian_news]
        all_articles = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(fn, ticker): fn for fn in fetchers}
            for future in as_completed(futures):
                try:
                    all_articles.extend(future.result())
                except Exception:
                    pass
        return all_articles

    # =========================================================
    # SENTIMENT ENGINE
    # =========================================================

    def _finbert_batch(self, texts: list[str]) -> list[tuple[float, float]]:
        """
        Score a list of texts in ONE batched GPU forward pass.
        Returns list of (sentiment_score, confidence) tuples.
        Much faster than calling the model once per article.
        Uses a lock so concurrent threads don't corrupt GPU state.
        """
        if not texts:
            return []

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256,
        ).to(self.device)

        with self._bert_lock:
            with torch.no_grad():
                logits = self.bert_model(**inputs).logits
                probs  = torch.softmax(logits, dim=1)  # shape: (N, 3)

        results = []
        for row in probs:
            negative = row[0].item()
            neutral  = row[1].item()
            positive = row[2].item()
            results.append((positive - negative, max(positive, negative, neutral)))

        return results

    def _recency_weight(self, published_date: str) -> float:
        try:
            if not published_date:
                return 1.0
            published = datetime.fromisoformat(str(published_date).replace("Z", ""))
            hours_old = (datetime.utcnow() - published).total_seconds() / 3600
            return math.exp(-hours_old / 48)
        except Exception:
            return 1.0

    def _attention_proxy(self, text: str) -> float:
        length_weight = min(len(text) / 500, 1.2)
        keyword_boost = 1.25 if any(
            kw in text.lower() for kw in
            ["earnings", "forecast", "merger", "acquisition",
             "federal reserve", "fed", "bankruptcy", "guidance", "dividend"]
        ) else 1.0
        return length_weight * keyword_boost

    def analyze_sentiment(self, articles: list[dict]) -> dict:
        """
        Weighted FinBERT sentiment over all articles.
        All articles are scored in a single batched GPU call.
        Returns composite score + per-source breakdown.
        """
        if not articles:
            return {
                "average_score":    0.0,
                "confidence":       0.0,
                "article_count":    0,
                "source_breakdown": {},
                "signal":           "NEUTRAL",
            }

        # Build text list and metadata in one pass
        texts, sources, dates = [], [], []
        for article in articles:
            text = (article.get("title", "") + " " + article.get("description", "")).strip()
            if text:
                texts.append(text)
                sources.append(article.get("source", "Unknown"))
                dates.append(article.get("publishedAt", ""))

        if not texts:
            return {
                "average_score":    0.0,
                "confidence":       0.0,
                "article_count":    0,
                "source_breakdown": {},
                "signal":           "NEUTRAL",
            }

        # Single batched GPU call for all articles
        scores_confs = self._finbert_batch(texts)

        weighted_scores = []
        confidences     = []
        source_scores   = {}

        for (score, conf), text, source, date in zip(scores_confs, texts, sources, dates):
            recency   = self._recency_weight(date)
            src_w     = self.source_weights.get(source, 1.0)
            attention = self._attention_proxy(text)
            weight    = recency * src_w * attention

            weighted_scores.append(score * weight)
            confidences.append(conf)
            source_scores.setdefault(source, []).append(score)

        avg_score = float(np.mean(weighted_scores))
        avg_conf  = float(np.mean(confidences))

        source_breakdown = {
            src: round(float(np.mean(sc)), 4)
            for src, sc in source_scores.items()
        }

        if avg_score > 0.15:
            signal = "BUY"
        elif avg_score < -0.15:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "average_score":    round(avg_score, 4),
            "confidence":       round(avg_conf,  4),
            "article_count":    len(articles),
            "source_breakdown": source_breakdown,
            "signal":           signal,
        }

    # =========================================================
    # RISK METRICS
    # =========================================================

    def calculate_risk(self, expected_return: float, volatility: float) -> dict:
        var_95 = expected_return - 1.65 * volatility
        var_99 = expected_return - 2.33 * volatility
        cvar   = expected_return - 2.06 * volatility

        if var_95 < -0.05:
            level = "High"
        elif var_95 < -0.02:
            level = "Moderate"
        else:
            level = "Low"

        return {
            "volatility": round(volatility, 4),
            "var_95":     round(var_95,     4),
            "var_99":     round(var_99,     4),
            "cvar_95":    round(cvar,       4),
            "level":      level,
        }

    # =========================================================
    # PORTFOLIO ANALYSIS
    # =========================================================

    def portfolio_correlation(self, tickers: list[str], period: str = "1y") -> dict:
        try:
            closes = {}
            for t in tickers:
                df = yf.download(t, period=period, interval="1d", progress=False)
                if not df.empty:
                    closes[t] = df["Close"].squeeze()

            if len(closes) < 2:
                return {"error": "Need at least 2 valid tickers"}

            price_df    = pd.DataFrame(closes).dropna()
            returns_df  = price_df.pct_change().dropna()
            corr_matrix = returns_df.corr().round(4)

            n        = len(tickers)
            upper    = corr_matrix.values[np.triu_indices(n, k=1)]
            avg_corr = float(np.mean(upper)) if len(upper) > 0 else 0.0
            div_score = round(1 - avg_corr, 4)

            return {
                "correlation_matrix":    corr_matrix.to_dict(),
                "avg_pairwise_corr":     round(avg_corr, 4),
                "diversification_score": div_score,
                "tickers":               tickers,
            }
        except Exception as e:
            return {"error": str(e)}

    # =========================================================
    # SINGLE STOCK FULL PIPELINE
    # =========================================================

    def full_analysis(self, ticker: str, run_backtest: bool = False) -> dict:
        try:
            # 1. Parallel news fetch
            articles = self.fetch_all_news(ticker)

            # 2. Batched sentiment (single GPU forward pass for all articles)
            sentiment = self.analyze_sentiment(articles)

            # 3. Ensemble price forecast (uses 24h cache after first run)
            forecast = self.ensemble.predict_next(ticker)

            expected_return = forecast["expected_return"]
            current_price   = forecast["predicted_price"]
            volatility      = abs(expected_return) * 1.5

            # 4. Risk
            risk = self.calculate_risk(expected_return, volatility)

            # 5. Monte Carlo
            mc_results = self.mc.simulate(
                current_price   = current_price,
                expected_return = expected_return,
                volatility      = volatility,
                ticker          = ticker,
            )

            # 6. Composite signal
            blended = 0.6 * expected_return + 0.4 * sentiment["average_score"] * 0.05
            if blended > 0.03:
                signal = "BUY"
            elif blended < -0.03:
                signal = "SELL"
            else:
                signal = "HOLD"

            result = {
                "ticker":          ticker,
                "timestamp":       datetime.utcnow().isoformat() + "Z",
                "sentiment":       sentiment,
                "forecast":        forecast,
                "risk":            risk,
                "monte_carlo":     mc_results,
                "signal":          signal,
                "blended_score":   round(blended, 6),
                "sentiment_score": sentiment["average_score"],
            }

            if run_backtest:
                result["backtest"] = self.backtester.run(ticker, self.ensemble)

            return result

        except Exception as e:
            return {"error": str(e), "ticker": ticker}

    # =========================================================
    # BATCH ANALYSIS
    # =========================================================

    def batch_analysis(self, tickers: list[str],
                        max_workers: int = 4,
                        run_backtest: bool = False) -> list[dict]:
        """
        Run full_analysis on multiple tickers in parallel.
        News fetching and LSTM/XGB training run concurrently.
        FinBERT inference is serialised via _bert_lock (GPU safety).
        Returns list of result dicts in input order.
        """
        results = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.full_analysis, t, run_backtest): t
                for t in tickers
            }
            for future in as_completed(futures):
                ticker = futures[future]
                try:
                    results[ticker] = future.result()
                except Exception as e:
                    results[ticker] = {"error": str(e), "ticker": ticker}

        return [results[t] for t in tickers if t in results]
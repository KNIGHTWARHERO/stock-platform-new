import requests
import re
from datetime import datetime


class StockDiscoverer:

    def __init__(self, finnhub_key=None, guardian_key=None):
        self.finnhub_key = finnhub_key
        self.guardian_key = guardian_key

 

    def fetch_finnhub_news(self):

        if not self.finnhub_key:
            return []

        url = f"https://finnhub.io/api/v1/news?category=general&token={self.finnhub_key}"

        try:
            r = requests.get(url)
            data = r.json()
        except:
            return []

        headlines = []

        for item in data[:50]:
            headlines.append(item.get("headline", ""))

        return headlines

   

    def fetch_guardian_news(self):

        if not self.guardian_key:
            return []

        url = f"https://content.guardianapis.com/search?q=stock%20market&api-key={self.guardian_key}"

        try:
            r = requests.get(url)
            data = r.json()
        except:
            return []

        headlines = []

        for item in data.get("response", {}).get("results", [])[:50]:
            headlines.append(item.get("webTitle", ""))

        return headlines

  

    def extract_tickers(self, headlines):

        tickers = set()

        for text in headlines:

            words = re.findall(r"\b[A-Z]{2,5}\b", text.upper())

            for w in words:

                # ignore common words
                if w not in [
                    "THE","AND","FOR","WITH","FROM",
                    "THIS","THAT","WILL","NEWS",
                    "MARKET","STOCK","GLOBAL"
                ]:
                    tickers.add(w)

        return list(tickers)


    def discover(self):

        finnhub_news = self.fetch_finnhub_news()
        guardian_news = self.fetch_guardian_news()

        headlines = finnhub_news + guardian_news

        tickers = self.extract_tickers(headlines)

        return tickers[:100]
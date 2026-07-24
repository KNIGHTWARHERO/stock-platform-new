// frontend/src/app/api/stocks/route.ts

import { NextResponse } from "next/server";

/*
=====================================
COMPANY MAP
=====================================
*/

const COMPANY_MAP: Record<string, string> = {
  AAPL: "Apple Inc.",
  MSFT: "Microsoft Corporation",
  GOOGL: "Alphabet Inc.",
  AMZN: "Amazon.com, Inc.",
  TSLA: "Tesla, Inc.",
  NVDA: "NVIDIA Corporation",
  META: "Meta Platforms, Inc.",
  AMD: "Advanced Micro Devices",
  NFLX: "Netflix, Inc.",
  INTC: "Intel Corporation",
  JPM: "JPMorgan Chase & Co.",
  BAC: "Bank of America",
  GS: "Goldman Sachs",
  XOM: "Exxon Mobil",
  CVX: "Chevron",
  UNH: "UnitedHealth Group",
  PFE: "Pfizer",
  WMT: "Walmart",
  COST: "Costco",
  DIS: "Disney",
};

/*
=====================================
DEFAULT STOCK LIST
=====================================
*/

const DEFAULT_SYMBOLS = Object.keys(COMPANY_MAP);

/*
=====================================
PARSE ALPHA VANTAGE RESPONSE
=====================================
*/

function parseAlphaQuote(data: any) {
  const quote = data?.["Global Quote"];

  if (!quote) return null;

  const price = Number(quote["05. price"]);
  const changePct = Number(
    String(quote["10. change percent"] ?? "0").replace("%", "")
  );

  return {
    price: isNaN(price) ? null : price,
    change: isNaN(changePct) ? null : changePct / 100,
  };
}

/*
=====================================
FETCH STOCK PRICE
=====================================
*/

async function fetchPrice(symbol: string, apiKey: string) {
  try {
    const url = `https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol=${symbol}&apikey=${apiKey}`;

    const res = await fetch(url);

    if (!res.ok) return { price: null, change: null };

    const data = await res.json();

    return parseAlphaQuote(data) ?? { price: null, change: null };
  } catch {
    return { price: null, change: null };
  }
}

/*
=====================================
FETCH AI ANALYSIS
=====================================
*/

async function fetchAI(symbol: string) {
  try {
    const res = await fetch(`http://127.0.0.1:8000/predict/${symbol}`);

    if (!res.ok) return null;

    return await res.json();
  } catch {
    return null;
  }
}

/*
=====================================
MAIN API
=====================================
*/

export async function GET(req: Request) {
  try {
    const url = new URL(req.url);

    const symbolsParam = url.searchParams.get("symbols");

    const symbols = symbolsParam
      ? symbolsParam.split(",").map((s) => s.trim().toUpperCase())
      : DEFAULT_SYMBOLS;

    const alphaKey = process.env.ALPHA_VANTAGE;

    /*
    =====================================
    FETCH DATA FOR EACH STOCK
    =====================================
    */

    const stocks = await Promise.all(
      symbols.map(async (symbol) => {
        const name = COMPANY_MAP[symbol] ?? symbol;

        const [priceData, aiData] = await Promise.all([
          alphaKey
            ? fetchPrice(symbol, alphaKey)
            : { price: null, change: null },
          fetchAI(symbol),
        ]);

        return {
          symbol,
          name,

          price: priceData.price,
          change: priceData.change,

          signal: aiData?.signal ?? null,

          predicted_price: aiData?.forecast?.predicted_price ?? null,
          expected_return: aiData?.forecast?.expected_return ?? null,

          sentiment_score: aiData?.sentiment_score ?? null,

          risk: aiData?.risk?.level ?? null,

          monte_carlo: aiData?.monte_carlo ?? null,
        };
      })
    );

    return NextResponse.json({
      stocks,
      total: stocks.length,
      source: "AlphaVantage + AI Engine",
    });
  } catch (error) {
    console.error("Stock API Error:", error);

    return NextResponse.json(
      { error: "Internal server error" },
      { status: 500 }
    );
  }
}                 
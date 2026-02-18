"""
data_loader.py
--------------
Fetches real financial data from Yahoo Finance (yfinance).
No API key required — completely free.

Provides:
  - SUPPORTED_STOCKS: dict of friendly name → ticker symbol
  - fetch_stock_data(ticker, period): downloads OHLCV, saves CSV, returns DataFrame
  - get_market_indicators(): fetches VIX, Gold, Oil, 10Y Yield for sidebar display
"""

import os
import yfinance as yf
import pandas as pd

# ── Supported stocks ──────────────────────────────────────────────────────────

SUPPORTED_STOCKS = {
    "Apple (AAPL)":         "AAPL",
    "Microsoft (MSFT)":     "MSFT",
    "Google (GOOGL)":       "GOOGL",
    "Tesla (TSLA)":         "TSLA",
    "Amazon (AMZN)":        "AMZN",
    "NVIDIA (NVDA)":        "NVDA",
    "Nifty 50 (^NSEI)":    "^NSEI",
}

MARKET_TICKERS = {
    "VIX":          "^VIX",
    "Gold":         "GC=F",
    "Crude Oil":    "CL=F",
    "US 10Y Yield": "^TNX",
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def fetch_stock_data(ticker: str = "AAPL", period: str = "3y") -> pd.DataFrame:
    """
    Download OHLCV data for a single stock ticker.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol, e.g. 'AAPL'.
    period : str
        yfinance period string, e.g. '3y', '2y', '1y'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Open, High, Low, Close, Volume
        Indexed by date. Also saved to data/{ticker}_data.csv.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    raw = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol.")

    # Flatten MultiIndex columns if present (happens with single ticker in newer yfinance)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"

    # Save to CSV
    csv_path = os.path.join(DATA_DIR, f"{ticker.replace('^', '')}_data.csv")
    df.to_csv(csv_path)

    return df


def get_market_indicators() -> dict:
    """
    Fetch the latest value for VIX, Gold, Crude Oil, and US 10Y Yield.

    Returns
    -------
    dict
        {indicator_name: latest_close_value}
    """
    symbols = list(MARKET_TICKERS.values())
    names = list(MARKET_TICKERS.keys())

    try:
        raw = yf.download(symbols, period="5d", auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        else:
            prices = raw[["Close"]]

        symbol_to_name = {v: k for k, v in MARKET_TICKERS.items()}
        prices = prices.rename(columns=symbol_to_name)
        latest = prices.ffill().iloc[-1].to_dict()
    except Exception:
        # Return zeros if fetch fails (e.g. offline)
        latest = {name: 0.0 for name in names}

    return latest

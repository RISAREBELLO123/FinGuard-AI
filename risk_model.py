"""
risk_model.py
-------------
Custom risk scoring engine.

Risk Formula:
    RiskScore = 0.6 × 7-day rolling volatility
              + 0.4 × |daily returns|

Normalised to 0–100 scale.
Classification: Low (<40), Medium (40–70), High (>70).
"""

import numpy as np
import pandas as pd


def calculate_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily risk score from OHLCV data.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'Close' column, indexed by date.

    Returns
    -------
    pd.DataFrame
        Original df with added columns:
        - Returns       : daily % change in Close
        - Volatility    : 7-day rolling std of Returns
        - RiskScore     : composite score normalised to [0, 100]
        - RiskLevel     : 'Low' | 'Medium' | 'High'
        - PredictedRisk : 5-day rolling mean of RiskScore (forecast proxy)
    """
    df = df.copy()

    # Daily returns
    df["Returns"] = df["Close"].pct_change()

    # 7-day rolling volatility
    df["Volatility"] = df["Returns"].rolling(window=7).std()

    # Raw composite score
    raw_score = (
        0.6 * df["Volatility"].fillna(0)
        + 0.4 * df["Returns"].fillna(0).abs()
    )

    # Normalise to 0–100
    score_min = raw_score.min()
    score_max = raw_score.max()
    if score_max > score_min:
        df["RiskScore"] = 100.0 * (raw_score - score_min) / (score_max - score_min)
    else:
        df["RiskScore"] = 50.0

    # Classify each day
    df["RiskLevel"] = df["RiskScore"].apply(classify_risk)

    # Rolling 5-day predicted risk
    df["PredictedRisk"] = df["RiskScore"].rolling(window=5).mean()

    return df


def classify_risk(score: float) -> str:
    """
    Classify a normalised risk score (0–100) into a level.

    Returns
    -------
    str
        'Low', 'Medium', or 'High'
    """
    if score < 40:
        return "Low"
    elif score < 70:
        return "Medium"
    else:
        return "High"

"""
fraud_detection.py
------------------
Anomaly / fraud detection using Isolation Forest.

Isolation Forest is an unsupervised ML algorithm that isolates anomalies
by randomly partitioning data. Points that are isolated quickly are
flagged as anomalies — ideal for detecting unusual financial behaviour.

Output column:
    Anomaly = 1  → normal trading day
    Anomaly = -1 → anomalous / suspicious day
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    """
    Detect anomalous trading days using Isolation Forest.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Returns' and 'RiskScore' columns (output of risk_model.calculate_risk).
    contamination : float
        Expected proportion of anomalies in the dataset (default 2%).

    Returns
    -------
    pd.DataFrame
        Original df with added columns:
        - Anomaly       : 1 (normal) or -1 (anomaly)
        - AnomalyScore  : raw anomaly score (more negative = more anomalous)
    """
    df = df.copy()

    # Features for anomaly detection: returns + risk score
    features = df[["Returns", "RiskScore"]].fillna(0)

    model = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100,
    )

    df["Anomaly"] = model.fit_predict(features)
    df["AnomalyScore"] = model.score_samples(features)

    return df


def get_fraud_summary(df: pd.DataFrame) -> dict:
    """
    Return a summary of detected anomalies.

    Returns
    -------
    dict
        {
          'total_days': int,
          'anomaly_count': int,
          'anomaly_pct': float,
          'latest_anomaly_date': str or None,
        }
    """
    if "Anomaly" not in df.columns:
        return {}

    anomalies = df[df["Anomaly"] == -1]
    total = len(df)
    count = len(anomalies)

    latest_date = None
    if count > 0:
        latest_date = anomalies.index[-1].strftime("%b %d, %Y")

    return {
        "total_days": total,
        "anomaly_count": count,
        "anomaly_pct": round(100.0 * count / total, 2) if total > 0 else 0.0,
        "latest_anomaly_date": latest_date,
    }

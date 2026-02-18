# 🛡️ FinGuard AI — Financial Risk & Fraud Intelligence Dashboard

An AI-powered financial risk monitoring and fraud detection system built with Python, scikit-learn, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square&logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![yfinance](https://img.shields.io/badge/yfinance-Live%20Data-green?style=flat-square)

---

## 🚀 What It Does

- 📡 **Fetches real financial data** from Yahoo Finance (no API key needed)
- 📊 **Custom Risk Scoring Engine** — 0–100 score using volatility & daily returns
- 🤖 **Isolation Forest ML** — detects anomalous/suspicious trading days
- 📈 **Interactive Dashboard** — live charts, candlestick, gauge, alerts
- 📥 **Download Reports** — export full risk report or fraud alerts as CSV
- 🔄 **Auto-refresh** — keeps data live

---

## 📁 Project Structure

```
FinGuard-AI/
├── app.py               # Streamlit dashboard
├── data_loader.py       # yfinance data fetching
├── risk_model.py        # Custom risk scoring engine
├── fraud_detection.py   # Isolation Forest anomaly detection
├── requirements.txt     # Dependencies
└── data/                # Auto-saved stock CSVs
```

---

## ⚙️ Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/RISAREBELLO123/FinGuard-AI.git
cd FinGuard-AI

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the dashboard
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🧠 How It Works

### Risk Formula
```
RiskScore = 0.6 × (7-day rolling volatility) + 0.4 × |daily return|
Normalised to 0–100 scale
```

| Score | Level |
|-------|-------|
| 0–40  | 🟢 Low |
| 40–70 | 🟡 Medium |
| 70–100| 🔴 High |

### Fraud Detection
Uses **Isolation Forest** (unsupervised ML) to flag trading days with abnormal behaviour:
- `1` = Normal trading day
- `-1` = Anomalous / suspicious day

---

## 📊 Supported Stocks

| Stock | Ticker |
|-------|--------|
| Apple | AAPL |
| Microsoft | MSFT |
| Google | GOOGL |
| Tesla | TSLA |
| Amazon | AMZN |
| NVIDIA | NVDA |
| Nifty 50 | ^NSEI |

---

## 🛠️ Tech Stack

- **Python** — pandas, numpy
- **yfinance** — live market data
- **scikit-learn** — Isolation Forest
- **Streamlit** — interactive dashboard
- **Plotly** — charts & gauge

---

## 📄 License

MIT License — free to use and modify.

# Crypto Factor Model

A multi-factor research platform for identifying high-potential cryptocurrency assets using quantitative scoring, historical backtesting, and signal analysis across market cycles.

Built entirely in Python with results visualized in a Power BI dashboard.

---

## Dashboard

### Live Scoring
![Live Scoring](dashboard/screenshots/Live%20Scoring.png)

### Market Timing
![Market Timing](dashboard/screenshots/Market%20Timing.png)

### Cycle Results
![Cycle Results pt 1](dashboard/screenshots/Cycle%20Results%20pt%201.png)
![Cycle Results Pt 2](dashboard/screenshots/Cycle%20Results%20Pt%202.png)

### Historical Validation
![Historical Validation](dashboard/screenshots/Historical%20Validation.png)

### Three Bucket Portfolio
![Three Bucket Portfolio](dashboard/screenshots/Three%20Bucket%20Portfolio.png)

---

## Overview

Most crypto "signals" are based on price momentum alone. This project takes a research-first approach — backtesting 8+ metrics across 4 historical market cycles to identify which factors actually predict ATH hits and outsized returns.

**Key Findings:**
- 📉 **Bear Market Drawdown %** is the strongest ATH predictor (composite signal: 0.42)
- ⭐ **Galaxy Score (LunarCrush)** is the strongest return predictor (r = 0.73, statistically significant)
- 🔬 240 coin observations analyzed across 4 market cycles
- 🏆 Final live run: 49 scored candidates — 3 Tier 1, 9 Tier 2, 21 Tier 3

---

## Pipeline Architecture
Module 3  →  Module 4  →  Module 6  →  Module 7  →  Module 8

Backtest      Research     Scoring      Validation    Live Signal

Data Prep     & Metrics    Model        & Backtest    Output

| Module | Purpose |
|--------|---------|
| M3 | Historical backtesting across 4 market cycles |
| M4 | Metric correlation analysis & threshold optimization |
| M6 | Multi-factor scoring model (7 weighted signals + bonuses) |
| M7 | Cross-cycle model validation & backtest |
| M8 | Live signal output with tiered coin rankings |

---

## Threshold Analysis

![Drawdown Threshold](dashboard/screenshots/m4_threshold_drawdown.png)
![Momentum Threshold](dashboard/screenshots/m4_threshold_momentum.png)
![IQR Boxplot 2024-2025](dashboard/screenshots/m4_iqr_boxplot_2024_2025_Cycle.png)

---

## Tech Stack

- **Python** — pandas, numpy, scipy, requests
- **APIs** — CoinGecko, LunarCrush, Coinglass, Santiment, DeFiLlama
- **Power BI** — interactive dashboard with scoring breakdown
- **Data** — 4 market cycles (2013, 2017, 2020-21, 2024-25)

---

## Repository Structure
crypto-factor-model/

├── src/

│   └── crypto_factor_model.py   # Main platform (6,500+ lines)

├── notebooks/

│   ├── module_3_backtesting.ipynb

│   ├── module_4_research.ipynb

│   ├── module_6_scoring.ipynb

│   └── module_8_simulation.ipynb

├── data/sample/

│   ├── bcb_backtest_results.csv     # 240 coin-cycle observations

│   ├── m4_metric_correlations.csv   # Signal correlation by cycle

│   ├── m4_optimal_thresholds.csv    # Optimized entry thresholds

│   ├── m6_combined_scores.csv       # Full scoring output

│   ├── m7_model_backtest.csv        # Cross-cycle validation

│   ├── m8_live_model.csv            # Live scored candidates

│   └── m8_summary.csv              # Run summary & tier counts

└── dashboard/

└── screenshots/                 # Power BI & analysis visuals

---

## Scoring Model (Module 6)

The multi-factor score combines 7 weighted signals:

| Signal | Source |
|--------|--------|
| Bear Market Drawdown % | CoinGecko |
| 90-Day Momentum | CoinGecko |
| Galaxy Score | LunarCrush |
| Sentiment Score | LunarCrush |
| Dev Activity (30d) | Santiment |
| TVL at Entry | DeFiLlama |
| Open Interest / Liquidations | Coinglass |

Bonus signals: whale transactions, multi-signal confirmation, TVL growth, dev report presence.

---

## Setup

```bash
git clone https://github.com/Nicolas-Angarita/crypto-factor-model.git
cd crypto-factor-model
pip install -r requirements.txt
```

Add your API keys to a `.env` file:

COINGECKO_PRO_KEY=your_key

LUNARCRUSH_PRO_KEY=your_key

COINGLASS_API_KEY=your_key

---

## Author

**Nick Angarita** — Data Analyst | San Antonio, TX
[GitHub](https://github.com/Nicolas-Angarita) · [LinkedIn](https://linkedin.com/in/nicolas-angarita)

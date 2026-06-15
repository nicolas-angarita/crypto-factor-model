"""
=============================================================================
 BCB CRYPTO RESEARCH PLATFORM — PRO EDITION
=============================================================================
 Built on top of crypto_platform.py (free/master version).
 All paid API endpoints with placeholder keys — drop in your key and go.

 WHAT THIS ADDS OVER THE FREE VERSION:
   - CoinGecko Pro  : unlimited history + circulating supply (inflation fixed)
   - Santiment Pro  : historical dev activity, user activity, whale tx per cycle
   - LunarCrush Pro : historical sentiment / galaxy score per cycle
   - Coinglass Pro  : historical liquidation data (2020+ cycles)
   - DeveloperReport: full-time + total dev counts per ecosystem (scraped)
   - CryptoSlam     : NFT volume by chain (current snapshot)
   - Module 7    : ThresholdResearchEngine — 30 metrics, 3 techniques
   - Exchange token flag + new coin exemption in Module 6
   - MULTI_SIGNAL flag cross-referencing all metric sources
   - Data-derived thresholds replace BCB's hardcoded cutoffs

 MODULES:
   1    Data Pipeline        — all paid + free data sources
   2    Cycle Discovery      — finds cycle boundaries, FULL/PARTIAL/LAUNCHED
   3    Historical Backtester— all metrics collected at cycle entry dates
   4    Threshold Research   — 30 metrics × 3 techniques × 4 cycles
   5    Metric Leaderboards  — top N coins per metric per cycle
   6    Scoring Model        — data-derived weights, exchange/new coin flags
   7    Cycle Dashboard      — historical validation, BCB model vs market
   8    Live Model           — current cycle predictions + timing overlay

 DATA SOURCES:
   - Kaggle CSV    (svaningelgem) — primary historical OHLCV
   - Binance.US    (free)         — full history for newer coins
   - Gate.io       (free)         — TAO, KAS, FLR, MNT etc.
   - CoinGecko Pro (paid)         — unlimited history + supply data
   - Santiment Pro (paid)         — historical on-chain metrics
   - LunarCrush Pro(paid)         — historical sentiment
   - Coinglass Pro (paid)         — historical liquidations (2020+)
   - DeFiLlama     (free)         — historical TVL per protocol
   - DeveloperReport(scraped)     — full-time dev counts per ecosystem
   - CryptoSlam    (free API)     — NFT volume by chain

 OUTPUT FILES:
   - m2_cycle_discovery.csv         (Module 2 — Cycle Discovery)
   - m3_backtest_results.csv        (Module 3 — Historical Backtester)
   - m3_metric_scores.csv           (Module 3 — metric predictiveness ranking)
   - m4_threshold_drawdown.csv      (Module 4 — Technique 1)
   - m4_threshold_inflation.csv     (Module 4 — Technique 1)
   - m4_threshold_dev.csv           (Module 4 — Technique 1)
   - m4_threshold_tvl.csv           (Module 4 — Technique 1)
   - m4_threshold_momentum.csv      (Module 4 — Technique 1)
   - m4_threshold_sentiment.csv     (Module 4 — Technique 1)
   - m4_threshold_leverage.csv      (Module 4 — Technique 1)
   - m4_metric_correlations.csv     (Module 4 — Technique 2)
   - m4_cross_cycle_stability.csv   (Module 4 — Technique 3)
   - m4_portfolio_simulation.csv    (Module 4 — Portfolio sim)
   - m4_optimal_thresholds.csv      (Module 4 — Final output)
   - m5_metric_leaderboards.csv     (Module 5 — Metric Leaderboards)
   - m6_combined_scores.csv         (Module 6 — Scoring Model)
   - m7_cycle_results.csv           (Module 7 — Cycle Dashboard)
   - m8_live_model.csv              (Module 8 — Live Model)
   - full_report.csv                (all modules merged)
   - PNG charts for every threshold sweep curve (Module 4)

 USAGE:
   1. pip install requests pandas numpy scipy matplotlib seaborn beautifulsoup4
   2. Set API keys below — replace each YOUR_*_KEY placeholder
   3. Place Kaggle CSV folder in same directory
   4. python crypto_platform_pro.py [--module 4] [--top 20] [--skip-pro-fetches]
=============================================================================
"""

import os
import sys
import time
import pickle
import argparse
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — saves PNGs without display
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import Optional
from scipy import stats

# Try importing BeautifulSoup for DeveloperReport scraping
try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False
    print("  WARNING: beautifulsoup4 not installed — DeveloperReport scraping disabled.")
    print("           Run: pip install beautifulsoup4")


# =============================================================================
# CONFIG — DROP IN YOUR API KEYS HERE
# =============================================================================

# ── Paid API Keys ─────────────────────────────────────────────────────────────
COINGECKO_PRO_KEY  = "YOUR_COINGECKO_PRO_KEY"            # CoinGecko Analyst
SANTIMENT_API_KEY  = "YOUR_SANTIMENT_API_KEY"                    # optional — only needed for whale tx (paywalled). dev_activity is FREE
LUNARCRUSH_PRO_KEY = "YOUR_LUNARCRUSH_PRO_KEY"  # LunarCrush Individual
COINGLASS_API_KEY  = "YOUR_COINGLASS_API_KEY"           # Hobbyist plan — current data + 6mo history

# ── Local Data Paths ──────────────────────────────────────────────────────────
KAGGLE_CSV_PATH    = "crypto_kaggle.csv"          # single-file fallback
KAGGLE_FOLDER_PATH = "kaggle_crypto_data"         # folder of per-coin CSVs

# ── External Data URLs ────────────────────────────────────────────────────────
DEVELOPERREPORT_URL = "https://www.developerreport.com/developer-report"
CRYPTOSLAM_API_URL  = "https://api.cryptoslam.io/v1/blockchains"

# ── Research Parameters ───────────────────────────────────────────────────────
TOP_N_COINS          = 200
DRAWDOWN_SWEEP_MIN   = 50    # % — start of drawdown threshold sweep
DRAWDOWN_SWEEP_MAX   = 99    # % — end of drawdown threshold sweep
INFLATION_SWEEP_MIN  = 0     # % — start of inflation threshold sweep
INFLATION_SWEEP_MAX  = 50    # % — end of inflation threshold sweep
DEV_TOP_N_OPTIONS    = [5, 10, 15, 20, 25, 30]
PORTFOLIO_SIM_SIZE   = 20    # coins per simulated portfolio
MONTE_CARLO_RUNS     = 1000  # random baseline simulations

# ── BCB Baseline Thresholds (overridden by Module 7 output) ───────────────
MAX_INFLATION      = 22.0
DRAWDOWN_THRESHOLD = 94.0
ATH_DRAWDOWN_CUT   = 91.0

# ── Threshold Overrides — set to None to use data-derived, or set a number ───
# Module 7 populates these automatically. Override manually if desired.
THRESHOLD_OVERRIDES = {
    # Finalized from Module 4 data + Module 7 backtest validation
    "drawdown_ath_cut":         89.0,   # data-derived (was 91.0 BCB)
    "drawdown_soft_cut":        94.0,   # unchanged
    "drawdown_exclude":         98.0,   # unchanged
    "max_inflation":            22.0,   # manual override (data artifact returned 0%)
    "inflation_sweet_min":      10.0,   # unchanged
    "inflation_sweet_max":      19.0,   # data-derived (was 15.0 BCB)
    "dev_top_n_full":           30,     # data-derived (was 10 BCB)
    "dev_top_n_partial":        20,     # unchanged
    "momentum_bonus_threshold":  0.0,   # manual override (artifact -30%, low stability)
    "whale_bonus_threshold":   100,     # unchanged
    "sentiment_full_threshold": 50,     # dynamic: ~75th percentile in bear market
                                        # (BCB used 70, data-derived 30 — both wrong
                                        # for current bear market distribution)
}

# ── Bull Cycle Search Windows ─────────────────────────────────────────────────
BULL_CYCLES_SEARCH = [
    ("2012-01-01", "2014-06-30", "2013 Cycle"),
    ("2015-01-01", "2018-06-30", "2017 Cycle"),
    ("2018-04-01", "2022-06-30", "2020-2021 Cycle"),
    ("2022-07-01", "2025-12-31", "2024-2025 Cycle"),   # complete per manual charting
    ("2025-06-01", "2030-12-31", "2028 Cycle"),         # next cycle — accumulating now
]

# Completed cycles only — used by Module 4 (Threshold Research) and Module 7 (Cycle Dashboard)
# The 2028 cycle is excluded because:
#   1. No confirmed cycle bottom yet — lows still being drawn out daily
#   2. No confirmed cycle top — return_pct is partial/incomplete
#   3. Deriving thresholds from an incomplete cycle produces misleading results
# The 2024-2025 cycle IS included — confirmed complete per manual charting
# Update this list when the 2028 cycle bottom is confirmed
RESEARCH_CYCLES = [
    "2013 Cycle",
    "2017 Cycle",
    "2020-2021 Cycle",
    "2024-2025 Cycle",
]

# Daily price action updates the 2028 cycle automatically via --daily flag
# As the bear market develops, Module 2 will track the confirmed bottom
# and Module 3 will extend the backtest results for the 2028 cycle
BULL_CYCLES_CONFIRMED = []   # populated at runtime by Module 8


# =============================================================================
# SHARED UTILITIES
# =============================================================================

def safe_get(url: str, params: dict = {}, headers: dict = {},
             timeout: int = 20) -> Optional[dict]:
    try:
        r = requests.get(url, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"  WARNING: GET {url} failed — {e}")
        return None

def pct_change(start: float, end: float) -> float:
    if start and start > 0:
        return round(((end - start) / start) * 100, 2)
    return 0.0

def print_section(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")

def get_threshold(key: str, default: float) -> float:
    """Return override value if set, else default."""
    val = THRESHOLD_OVERRIDES.get(key)
    return val if val is not None else default

def cg_pro_headers() -> dict:
    """CoinGecko Pro API headers."""
    return {"x-cg-pro-api-key": COINGECKO_PRO_KEY}

def lc_pro_headers() -> dict:
    """LunarCrush Pro API headers."""
    return {"Authorization": f"Bearer {LUNARCRUSH_PRO_KEY}"}


# =============================================================================
# MODULE 1 — DATA PIPELINE PRO
# =============================================================================

class DataLoaderPro:
    """
    Pro edition DataLoader. All free sources from master file are retained.
    Adds paid API integrations for historical metric data.

    Source priority for price history (unchanged from free):
      1. Kaggle      — primary historical OHLCV
      2. Binance.US  — newer coins missing from Kaggle
      3. Gate.io     — TAO, KAS, FLR, MNT etc.
      4. CoinGecko Pro — unlimited history, replaces free 365-day limit
    """

    def __init__(self):
        self.kaggle_df    = pd.DataFrame()
        self.cg_df        = pd.DataFrame()
        self.sant_df      = pd.DataFrame()
        self.tvl_df       = pd.DataFrame()
        self.liq_df       = pd.DataFrame()
        self.sentiment_df = pd.DataFrame()
        self.devreport_df = pd.DataFrame()
        self.nft_df       = pd.DataFrame()
        self.tvl_cache    = {}   # {symbol: DataFrame(date, tvl_usd)}
        self.sant_hist    = {}   # {symbol: DataFrame(date, dev, user, whale)}
        self.lc_hist      = {}   # {symbol: DataFrame(date, galaxy, sentiment)}

    # ─────────────────────────────────────────────────────────────────────────
    # Asset type classification (identical to free version)
    # ─────────────────────────────────────────────────────────────────────────
    _COMMODITY_IDS = {
        "tether-gold","pax-gold","cache-gold","digix-gold","kinesis-gold",
    }
    _COMMODITY_SYMBOLS  = {"PAXG","XAUT","CACHE","DGX","KAU","KAG"}
    _STABLECOIN_IDS = {
        "tether","usd-coin","dai","binance-usd","true-usd","paxos-standard",
        "usdd","frax","liquity-usd","usds","ethena-usde","usual-usd","gho",
        "paypal-usd","global-dollar","falcon-finance","bfusd","usdtb",
        "stable-2","usd1-wlfi","ripple-usd",
    }
    _STABLECOIN_SYMBOLS = {
        "USDT","USDC","DAI","BUSD","TUSD","USDP","USDD","FRAX","LUSD",
        "USDS","USDE","USD0","GHO","PYUSD","RLUSD","USDG","USDF","BFUSD",
        "USDTB","USD1","STABLE",
    }
    _TOKENIZED_IDS = {
        "hashnote-usyc","ondo-us-dollar-yield",
        "blackrock-usd-institutional-digital-liquidity-fund",
        "superstate-short-duration-us-government-securities-fund-ustb",
        "janus-henderson-anemoy-treasury-fund","eutbl","ousg","buidl",
        "figure-heloc","canton-network","ylds",
    }
    _TOKENIZED_SYMBOLS  = {"USYC","USDY","BUIDL","USTB","EUTBL","OUSG","JTRSY","YLDS","FIGR_HELOC"}
    _CRYPTO_OVERRIDES   = {"ONDO","HASH","CC","STX"}

    # Exchange tokens — flagged for US accessibility filtering
    _EXCHANGE_TOKEN_SYMBOLS = {
        "BNB","LEO","OKB","KCS","HTX","WBT","BGB","FTN","NEXO","MX",
        "GT","CRO","BIT","OKX",
    }

    def _classify_asset_type(self, coin_id: str, symbol: str) -> str:
        cid = (coin_id or "").lower()
        sym = (symbol or "").upper()
        if sym in self._CRYPTO_OVERRIDES:          return "CRYPTO"
        if cid in self._COMMODITY_IDS or sym in self._COMMODITY_SYMBOLS: return "COMMODITY"
        if cid in self._TOKENIZED_IDS or sym in self._TOKENIZED_SYMBOLS: return "TOKENIZED_FUND"
        if cid in self._STABLECOIN_IDS or sym in self._STABLECOIN_SYMBOLS: return "STABLECOIN"
        for frag in ["tether-gold","pax-gold"]:
            if frag in cid: return "COMMODITY"
        for frag in ["treasury","t-bill","institutional-digital","anemoy","superstate","hashnote","blackrock-usd"]:
            if frag in cid: return "TOKENIZED_FUND"
        for frag in ["usd-coin","tether","stasis","nusd","susd","gemini-dollar","terra-usd","fei-usd"]:
            if frag in cid: return "STABLECOIN"
        return "CRYPTO"

    def _is_exchange_token(self, symbol: str) -> bool:
        return symbol.upper() in self._EXCHANGE_TOKEN_SYMBOLS

    # ─────────────────────────────────────────────────────────────────────────
    # Kaggle loaders (unchanged from free version)
    # ─────────────────────────────────────────────────────────────────────────
    def load_kaggle(self, path: str) -> pd.DataFrame:
        """Load single merged Kaggle CSV."""
        print(f"[DATA] Loading Kaggle CSV: {path}")
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found.")
            return pd.DataFrame()
        df = pd.read_csv(path)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        for dc in ["date","snapped_at","timestamp","time"]:
            if dc in df.columns:
                df.rename(columns={dc: "date"}, inplace=True)
                break
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df["date"] = df["date"].dt.tz_localize(None)
        renames = {"ticker":"symbol","coin_name":"name","currency":"name","asset":"name",
                   "price":"close","market_cap":"marketcap","total_volume":"volume","vol":"volume"}
        df.rename(columns={k:v for k,v in renames.items() if k in df.columns}, inplace=True)
        if "symbol" not in df.columns and "name" in df.columns:
            df["symbol"] = df["name"]
        if "symbol" not in df.columns:
            return pd.DataFrame()
        df["symbol"] = df["symbol"].str.upper().str.strip()
        for col in ["marketcap","circulating_supply"]:
            if col not in df.columns: df[col] = None
        df = df.sort_values(["symbol","date"]).reset_index(drop=True)
        self.kaggle_df = df
        print(f"  Loaded {len(df):,} rows across {df['symbol'].nunique()} coins")
        return df

    def load_kaggle_folder(self, folder: str) -> pd.DataFrame:
        """Load svaningelgem per-coin CSV folder."""
        print(f"[DATA] Loading Kaggle folder: {folder}")
        if not os.path.isdir(folder):
            print(f"  WARNING: folder '{folder}' not found.")
            return pd.DataFrame()
        csv_files = [f for f in os.listdir(folder) if f.endswith(".csv")]
        dfs, skipped = [], 0
        for filename in sorted(csv_files):
            filepath = os.path.join(folder, filename)
            try:
                df = pd.read_csv(filepath, parse_dates=["date"])
                df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
                df["symbol"] = df["ticker"].str.upper().str.strip() if "ticker" in df.columns else filename.replace(".csv","").upper()
                if "date" not in df.columns or "close" not in df.columns:
                    skipped += 1; continue
                for col in ["open","high","low","volume","marketcap","circulating_supply"]:
                    if col not in df.columns: df[col] = None
                dfs.append(df[["symbol","date","open","high","low","close","volume","marketcap","circulating_supply"]])
            except Exception as e:
                skipped += 1
                if skipped <= 5: print(f"  Skipped {filename}: {e}")
        if not dfs:
            print("  ERROR: no valid files loaded.")
            return pd.DataFrame()
        kaggle_df = pd.concat(dfs, ignore_index=True)
        kaggle_df["date"] = pd.to_datetime(kaggle_df["date"], errors="coerce")
        kaggle_df = kaggle_df.dropna(subset=["date","close"]).sort_values(["symbol","date"]).reset_index(drop=True)
        self.kaggle_df = kaggle_df
        print(f"  ✅ Loaded {len(kaggle_df):,} rows across {kaggle_df['symbol'].nunique()} coins "
              f"({kaggle_df['date'].min().date()} → {kaggle_df['date'].max().date()})")
        if skipped: print(f"  ⚠️  Skipped {skipped} files")
        return kaggle_df

    # ─────────────────────────────────────────────────────────────────────────
    # Fear & Greed Index (free, no key — daily sentiment proxy)
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_fear_greed(self) -> dict:
        """
        Fetch Crypto Fear & Greed Index from alternative.me.
        Free, no key required. Updates daily.
        Returns current value, label, 7-day average, and trend direction.
        Used as free sentiment proxy in Modules 3 and 5.
        """
        data = safe_get("https://api.alternative.me/fng/?limit=30&format=json")
        if not data or "data" not in data:
            return {"fear_greed_value":50,"fear_greed_label":"Neutral",
                    "fear_greed_7d_avg":50,"fear_greed_trend":"STABLE"}
        entries    = data["data"]
        value      = int(entries[0].get("value", 50))
        label      = entries[0].get("value_classification", "Neutral")
        recent     = [int(e.get("value",50)) for e in entries[:7]]
        prior      = [int(e.get("value",50)) for e in entries[7:14]]
        avg_7d     = round(sum(recent)/len(recent), 1)
        avg_prior  = round(sum(prior)/len(prior), 1) if prior else avg_7d
        trend      = "RISING" if avg_7d > avg_prior+3 else                      ("FALLING" if avg_7d < avg_prior-3 else "STABLE")
        print(f"[DATA] Fear & Greed: {value} ({label})  7d avg:{avg_7d}  trend:{trend}")
        return {"fear_greed_value":value,"fear_greed_label":label,
                "fear_greed_7d_avg":avg_7d,"fear_greed_trend":trend}

    # ─────────────────────────────────────────────────────────────────────────
    # CoinGecko Pro — unlimited history + circulating supply
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_coingecko_markets(self, n: int = 101) -> pd.DataFrame:
        """Fetch top n coins. Pro key removes rate limits."""
        print(f"[DATA] Fetching top {n} coins from CoinGecko Pro...")
        coins, page = [], 1
        while len(coins) < n:
            batch = safe_get("https://pro-api.coingecko.com/api/v3/coins/markets", {
                "vs_currency": "usd",
                "order":       "market_cap_desc",
                "per_page":    100,
                "page":        page,
                "sparkline":   "false",
            }, headers=cg_pro_headers())
            # Guard — batch must be a non-empty list
            if not batch or not isinstance(batch, list):
                print(f"  WARNING: unexpected response on page {page}: {batch}")
                break
            coins.extend(batch)
            if len(batch) < 100:
                break   # last page
            page += 1
            time.sleep(0.3)
        if not coins:
            print("  ERROR: no coins returned from CoinGecko Pro markets endpoint")
            return pd.DataFrame()
        df = pd.DataFrame(coins[:n])
        if "symbol" not in df.columns:
            print(f"  ERROR: unexpected columns: {list(df.columns)}")
            return pd.DataFrame()
        df["symbol"]         = df["symbol"].str.upper()
        df["asset_type"]     = df.apply(lambda r: self._classify_asset_type(r["id"], r["symbol"]), axis=1)
        df["exchange_token"] = df["symbol"].apply(self._is_exchange_token)
        counts = df["asset_type"].value_counts().to_dict()
        exch   = df["exchange_token"].sum()
        print(f"  Got {len(df)} coins — CRYPTO:{counts.get('CRYPTO',0)} "
              f"STABLECOIN:{counts.get('STABLECOIN',0)} TOKENIZED:{counts.get('TOKENIZED_FUND',0)} "
              f"COMMODITY:{counts.get('COMMODITY',0)} | Exchange tokens flagged: {exch}")
        self.cg_df = df
        return df

    def fetch_coingecko_history_pro(self, coin_id: str,
                                     from_date: str = "2010-01-01",
                                     to_date: str = None) -> pd.DataFrame:
        """
        Fetch full daily OHLCV + circulating supply from CoinGecko Pro.
        Uses /market_chart/range — unlimited history on pro tier.
        Returns DataFrame with date, close, circulating_supply columns.
        """
        if to_date is None:
            to_date = datetime.utcnow().strftime("%Y-%m-%d")
        from_ts = int(pd.to_datetime(from_date).timestamp())
        to_ts   = int(pd.to_datetime(to_date).timestamp())

        data = safe_get(
            f"https://pro-api.coingecko.com/api/v3/coins/{coin_id}/market_chart/range",
            {"vs_currency":"usd","from":from_ts,"to":to_ts,"interval":"daily"},
            headers=cg_pro_headers()
        )
        time.sleep(0.3)
        if not data:
            return pd.DataFrame()

        prices = data.get("prices", [])
        market_caps = data.get("market_caps", [])

        df = pd.DataFrame(prices, columns=["timestamp","close"])
        df["date"]   = pd.to_datetime(df["timestamp"], unit="ms")
        df["symbol"] = coin_id.upper()

        # Add market cap for approximate supply calculation
        if market_caps:
            mc_df = pd.DataFrame(market_caps, columns=["timestamp","marketcap"])
            df = df.merge(mc_df, on="timestamp", how="left")

        # circulating_supply approximated as marketcap / close
        if "marketcap" in df.columns:
            df["circulating_supply"] = df.apply(
                lambda r: r["marketcap"] / r["close"] if r["close"] > 0 else None, axis=1
            )

        for col in ["open","high","low","volume"]:
            df[col] = None

        return df[["symbol","date","open","high","low","close","volume",
                   "marketcap","circulating_supply"]].dropna(subset=["date","close"])

    def fetch_coingecko_supply_at_date(self, coin_id: str, as_of_date: str) -> float:
        """
        Get circulating supply for a coin at a specific historical date.
        Used by Module 6 to calculate inflation at the cycle entry point.
        Returns 0.0 if not available.
        """
        target = pd.to_datetime(as_of_date)
        from_ts = int((target - timedelta(days=370)).timestamp())
        to_ts   = int((target + timedelta(days=5)).timestamp())

        data = safe_get(
            f"https://pro-api.coingecko.com/api/v3/coins/{coin_id}/market_chart/range",
            {"vs_currency":"usd","from":from_ts,"to":to_ts,"interval":"daily"},
            headers=cg_pro_headers()
        )
        time.sleep(0.3)
        if not data:
            return 0.0

        prices     = data.get("prices", [])
        mkt_caps   = data.get("market_caps", [])
        if not prices or not mkt_caps:
            return 0.0

        df = pd.DataFrame(prices, columns=["timestamp","close"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
        mc = pd.DataFrame(mkt_caps, columns=["timestamp","marketcap"])
        df = df.merge(mc, on="timestamp", how="left")
        df["supply"] = df.apply(
            lambda r: r["marketcap"] / r["close"] if r["close"] > 0 else None, axis=1
        )
        before = df[df["date"] <= target].dropna(subset=["supply"])
        if before.empty:
            return 0.0
        return float(before.iloc[-1]["supply"])

    def fetch_coingecko_history_batch_pro(self, cg_df: pd.DataFrame,
                                           kaggle_df: pd.DataFrame) -> pd.DataFrame:
        """
        Pro version of history batch — fetches unlimited history for missing coins.
        No rate limit issues on Pro tier. Includes circulating_supply column.
        """
        kaggle_symbols = set(kaggle_df["symbol"].str.upper().unique()) if not kaggle_df.empty else set()
        missing_coins  = cg_df[~cg_df["symbol"].str.upper().isin(kaggle_symbols)]
        if missing_coins.empty:
            print("[DATA] All coins covered by Kaggle — no CoinGecko Pro fetch needed.")
            return pd.DataFrame()
        print(f"[DATA] CoinGecko Pro — fetching full history for {len(missing_coins)} coins...")
        all_dfs, failed = [], []
        for _, row in missing_coins.iterrows():
            coin_id = row["id"]
            symbol  = str(row["symbol"]).upper()
            df = self.fetch_coingecko_history_pro(coin_id)
            if not df.empty:
                df["symbol"] = symbol
                all_dfs.append(df)
                print(f"  ✅ {symbol}: {len(df)} rows "
                      f"({df['date'].min().date()} → {df['date'].max().date()})")
            else:
                failed.append(symbol)
                print(f"  ❌ {symbol} failed")
        if not all_dfs:
            return pd.DataFrame()
        result = pd.concat(all_dfs, ignore_index=True)
        if failed: print(f"  ⚠️  Failed: {failed}")
        return result

    def fetch_inflation_rate_pro(self, coin_id: str, symbol: str) -> float:
        """
        Calculate annual inflation from CoinGecko Pro supply data.
        Compares supply 365 days ago vs today.
        """
        now_supply = self.fetch_coingecko_supply_at_date(coin_id, datetime.utcnow().strftime("%Y-%m-%d"))
        ago_supply = self.fetch_coingecko_supply_at_date(coin_id, (datetime.utcnow() - timedelta(days=365)).strftime("%Y-%m-%d"))
        if ago_supply and ago_supply > 0:
            return round(((now_supply - ago_supply) / ago_supply) * 100, 2)
        return -1.0

    def fetch_all_inflation_pro(self, cg_df: pd.DataFrame) -> dict:
        """Fetch current inflation for all coins using Pro supply data."""
        print(f"[DATA] Fetching inflation rates via CoinGecko Pro for {len(cg_df)} coins...")
        out = {}
        for _, row in cg_df.iterrows():
            coin_id = row["id"]
            symbol  = str(row["symbol"]).upper()
            out[symbol] = self.fetch_inflation_rate_pro(coin_id, symbol)
            time.sleep(0.3)
        return out

    # ─────────────────────────────────────────────────────────────────────────
    # Binance.US (unchanged from free version)
    # ─────────────────────────────────────────────────────────────────────────
    BINANCE_ENDPOINTS = [
        "https://api.binance.us/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    ]

    def _fetch_binance_pair(self, pair: str):
        for url in self.BINANCE_ENDPOINTS:
            all_rows = []
            start_ms = 1000000000000
            while True:
                data = safe_get(url, {"symbol":pair,"interval":"1d","startTime":start_ms,"limit":1000})
                if not data or len(data) == 0: break
                all_rows.extend(data)
                if len(data) < 1000: break
                start_ms = data[-1][0] + 1
                time.sleep(0.2)
            if all_rows:
                return all_rows, "Binance.US" if "binance.us" in url else "Binance"
        return [], None

    def fetch_binance_history(self, symbol: str) -> pd.DataFrame:
        for quote in ["USDT","BUSD","BTC"]:
            rows, source = self._fetch_binance_pair(f"{symbol.upper()}{quote}")
            if rows:
                df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume","close_time","quote_vol","trades","taker_buy_base","taker_buy_quote","ignore"])
                df["date"]   = pd.to_datetime(df["timestamp"], unit="ms")
                df["symbol"] = symbol.upper()
                for col in ["open","high","low","close","volume"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df["marketcap"] = None; df["circulating_supply"] = None
                result = df[["symbol","date","open","high","low","close","volume","marketcap","circulating_supply"]].dropna(subset=["date","close"])
                print(f"  ✅ {source} {symbol}: {len(result):,} rows")
                return result
        print(f"  ❌ Binance: no pair for {symbol}")
        return pd.DataFrame()

    def fetch_binance_history_batch(self, symbols: list, kaggle_df: pd.DataFrame) -> pd.DataFrame:
        kaggle_syms = set(kaggle_df["symbol"].str.upper().unique()) if not kaggle_df.empty else set()
        missing = [s for s in symbols if s.upper() not in kaggle_syms]
        if not missing: return pd.DataFrame()
        print(f"[DATA] Binance — {len(missing)} coins...")
        dfs = []
        for sym in missing:
            df = self.fetch_binance_history(sym)
            if not df.empty: dfs.append(df)
            time.sleep(0.3)
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    # ─────────────────────────────────────────────────────────────────────────
    # Gate.io (unchanged from free version)
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_gateio_history(self, symbol: str) -> pd.DataFrame:
        for quote in ["USDT","BTC"]:
            pair = f"{symbol.upper()}_{quote}"
            all_rows, params = [], {"currency_pair":pair,"interval":"1d","limit":1000}
            data = safe_get("https://api.gateio.ws/api/v4/spot/candlesticks", params=params)
            if not data or not isinstance(data, list): continue
            all_rows.extend(data)
            while len(data) == 1000:
                params["to"] = int(float(all_rows[0][0])) - 1
                data = safe_get("https://api.gateio.ws/api/v4/spot/candlesticks", params=params)
                if not data or not isinstance(data, list): break
                all_rows = data + all_rows
                time.sleep(0.3)
            if all_rows:
                df = pd.DataFrame(all_rows, columns=["timestamp","volume","close","high","low","open","quote_volume","confirmed"])
                df["date"] = pd.to_datetime(df["timestamp"].astype(float), unit="s")
                df["symbol"] = symbol.upper()
                for col in ["open","high","low","close","volume"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df["marketcap"] = None; df["circulating_supply"] = None
                result = df[["symbol","date","open","high","low","close","volume","marketcap","circulating_supply"]]
                result = result.dropna(subset=["date","close"])[result["close"]>0].sort_values("date").drop_duplicates("date")
                if not result.empty:
                    print(f"  ✅ Gate.io {pair}: {len(result):,} rows")
                    return result
        print(f"  ❌ Gate.io: no pair for {symbol}")
        return pd.DataFrame()

    def fetch_gateio_history_batch(self, symbols: list, covered_df: pd.DataFrame) -> pd.DataFrame:
        covered = set(covered_df["symbol"].str.upper().unique()) if not covered_df.empty else set()
        missing = [s for s in symbols if s.upper() not in covered]
        if not missing: return pd.DataFrame()
        print(f"[DATA] Gate.io — {len(missing)} coins...")
        dfs = []
        for sym in missing:
            df = self.fetch_gateio_history(sym)
            if not df.empty: dfs.append(df)
            time.sleep(0.3)
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    # ─────────────────────────────────────────────────────────────────────────
    # Merge all sources (pro version — uses CoinGecko Pro history)
    # ─────────────────────────────────────────────────────────────────────────
    def merge_all_sources(self, kaggle_df, binance_df=None, gateio_df=None,
                           cg_history_df=None, cg_df=None) -> pd.DataFrame:
        """
        Merge all price sources. Priority: Kaggle → Binance.US → Gate.io → CoinGecko Pro
        Also joins asset_type and exchange_token flag onto master dataset.

        SUPPLY DATA INJECTION:
        CoinGecko Pro supply data is injected onto ALL rows regardless of price source.
        This means a coin whose price comes from Kaggle still gets circulating_supply
        populated from CoinGecko Pro by matching on symbol + date.
        Without this step inflation calculations return -1.0 for Kaggle-sourced coins.
        """
        print("[DATA] Merging all price sources (Kaggle → Binance.US → Gate.io → CoinGecko Pro)...")
        kaggle_syms  = set(kaggle_df["symbol"].unique()) if not kaggle_df.empty else set()
        binance_syms = set(binance_df["symbol"].unique()) if binance_df is not None and not binance_df.empty else set()
        gateio_syms  = set(gateio_df["symbol"].unique()) if gateio_df is not None and not gateio_df.empty else set()
        cg_syms      = set(cg_history_df["symbol"].unique()) if cg_history_df is not None and not cg_history_df.empty else set()

        # ── Step 1: Build price DataFrame from priority sources ───────────────
        pieces = [kaggle_df] if not kaggle_df.empty else []
        added_b = added_g = added_cg = 0

        if binance_df is not None and not binance_df.empty:
            for sym in binance_syms - kaggle_syms:
                pieces.append(binance_df[binance_df["symbol"] == sym]); added_b += 1
        if gateio_df is not None and not gateio_df.empty:
            covered_bg = kaggle_syms | binance_syms
            for sym in gateio_syms - covered_bg:
                pieces.append(gateio_df[gateio_df["symbol"] == sym]); added_g += 1
        if cg_history_df is not None and not cg_history_df.empty:
            covered_all = kaggle_syms | binance_syms | gateio_syms
            for sym in cg_syms - covered_all:
                pieces.append(cg_history_df[cg_history_df["symbol"] == sym]); added_cg += 1

        if not pieces:
            print("  ERROR: no price data available.")
            return pd.DataFrame()

        merged = pd.concat(pieces, ignore_index=True).sort_values(["symbol","date"]).reset_index(drop=True)
        print(f"  Kaggle:{len(kaggle_syms):>4}  Binance:{added_b:>3}  Gate:{added_g:>3}  CG-Pro:{added_cg:>3}")

        # ── Step 2: Inject CoinGecko Pro supply data onto ALL rows ───────────
        # This populates circulating_supply + marketcap for coins whose price
        # came from Kaggle/Binance/Gate but whose supply data is in CoinGecko Pro.
        # Match on symbol + date (exact). For dates without an exact match,
        # forward-fill supply within each coin (supply changes slowly day to day).
        if cg_history_df is not None and not cg_history_df.empty:
            supply_cols = ["symbol","date","circulating_supply","marketcap"]
            supply_cols = [c for c in supply_cols if c in cg_history_df.columns]
            supply_df   = cg_history_df[supply_cols].copy()
            supply_df["date"] = pd.to_datetime(supply_df["date"], format="mixed")
            merged["date"]    = pd.to_datetime(merged["date"],    format="mixed")

            # Drop existing supply columns — will be replaced by CG Pro data
            for col in ["circulating_supply","marketcap"]:
                if col in merged.columns:
                    merged.drop(columns=[col], inplace=True)

            merged = merged.merge(supply_df, on=["symbol","date"], how="left")

            # Forward-fill supply within each coin for dates without exact match
            merged = merged.sort_values(["symbol","date"])
            merged["circulating_supply"] = (merged.groupby("symbol")["circulating_supply"]
                                            .transform(lambda x: x.ffill().bfill()))
            merged["marketcap"] = (merged.groupby("symbol")["marketcap"]
                                   .transform(lambda x: x.ffill().bfill()))

            supply_populated = merged["circulating_supply"].notna().sum()
            print(f"  Supply injected: {supply_populated:,} rows populated "
                  f"({supply_populated/len(merged)*100:.1f}% of all rows)")

        # ── Step 3: Join asset_type and exchange_token ────────────────────────
        if cg_df is not None and "asset_type" in cg_df.columns:
            asset_map    = cg_df.set_index("symbol")["asset_type"].to_dict()
            exch_map     = cg_df.set_index("symbol")["exchange_token"].to_dict() \
                           if "exchange_token" in cg_df.columns else {}
            merged["asset_type"]     = merged["symbol"].map(asset_map).fillna("CRYPTO")
            merged["exchange_token"] = merged["symbol"].map(exch_map).fillna(False)
        else:
            merged["asset_type"]     = "CRYPTO"
            merged["exchange_token"] = False

        counts = merged.drop_duplicates("symbol")["asset_type"].value_counts().to_dict()
        print(f"  asset_type — CRYPTO:{counts.get('CRYPTO',0)} "
              f"STABLECOIN:{counts.get('STABLECOIN',0)} "
              f"TOKENIZED:{counts.get('TOKENIZED_FUND',0)} "
              f"COMMODITY:{counts.get('COMMODITY',0)}")
        print(f"  ✅ Final: {len(merged):,} rows across {merged['symbol'].nunique()} coins")
        return merged

    # ─────────────────────────────────────────────────────────────────────────
    # Santiment Pro — historical dev activity, user activity, whale tx
    # ─────────────────────────────────────────────────────────────────────────
    # Santiment slug map — Santiment uses project slugs not ticker symbols
    # Maps our symbol → Santiment slug for API calls
    SANTIMENT_SLUG_MAP = {
        "BTC":"bitcoin","ETH":"ethereum","BNB":"binance-coin","XRP":"ripple",
        "SOL":"solana","ADA":"cardano","DOGE":"dogecoin","TRX":"tron",
        "LINK":"chainlink","DOT":"polkadot","MATIC":"matic-network","LTC":"litecoin",
        "BCH":"bitcoin-cash","XLM":"stellar","XMR":"monero","ETC":"ethereum-classic",
        "ATOM":"cosmos","ALGO":"algorand","XTZ":"tezos","FIL":"filecoin",
        "THETA":"theta-token","VET":"vechain","EOS":"eos","NEO":"neo",
        "DASH":"dash","ZEC":"zcash","HBAR":"hedera-hashgraph","NEAR":"near-protocol",
        "AVAX":"avalanche","UNI":"uniswap","AAVE":"aave","CRV":"curve-dao-token",
        "MKR":"maker","SNX":"synthetix-network-token","COMP":"compound-finance",
        "SUSHI":"sushi","YFI":"yearn-finance","FTM":"fantom","ONE":"harmony",
        "KAVA":"kava","CELO":"celo","ROSE":"oasis-network","FLOW":"flow",
        "ICP":"internet-computer","APT":"aptos","SUI":"sui","ARB":"arbitrum",
        "OP":"optimism","INJ":"injective-protocol","SEI":"sei-network",
        "TAO":"bittensor","KAS":"kaspa","FLR":"flare-network","MNT":"mantle",
        "TON":"toncoin","RENDER":"render-token","PEPE":"pepe","BONK":"bonk",
        "WLD":"worldcoin","HYPE":"hyperliquid","ONDO":"ondo-finance","ENA":"ethena",
        "MORPHO":"morpho-network","JUP":"jupiter","QNT":"quant-network",
        "SHIB":"shiba-inu","CRO":"crypto-com-coin","FET":"fetch-ai",
        "GRT":"the-graph","STX":"stacks","RUNE":"thorchain",
        "MANA":"decentraland","SAND":"the-sandbox","AXS":"axie-infinity",
        "GALA":"gala","IMX":"immutable-x","LDO":"lido-dao","RPL":"rocket-pool",
        "CVX":"convex-finance","NEXO":"nexo","OKB":"okb","LEO":"leo-token",
        "BGB":"bitget-token","KCS":"kucoin-shares","GT":"gate","HTX":"huobi-token",
        "DCR":"decred","ZIL":"zilliqa","IOTA":"iota","BAT":"basic-attention-token",
        "CHZ":"chiliz","ENJ":"enjin-coin","WBT":"whitebit-coin",
        # Confirmed from slug test March 2026
        "AR":"arweave","ASTER":"astar","BSV":"bitcoin-sv","BTT":"bittorrent",
        "ENS":"ethereum-name-service","GLM":"golem-network-tokens","GNO":"gnosis-gno",
        "HNT":"helium","LPT":"livepeer","POL":"polygon-ecosystem-token","QTUM":"qtum",
        "RVN":"ravencoin","TEL":"telcoin","TFUEL":"theta-fuel","TRAC":"origintrail",
        "XEC":"ecash","ZEN":"zencash","ZRX":"0x","SYRUP":"maple-finance",
        "XRP":"ripple","HBAR":"hedera-hashgraph",
        # Slug fixes confirmed March 2026
        "COMP":"compound","CRV":"curve","DOT":"polkadot-new","MORPHO":"morpho",
        "JUP":"jupiter-ag","WLD":"worldcoin-org","QNT":"quant",
        "XDC":"xinfin-network","THETA":"theta","RENDER":"render",
        # No Santiment data — exchange tokens, memecoins, new coins
        # ARB, FET, FIL, STX, LEO, BGB, OKB, KCS, WBT, BONK, PEPE,
        # GALA, KAS, RAIN, RIVER, SIREN, WLFI etc. — dev_activity = 0
    }

    def _sant_slug(self, symbol: str) -> str:
        """Convert ticker symbol to Santiment project slug."""
        return self.SANTIMENT_SLUG_MAP.get(symbol.upper(), symbol.lower())

    def _sant_query(self, slug: str, metric: str,
                    from_date: str, to_date: str) -> list:
        """
        Execute a single Santiment GraphQL query.
        No API key required — dev_activity and daily_active_addresses
        are freely available with full historical depth back to 2015.
        Whale transactions and transaction volume are paywalled.
        Rate limit: ~1 req/sec on free tier to be safe.
        """
        query = """
        {
          getMetric(metric: "%s") {
            timeseriesData(slug: "%s", from: "%sT00:00:00Z",
                           to: "%sT00:00:00Z", interval: "1d") {
              datetime value
            }
          }
        }
        """ % (metric, slug, from_date, to_date)
        try:
            resp = requests.post(
                "https://api.santiment.net/graphql",
                json={"query": query},
                timeout=30
            )
            data = resp.json()
            if "errors" in data:
                err = data["errors"][0]["message"]
                if "outside the allowed interval" in err:
                    return []   # paywalled — skip silently
                if "not supported" in err or "deprecated" in err:
                    return []   # invalid metric
                print(f"  WARNING: Santiment {metric}/{slug} — {err[:60]}")
                return []
            return data.get("data",{}).get("getMetric",{}).get("timeseriesData",[]) or []
        except Exception as e:
            print(f"  WARNING: Santiment {metric}/{slug} failed — {e}")
            return []

    def fetch_santiment_historical(self, symbol: str,
                                    from_date: str, to_date: str) -> pd.DataFrame:
        """
        Fetch historical Santiment metrics for a single coin.

        FREE (no key, full history to 2015):
          dev_activity               — GitHub commit activity (BCB #1 metric)
          daily_active_addresses     — unique active addresses per day
          dev_activity_contributors  — unique developers contributing

        PAYWALLED (require Business Max $999/mo):
          whale_transaction_count    — large wallet movements
          transaction_volume         — on-chain transfer volume
          exchange_inflow/outflow    — exchange flow data

        Returns DataFrame with columns:
          date, dev_activity, user_activity, whale_tx, symbol
        whale_tx and user_activity will be 0.0 until paid plan obtained.
        """
        slug = self._sant_slug(symbol)

        # ── Free metrics — full historical depth ──────────────────────────────
        rows_dev = self._sant_query(slug, "dev_activity", from_date, to_date)
        time.sleep(1.0)
        rows_daa = self._sant_query(slug, "active_addresses_24h", from_date, to_date)
        time.sleep(1.0)
        rows_contrib = self._sant_query(slug, "dev_activity_contributors_count",
                                        from_date, to_date)
        time.sleep(1.0)

        # ── Paywalled metrics — attempt if key provided, skip if not ──────────
        rows_wh = []
        rows_tx = []
        if SANTIMENT_API_KEY != "YOUR_SANTIMENT_API_KEY":
            rows_wh = self._sant_query_auth(slug,
                "whale_transaction_count_100k_usd_to_inf", from_date, to_date)
            time.sleep(0.5)
            rows_tx = self._sant_query_auth(slug,
                "transaction_volume", from_date, to_date)
            time.sleep(0.5)

        if not rows_dev:
            return pd.DataFrame()

        df = pd.DataFrame([
            {"date": d["datetime"][:10], "dev_activity": d["value"]}
            for d in rows_dev
        ])

        # Merge daily active addresses as user_activity proxy
        if rows_daa:
            daa_df = pd.DataFrame([
                {"date": d["datetime"][:10], "user_activity": d["value"]}
                for d in rows_daa
            ])
            df = df.merge(daa_df, on="date", how="left")

        # Merge contributor count
        if rows_contrib:
            contrib_df = pd.DataFrame([
                {"date": d["datetime"][:10], "dev_contributors": d["value"]}
                for d in rows_contrib
            ])
            df = df.merge(contrib_df, on="date", how="left")

        # Merge paywalled metrics if available
        if rows_wh:
            wh_df = pd.DataFrame([
                {"date": d["datetime"][:10], "whale_tx": d["value"]}
                for d in rows_wh
            ])
            df = df.merge(wh_df, on="date", how="left")
        if rows_tx:
            tx_df = pd.DataFrame([
                {"date": d["datetime"][:10], "tx_volume": d["value"]}
                for d in rows_tx
            ])
            df = df.merge(tx_df, on="date", how="left")

        df["date"]   = pd.to_datetime(df["date"])
        df["symbol"] = symbol.upper()
        df = df.sort_values("date")

        # Fill missing columns with 0
        for col in ["dev_activity","user_activity","whale_tx",
                    "tx_volume","dev_contributors"]:
            if col not in df.columns: df[col] = 0.0
            df[col] = df[col].fillna(0.0)
        return df

    def fetch_santiment_batch_historical(self, symbols: list,
                                          from_date: str, to_date: str) -> dict:
        """
        Fetch Santiment historical data for all symbols.
        No API key required for dev_activity and daily_active_addresses.
        Full historical depth back to 2015 confirmed on free tier.
        Rate limit: ~1 req/sec — batch of 100 coins takes ~5 minutes.
        Returns dict: {symbol: DataFrame(date, dev_activity, user_activity,
                                         whale_tx, dev_contributors)}
        """
        print(f"[DATA] Santiment — historical dev activity for {len(symbols)} coins...")
        print(f"       Free tier — dev_activity + active_addresses (no key needed)")
        print(f"       Rate: ~1s/metric/coin — est. {len(symbols)*3//60+1} min\n")
        result  = {}
        failed  = []
        for i, sym in enumerate(symbols):
            df = self.fetch_santiment_historical(sym, from_date, to_date)
            if not df.empty:
                result[sym] = df
                dev_avg = df["dev_activity"].mean()
                print(f"  ✅ {sym:>8} ({i+1:>3}/{len(symbols)}): "
                      f"{len(df)} rows  avg dev: {dev_avg:.1f}")
            else:
                failed.append(sym)
                print(f"  ⚠️  {sym:>8} ({i+1:>3}/{len(symbols)}): no data")
        print(f"\n  ✅ Santiment history: {len(result)} coins")
        if failed:
            print(f"  No data for: {failed[:15]}")
        self.sant_hist = result
        return result

    def fetch_santiment_current(self) -> pd.DataFrame:
        """
        Fetch current 30-day Santiment metrics for all coins.
        Uses free endpoint — dev_activity and active_addresses_24h.
        Whale tx and transaction volume require paid plan.
        """
        print("[DATA] Santiment current metrics (free tier)...")
        date_to   = datetime.utcnow().strftime("%Y-%m-%d")
        date_from = (datetime.utcnow()-timedelta(days=31)).strftime("%Y-%m-%d")
        rows = []
        # Fetch per-coin using slug map
        for sym, slug in list(self.SANTIMENT_SLUG_MAP.items())[:100]:
            dev_rows = self._sant_query(slug, "dev_activity", date_from, date_to)
            daa_rows = self._sant_query(slug, "active_addresses_24h", date_from, date_to)
            time.sleep(0.3)
            dev_30d = sum(d["value"] for d in dev_rows) if dev_rows else 0.0
            daa_30d = sum(d["value"] for d in daa_rows) / len(daa_rows) \
                      if daa_rows else 0.0
            rows.append({
                "symbol":           sym.upper(),
                "dev_activity_30d": round(dev_30d, 2),
                "user_activity_30d":round(daa_30d, 2),
                "whale_tx_30d":     0.0,  # paywalled — placeholder
            })
        self.sant_df = pd.DataFrame(rows)
        populated = (self.sant_df["dev_activity_30d"] > 0).sum()
        print(f"  ✅ Santiment current: {len(self.sant_df)} coins, "
              f"{populated} with dev activity")
        return self.sant_df

    # ─────────────────────────────────────────────────────────────────────────
    # LunarCrush Pro — historical sentiment + galaxy score
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_lunarcrush_historical(self, symbol: str,
                                     from_date: str, to_date: str) -> pd.DataFrame:
        """
        Fetch historical galaxy score and sentiment from LunarCrush Pro.
        Returns daily DataFrame with date, galaxy_score, sentiment columns.
        Returns empty DataFrame on 429 so batch function can retry.
        """
        if LUNARCRUSH_PRO_KEY == "YOUR_LUNARCRUSH_PRO_KEY":
            return pd.DataFrame()
        from_ts = int(pd.to_datetime(from_date).timestamp())
        to_ts   = int(pd.to_datetime(to_date).timestamp())
        try:
            r = requests.get(
                f"https://lunarcrush.com/api4/public/coins/{symbol.lower()}/time-series/v2",
                params={"bucket":"day","start":from_ts,"end":to_ts},
                headers=lc_pro_headers(),
                timeout=20
            )
            if r.status_code == 429:
                return pd.DataFrame()   # signal to batch function to retry
            if r.status_code != 200:
                print(f"  WARNING: LunarCrush {symbol} status {r.status_code}")
                return pd.DataFrame()
            data = r.json()
        except Exception as e:
            print(f"  WARNING: LunarCrush {symbol} failed — {e}")
            return pd.DataFrame()

        if not data or "data" not in data:
            return pd.DataFrame()
        rows = []
        for pt in data["data"]:
            rows.append({
                "date":         pd.to_datetime(pt.get("time"), unit="s"),
                "galaxy_score": pt.get("galaxy_score", 0),
                "sentiment":    pt.get("sentiment", 0),
                "social_volume":pt.get("social_volume", 0),
            })
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["symbol"] = symbol.upper()
        return df.sort_values("date")

    def fetch_lunarcrush_batch_historical(self, symbols: list,
                                           from_date: str, to_date: str) -> dict:
        """
        Fetch LunarCrush historical for all symbols.
        Individual plan: 10 requests/min, 2000/day.
        Uses 7 second sleep between calls to stay under 10/min limit.
        Retries once on 429 with 60 second backoff.
        Returns dict: {symbol: DataFrame}
        """
        if LUNARCRUSH_PRO_KEY == "YOUR_LUNARCRUSH_PRO_KEY":
            print("[DATA] LunarCrush SKIPPED — no key.")
            return {}
        print(f"[DATA] LunarCrush Pro — historical sentiment for {len(symbols)} coins...")
        print(f"       Rate limit: 10 req/min — sleeping 7s between calls")
        print(f"       Estimated time: ~{len(symbols) * 7 // 60 + 1} minutes\n")
        result  = {}
        failed  = []
        for i, sym in enumerate(symbols):
            df = self.fetch_lunarcrush_historical(sym, from_date, to_date)
            if df.empty:
                # 429 retry — wait 65 seconds and try once more
                print(f"  ⏳ {sym} — rate limit hit, waiting 65s before retry...")
                time.sleep(65)
                df = self.fetch_lunarcrush_historical(sym, from_date, to_date)
            if not df.empty:
                result[sym] = df
                print(f"  ✅ {sym:>8} ({i+1:>3}/{len(symbols)}): "
                      f"{len(df)} rows  "
                      f"galaxy_score: {'✅' if 'galaxy_score' in df.columns else '❌'}")
            else:
                failed.append(sym)
                print(f"  ❌ {sym:>8} ({i+1:>3}/{len(symbols)}): failed after retry")
            time.sleep(7)   # 7s = ~8.5 req/min — safely under 10/min limit
        print(f"\n  ✅ LunarCrush history: {len(result)} coins fetched")
        if failed:
            print(f"  ❌ Failed ({len(failed)}): {failed}")
        self.lc_hist = result
        return result

    def fetch_lunarcrush_current(self, symbols: list) -> pd.DataFrame:
        """Fetch current LunarCrush metrics for live model."""
        if LUNARCRUSH_PRO_KEY == "YOUR_LUNARCRUSH_PRO_KEY":
            print("[DATA] LunarCrush SKIPPED — no key.")
            return pd.DataFrame(columns=["symbol","galaxy_score","social_score","sentiment_score","social_volume_24h"])
        rows = []
        for sym in symbols[:100]:
            data = safe_get(f"https://lunarcrush.com/api4/public/coins/{sym.lower()}/v1",
                            headers=lc_pro_headers())
            time.sleep(0.3)
            if data and "data" in data:
                d = data["data"]
                rows.append({"symbol":sym.upper(),"galaxy_score":d.get("galaxy_score",0),
                             "social_score":d.get("social_score",0),
                             "sentiment_score":d.get("sentiment",0),
                             "social_volume_24h":d.get("social_volume",0)})
        self.sentiment_df = pd.DataFrame(rows)
        return self.sentiment_df

    # ─────────────────────────────────────────────────────────────────────────
    # Coinglass Pro — historical liquidations (2020+ only)
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_coinglass_historical(self, symbol: str, days: int = 30) -> pd.DataFrame:
        """
        Fetch historical liquidation data from Coinglass Pro.
        Only available from ~2020 when perpetual futures became mainstream.
        Returns DataFrame with date, long_liq_usd, short_liq_usd, total_liq_usd.
        """
        if COINGLASS_API_KEY == "YOUR_COINGLASS_API_KEY":
            return pd.DataFrame()
        data = safe_get(
            "https://open-api.coinglass.com/public/v2/liquidation_history",
            {"symbol":symbol.upper(),"interval":"1d","days":days},
            headers={"coinglassSecret":COINGLASS_API_KEY}
        )
        if not data or "data" not in data:
            return pd.DataFrame()
        rows = []
        for item in data.get("data",[]):
            total = item.get("longLiquidationUsd",0) + item.get("shortLiquidationUsd",0)
            rows.append({
                "date":           pd.to_datetime(item.get("time"), unit="ms"),
                "long_liq_usd":   item.get("longLiquidationUsd",0),
                "short_liq_usd":  item.get("shortLiquidationUsd",0),
                "total_liq_usd":  total,
            })
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["symbol"] = symbol.upper()
        return df.sort_values("date")

    def fetch_coinglass_current(self) -> pd.DataFrame:
        """
        Fetch current OI and funding rate snapshot from Coinglass.
        Hobbyist plan confirmed working endpoints:
          - /public/v2/open_interest?symbol=X — current OI + funding rate per coin
            Returns 25 rows (one per exchange) — we use the "All" aggregate row

        NOT available on Hobbyist plan:
          - liquidation_ex — paywalled (returns 40001)
          - liquidation_history — paywalled
          - open_interest_history — paywalled

        Returns DataFrame with columns:
          symbol, oi_usd, funding_rate_avg, liq_24h_usd (0 — unavailable)
        """
        if COINGLASS_API_KEY == "YOUR_COINGLASS_API_KEY":
            print("[DATA] Coinglass SKIPPED — no key.")
            return pd.DataFrame(columns=["symbol","oi_usd",
                                         "funding_rate_avg","liq_24h_usd"])

        headers = {"coinglassSecret": COINGLASS_API_KEY}
        rows    = []

        # Fetch OI + funding for each symbol we track
        target_symbols = [
            "BTC","ETH","SOL","BNB","XRP","ADA","DOGE","TRX","LINK","DOT",
            "AVAX","MATIC","LTC","BCH","XLM","XMR","ETC","ATOM","ALGO","UNI",
            "AAVE","CRV","MKR","SNX","COMP","SUSHI","YFI","FTM","ONE","NEAR",
            "APT","SUI","ARB","OP","INJ","SEI","TAO","KAS","RENDER","PEPE",
            "BONK","WLD","HYPE","ONDO","ENA","JUP","QNT","SHIB","GRT","STX",
            "RUNE","MANA","SAND","AXS","GALA","IMX","LDO","CVX","HBAR","ICP",
            "FIL","FLOW","ROSE","IOTA","VET","NEO","DASH","ZEC","DCR","XTZ",
            "FET","CHZ","ENJ","BAT","ZRX","GLM","GNO","HNT","LPT","ENS",
        ]

        print(f"[DATA] Coinglass — fetching OI + funding for "
              f"{len(target_symbols)} coins...")

        for sym in target_symbols:
            try:
                r = requests.get(
                    "https://open-api.coinglass.com/public/v2/open_interest",
                    params={"symbol": sym},
                    headers=headers, timeout=10)
                data = r.json()
                if data.get("code") == "0" and data.get("data"):
                    # Find the "All" aggregate row
                    all_row = next(
                        (d for d in data["data"]
                         if d.get("exchangeName") == "All"), None)
                    if all_row:
                        rows.append({
                            "symbol":           sym.upper(),
                            "oi_usd":           round(all_row.get("openInterest", 0), 2),
                            "funding_rate_avg": round(all_row.get("avgFundingRate", 0), 6),
                            "liq_24h_usd":      0,  # unavailable on Hobbyist
                        })
                time.sleep(0.3)
            except Exception as e:
                print(f"  WARNING: Coinglass {sym} failed — {e}")
                time.sleep(0.3)

        if not rows:
            return pd.DataFrame(columns=["symbol","oi_usd",
                                         "funding_rate_avg","liq_24h_usd"])

        self.liq_df = pd.DataFrame(rows)
        populated_oi = (self.liq_df["oi_usd"] > 0).sum()
        populated_fr = (self.liq_df["funding_rate_avg"] != 0).sum()
        print(f"  ✅ Coinglass: {len(self.liq_df)} coins, "
              f"OI={populated_oi}, funding={populated_fr}")
        return self.liq_df

    # ─────────────────────────────────────────────────────────────────────────
    # Binance Futures — Open Interest, Funding Rate, Liquidations (FREE)
    # No API key required. Covers all coins traded on Binance futures.
    # Data available from ~2019-2020 when perp futures launched on Binance.
    # Binance represents ~40-60% of global crypto futures volume — strong proxy.
    # ─────────────────────────────────────────────────────────────────────────

    BINANCE_FUTURES_BASE = "https://api.binance.us"

    def fetch_open_interest_historical(self, symbol: str,
                                        from_date: str = "2019-01-01",
                                        to_date:   str = None) -> pd.DataFrame:
        """
        Fetch daily open interest history from Binance.US futures.
        Falls back to Binance.com if Binance.US doesn't have the pair.
        """
        pair     = f"{symbol.upper()}USDT"
        endpoints = [
            "https://api.binance.us/futures/data/openInterestHist",
            "https://fapi.binance.com/futures/data/openInterestHist",
        ]

        all_rows = []
        start_ts = int(pd.to_datetime(from_date).timestamp() * 1000)
        end_ts   = int(pd.to_datetime(to_date or datetime.utcnow()).timestamp() * 1000)

        for url in endpoints:
            all_rows  = []
            current_ts = start_ts
            success    = True
            while current_ts < end_ts:
                data = safe_get(url, {
                    "symbol":    pair,
                    "period":    "1d",
                    "limit":     500,
                    "startTime": current_ts,
                    "endTime":   min(current_ts + 500 * 86400000, end_ts),
                })
                time.sleep(0.2)
                if not data or not isinstance(data, list) or len(data) == 0:
                    success = False
                    break
                all_rows.extend(data)
                if len(data) < 500:
                    break
                current_ts = int(data[-1]["timestamp"]) + 86400000
            if all_rows:
                break   # got data — no need to try next endpoint

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        df["date"]              = pd.to_datetime(df["timestamp"].astype(int), unit="ms")
        df["open_interest_usd"] = pd.to_numeric(
            df.get("sumOpenInterestValue", df.get("openInterestValue", 0)),
            errors="coerce").fillna(0)
        df["symbol"]            = symbol.upper()
        df = df[["symbol","date","open_interest_usd"]].sort_values("date")
        df["oi_change_pct"]     = df["open_interest_usd"].pct_change() * 100
        df["oi_change_pct"]     = df["oi_change_pct"].round(2).fillna(0)
        print(f"  ✅ OI history {symbol}: {len(df)} rows "
              f"({df['date'].min().date()} → {df['date'].max().date()})")
        return df

    def fetch_funding_rate_historical(self, symbol: str,
                                       from_date: str = "2019-01-01",
                                       to_date:   str = None) -> pd.DataFrame:
        """
        Fetch historical funding rate from Binance.US futures.
        Falls back to Binance.com if needed.
        """
        pair      = f"{symbol.upper()}USDT"
        endpoints = [
            "https://api.binance.us/fapi/v1/fundingRate",
            "https://fapi.binance.com/fapi/v1/fundingRate",
        ]

        all_rows  = []
        start_ts  = int(pd.to_datetime(from_date).timestamp() * 1000)
        end_ts    = int(pd.to_datetime(to_date or datetime.utcnow()).timestamp() * 1000)

        for url in endpoints:
            all_rows   = []
            current_ts = start_ts
            while current_ts < end_ts:
                data = safe_get(url, {
                    "symbol":    pair,
                    "startTime": current_ts,
                    "endTime":   min(current_ts + 1000 * 28800000, end_ts),
                    "limit":     1000,
                })
                time.sleep(0.2)
                if not data or not isinstance(data, list) or len(data) == 0:
                    break
                all_rows.extend(data)
                if len(data) < 1000:
                    break
                current_ts = int(data[-1]["fundingTime"]) + 1
            if all_rows:
                break   # got data — no need to try next endpoint

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        df["date"]         = pd.to_datetime(df["fundingTime"].astype(int), unit="ms").dt.date
        df["funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce").fillna(0)
        df["symbol"]       = symbol.upper()

        daily = (df.groupby(["symbol","date"])["funding_rate"]
                 .mean().reset_index()
                 .rename(columns={"funding_rate":"funding_rate_daily_avg"}))
        daily["date"]                   = pd.to_datetime(daily["date"])
        daily["funding_rate_daily_avg"] = daily["funding_rate_daily_avg"].round(6)
        daily["funding_extreme_long"]   = daily["funding_rate_daily_avg"] > 0.0005
        daily["funding_extreme_short"]  = daily["funding_rate_daily_avg"] < -0.0003
        print(f"  ✅ Funding rate {symbol}: {len(daily)} days "
              f"({daily['date'].min().date()} → {daily['date'].max().date()})")
        return daily.sort_values("date")

    def fetch_leverage_batch_historical(self, symbols: list,
                                         from_date: str = "2019-01-01",
                                         to_date:   str = None) -> dict:
        """
        Fetch open interest + funding rate history for all symbols.
        Returns dict: {symbol: DataFrame(date, open_interest_usd,
                                          oi_change_pct, funding_rate_daily_avg,
                                          funding_extreme_long, funding_extreme_short)}
        Free — Binance Futures public API, no key needed.
        """
        print(f"[DATA] Binance Futures — leverage history for {len(symbols)} coins...")
        result = {}
        for sym in symbols:
            oi_df   = self.fetch_open_interest_historical(sym, from_date, to_date)
            fund_df = self.fetch_funding_rate_historical(sym, from_date, to_date)
            if oi_df.empty and fund_df.empty:
                print(f"  ⚠️  {sym} not on Binance Futures — skipping")
                continue
            if not oi_df.empty and not fund_df.empty:
                merged = oi_df.merge(fund_df[["symbol","date",
                                              "funding_rate_daily_avg",
                                              "funding_extreme_long",
                                              "funding_extreme_short"]],
                                     on=["symbol","date"], how="outer")
            elif not oi_df.empty:
                merged = oi_df
            else:
                merged = fund_df
            result[sym] = merged.sort_values("date")
            time.sleep(0.3)
        print(f"  ✅ Leverage history for {len(result)} coins")
        return result

    def get_leverage_at_date(self, symbol: str, as_of_date,
                              leverage_cache: dict) -> dict:
        """
        Get leverage metrics for a coin at a specific date.
        Used by Module 6 to record leverage at cycle entry and exit.
        Returns dict with OI, funding rate, and extreme flags.
        """
        empty = {
            "open_interest_usd":      0.0,
            "oi_to_mcap_pct":         0.0,
            "funding_rate_30d_avg":   0.0,
            "funding_extreme_long":   False,
            "funding_extreme_short":  False,
            "liq_30d_prior_usd":      0.0,
        }
        if symbol not in leverage_cache:
            return empty
        df     = leverage_cache[symbol]
        target = pd.to_datetime(as_of_date)
        before = df[df["date"] <= target]
        if before.empty:
            return empty
        latest = before.iloc[-1]
        prior_30d = before[before["date"] >= target - timedelta(days=30)]
        fund_avg  = prior_30d["funding_rate_daily_avg"].mean() \
            if "funding_rate_daily_avg" in prior_30d.columns else 0.0
        return {
            "open_interest_usd":     float(latest.get("open_interest_usd", 0)),
            "oi_to_mcap_pct":        0.0,   # populated in run_cycle when mcap available
            "funding_rate_30d_avg":  round(float(fund_avg or 0), 6),
            "funding_extreme_long":  bool(latest.get("funding_extreme_long", False)),
            "funding_extreme_short": bool(latest.get("funding_extreme_short", False)),
            "liq_30d_prior_usd":     0.0,   # Coinglass fills this if key available
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Daily Price Update — keeps master_price_df current
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_daily_prices(self, symbols: list,
                            existing_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Fetch today's OHLCV for all coins from CoinGecko Pro.
        Appends to existing master_price_df so Module 2 can track
        the 2028 cycle bottom as it develops daily.

        Used by --daily flag. Replaces today's rows if already present
        (re-runs are safe). Returns updated DataFrame.
        """
        print(f"[DAILY] Fetching today's prices for {len(symbols)} coins...")
        today     = pd.Timestamp.utcnow().normalize()
        new_rows  = []
        failed    = []

        for sym in symbols:
            # Try CoinGecko Pro first — most reliable
            coin_id = None
            if hasattr(self, 'cg_df') and self.cg_df is not None:
                row = self.cg_df[self.cg_df["symbol"].str.upper() == sym.upper()]
                if not row.empty:
                    coin_id = row.iloc[0]["id"]

            if coin_id:
                data = safe_get(
                    f"https://pro-api.coingecko.com/api/v3/coins/{coin_id}",
                    {"localization":"false","tickers":"false",
                     "community_data":"false","developer_data":"false"},
                    headers=cg_pro_headers()
                )
                time.sleep(0.15)
                if data and "market_data" in data:
                    md = data["market_data"]
                    new_rows.append({
                        "symbol":             sym.upper(),
                        "date":               today,
                        "open":               md.get("current_price",{}).get("usd", 0),
                        "high":               md.get("high_24h",{}).get("usd", 0),
                        "low":                md.get("low_24h",{}).get("usd", 0),
                        "close":              md.get("current_price",{}).get("usd", 0),
                        "volume":             md.get("total_volume",{}).get("usd", 0),
                        "marketcap":          md.get("market_cap",{}).get("usd", 0),
                        "circulating_supply": md.get("circulating_supply", None),
                        "asset_type":         "CRYPTO",
                    })
                    continue
            failed.append(sym)

        if not new_rows:
            print(f"  WARNING: no daily prices fetched")
            return existing_df if existing_df is not None else pd.DataFrame()

        new_df = pd.DataFrame(new_rows)
        new_df["date"] = pd.to_datetime(new_df["date"])

        if existing_df is not None and not existing_df.empty:
            # Remove today's rows if already present (safe re-run)
            existing_clean = existing_df[
                ~((existing_df["symbol"].isin(new_df["symbol"])) &
                  (existing_df["date"] == today))
            ]
            result = pd.concat([existing_clean, new_df], ignore_index=True)
            result = result.sort_values(["symbol","date"]).reset_index(drop=True)
        else:
            result = new_df

        print(f"  ✅ Daily update: {len(new_rows)} coins updated, "
              f"{len(failed)} failed")
        if failed:
            print(f"  Failed: {failed[:10]}")
        return result

    def calc_current_drawdown(self, symbol: str,
                               master_price_df: pd.DataFrame,
                               cycle_window_start: str = "2022-07-01") -> float:
        """
        Calculate current bear market drawdown for a coin.
        Used by Module 6 to score coins for the CURRENT cycle.

        Measures from the coin's ATH before cycle_window_start
        down to its most recent price.

        Returns -1.0 if insufficient data.
        """
        coin = master_price_df[
            master_price_df["symbol"] == symbol.upper()
        ].sort_values("date")

        if coin.empty:
            return -1.0

        w_start  = pd.to_datetime(cycle_window_start)
        pre_cycle = coin[coin["date"] < w_start]
        in_cycle  = coin[coin["date"] >= w_start]

        if pre_cycle.empty or in_cycle.empty:
            return -1.0

        pre_ath       = pre_cycle["close"].max()
        current_price = float(in_cycle.iloc[-1]["close"])

        if pre_ath <= 0 or current_price <= 0:
            return -1.0

        drawdown = ((pre_ath - current_price) / pre_ath) * 100
        return round(drawdown, 2)

    def calc_current_momentum(self, symbol: str,
                               master_price_df: pd.DataFrame,
                               days: int = 90) -> float:
        """
        Calculate current 90-day price momentum for a coin.
        Uses the most recent available price date — not today's date.
        This handles the case where the daily update hasn't run yet.
        Returns % change from 90 days before the latest price to the latest price.
        Returns 0.0 if insufficient data.
        """
        coin = master_price_df[
            master_price_df["symbol"] == symbol.upper()
        ].sort_values("date")

        if coin.empty or len(coin) < 2:
            return 0.0

        # Use latest available date — not today
        latest_row  = coin.iloc[-1]
        latest_price = float(latest_row["close"])
        latest_date  = latest_row["date"]

        if latest_price <= 0:
            return 0.0

        ago_date = pd.to_datetime(latest_date) - timedelta(days=days)
        ago_row  = coin[coin["date"] <= ago_date].tail(1)

        if ago_row.empty:
            return 0.0

        ago_price = float(ago_row.iloc[0]["close"])
        if ago_price <= 0:
            return 0.0

        return round(((latest_price - ago_price) / ago_price) * 100, 2)

    def build_module6_input(self, master_price_df: pd.DataFrame,
                             cg_df: pd.DataFrame,
                             lc_hist: dict = None,
                             tvl_cache: dict = None,
                             sant_current: pd.DataFrame = None,
                             liq_current: pd.DataFrame = None,
                             nft_df: pd.DataFrame = None,
                             cycle_window_start: str = "2022-07-01",
                             drawdown_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Assemble the complete input DataFrame for Module 6 scoring.
        Combines live market snapshot with current bear market metrics.

        Columns assembled:
          From CoinGecko Pro (live):
            symbol, name, current_price, market_cap, mc_rank,
            asset_type, exchange_token, inflation_pct
          Calculated from price history:
            drawdown_pct      — current bear market drawdown
            momentum_90d      — current 90-day momentum
          From LunarCrush (current):
            galaxy_score, sentiment_score, social_volume_24h
          From DeFiLlama (current):
            tvl_usd, tvl_7d_change_pct
          From Santiment (current — pending):
            dev_activity_30d, user_activity_30d, whale_tx_30d
          From Coinglass (current — pending):
            liq_24h_usd
          From CryptoSlam:
            nft_volume_30d, nft_active
          Derived:
            cycle_type        — FULL / LAUNCHED for current 2028 cycle

        All missing values filled with 0 or neutral defaults.
        """
        print("[MODULE 6] Building live input DataFrame...")

        # Start with cg_df for live market data (price, MC rank, supply etc.)
        crypto = cg_df[cg_df["asset_type"] == "CRYPTO"].copy()

        # Deduplicate — keep highest market cap per symbol
        if "market_cap" in crypto.columns:
            crypto = crypto.sort_values("market_cap", ascending=False)
        crypto = crypto.drop_duplicates(subset=["symbol"], keep="first")

        print(f"  Total CRYPTO coins: {len(crypto)}")

        # ── Step 1: Current bear market drawdown ─────────────────────────────
        print("  Calculating current drawdowns...")
        crypto["drawdown_pct"] = crypto["symbol"].apply(
            lambda s: self.calc_current_drawdown(s, master_price_df,
                                                  cycle_window_start)
        )
        valid_dd = (crypto["drawdown_pct"] >= 0).sum()
        print(f"  Drawdown populated: {valid_dd}/{len(crypto)} coins")

        # ── Step 2: Current 90-day momentum ──────────────────────────────────
        print("  Calculating 90-day momentum...")
        # Use master_price_df latest date as reference point
        latest_date = master_price_df["date"].max()
        print(f"  Latest price date: {latest_date.date()}")
        crypto["momentum_90d"] = crypto["symbol"].apply(
            lambda s: self.calc_current_momentum(s, master_price_df, days=90)
        )
        valid_mom = (crypto["momentum_90d"] != 0).sum()
        print(f"  Momentum populated: {valid_mom}/{len(crypto)} coins")

        # ── Step 3: Current LunarCrush sentiment ────────────────────────────
        if lc_hist:
            print("  Adding LunarCrush current sentiment...")
            lc_rows = []
            for sym, df in lc_hist.items():
                if not df.empty:
                    latest = df.iloc[-1]
                    lc_rows.append({
                        "symbol":           sym.upper(),
                        "galaxy_score":     latest.get("galaxy_score", 0),
                        "sentiment_score":  latest.get("sentiment", 0),
                        "social_volume_24h":latest.get("social_volume", 0),
                    })
            if lc_rows:
                lc_current = pd.DataFrame(lc_rows)
                crypto = crypto.merge(lc_current, on="symbol", how="left")
        else:
            lc_snap = self.fetch_lunarcrush_current(crypto["symbol"].tolist())
            if not lc_snap.empty:
                crypto = crypto.merge(lc_snap, on="symbol", how="left",
                                      suffixes=("","_lc"))

        # ── Step 4: Current TVL ──────────────────────────────────────────────
        if tvl_cache:
            tvl_rows = []
            for sym, df in tvl_cache.items():
                if not df.empty:
                    latest = df.iloc[-1]
                    tvl_rows.append({
                        "symbol":            sym.upper(),
                        "tvl_usd":           latest.get("tvl_usd", 0),
                    })
            if tvl_rows:
                tvl_snap = pd.DataFrame(tvl_rows)
                crypto = crypto.merge(tvl_snap, on="symbol", how="left",
                                      suffixes=("","_tvl"))
        else:
            tvl_snap = self.fetch_tvl_current()
            if not tvl_snap.empty:
                crypto = crypto.merge(
                    tvl_snap[["symbol","tvl_usd","tvl_7d_change_pct"]],
                    on="symbol", how="left", suffixes=("","_tvl"))

        # ── Step 5: Santiment current (pending) ──────────────────────────────
        if sant_current is not None and not sant_current.empty:
            crypto = crypto.merge(sant_current, on="symbol", how="left",
                                  suffixes=("","_sant"))

        # ── Step 6: Coinglass liquidations + OI + funding (current) ─────────────
        if liq_current is not None and not liq_current.empty:
            cg_cols = [c for c in ["symbol","liq_24h_usd","long_liq_pct",
                                    "short_liq_pct","oi_usd","funding_rate_avg"]
                       if c in liq_current.columns]
            crypto = crypto.merge(liq_current[cg_cols], on="symbol",
                                  how="left", suffixes=("","_cg"))
        else:
            print("  Fetching Coinglass current data...")
            liq_live = self.fetch_coinglass_current()
            if not liq_live.empty:
                cg_cols = [c for c in ["symbol","liq_24h_usd","long_liq_pct",
                                        "short_liq_pct","oi_usd","funding_rate_avg"]
                           if c in liq_live.columns]
                crypto = crypto.merge(liq_live[cg_cols], on="symbol",
                                      how="left", suffixes=("","_cg"))

        # ── Step 7: NFT activity ─────────────────────────────────────────────
        if nft_df is not None and not nft_df.empty:
            crypto = crypto.merge(
                nft_df[["symbol","nft_volume_30d","nft_active"]],
                on="symbol", how="left", suffixes=("","_nft"))

        # ── Step 8: cycle_type — FULL or LAUNCHED for current 2028 cycle ─────
        # LAUNCHED = coin launched after confirmed 2028 cycle bottom
        # For now use window start as proxy — will update when bottom confirmed
        w_start = pd.to_datetime(cycle_window_start)
        def get_cycle_type(sym):
            coin = master_price_df[master_price_df["symbol"] == sym.upper()]
            if coin.empty:
                return "FULL"
            first_date = coin["date"].min()
            return "LAUNCHED" if first_date > w_start else "FULL"

        crypto["cycle_type"] = crypto["symbol"].apply(get_cycle_type)
        launched_count = (crypto["cycle_type"] == "LAUNCHED").sum()
        print(f"  Cycle types: FULL={len(crypto)-launched_count}, "
              f"LAUNCHED={launched_count}")

        # ── Step 9: Fill all missing values with safe defaults ────────────────
        fill_zeros = ["dev_activity_30d","user_activity_30d","whale_tx_30d",
                      "tvl_usd","tvl_7d_change_pct","liq_24h_usd",
                      "long_liq_pct","short_liq_pct","oi_usd","funding_rate_avg",
                      "galaxy_score","sentiment_score","social_volume_24h",
                      "nft_volume_30d"]
        for col in fill_zeros:
            if col not in crypto.columns:
                crypto[col] = 0
            crypto[col] = crypto[col].fillna(0)

        if "nft_active" not in crypto.columns:
            crypto["nft_active"] = False
        crypto["nft_active"] = crypto["nft_active"].fillna(False)

        # CRITICAL: exchange_token must be boolean — never NaN
        # NaN coins are NOT in cg_df's top 101 but are still CRYPTO coins
        # They are not exchange tokens — default to False
        if "exchange_token" not in crypto.columns:
            crypto["exchange_token"] = False
        crypto["exchange_token"] = crypto["exchange_token"].fillna(False).astype(bool)

        # Remove duplicate columns from merges
        crypto = crypto.loc[:, ~crypto.columns.duplicated()]
        # Remove duplicate rows — one per symbol
        crypto = crypto.drop_duplicates(subset=["symbol"], keep="first")

        print(f"  ✅ Module 6 input ready: {len(crypto)} CRYPTO coins")
        print(f"     drawdown populated:   "
              f"{(crypto['drawdown_pct']>=0).sum()}")
        print(f"     momentum populated:   "
              f"{(crypto['momentum_90d']!=0).sum()}")
        print(f"     galaxy_score:         "
              f"{(crypto['galaxy_score']>0).sum()}")
        print(f"     tvl_usd:              "
              f"{(crypto['tvl_usd']>0).sum()}")
        print(f"     dev_activity:         "
              f"{(crypto['dev_activity_30d']>0).sum()} "
              f"(⏳ pending Santiment)")
        print(f"     liq_24h_usd:          "
              f"{(crypto['liq_24h_usd']>0).sum()} "
              f"(⏳ pending Coinglass)")

        return crypto
    #   /v2/historicalChainTvl/{chain} — for L1 blockchain coins (ETH, SOL etc.)
    #   /protocol/{slug}               — for DeFi protocol tokens (UNI, AAVE etc.)
    # ─────────────────────────────────────────────────────────────────────────

    # L1 chains — use /v2/historicalChainTvl/{chain}
    DEFILLAMA_CHAIN_MAP = {
        "ETH":"Ethereum","BNB":"BSC","SOL":"Solana","ADA":"Cardano",
        "AVAX":"Avalanche","DOT":"Polkadot","MATIC":"Polygon","ATOM":"Cosmos",
        "NEAR":"Near","FTM":"Fantom","ARB":"Arbitrum","OP":"Optimism",
        "APT":"Aptos","SUI":"Sui","INJ":"Injective","SEI":"Sei",
        "TRX":"Tron","ALGO":"Algorand","ONE":"Harmony","KAVA":"Kava",
        "CRO":"Cronos","CELO":"Celo","XTZ":"Tezos","ETC":"EthereumClassic",
        "HBAR":"Hedera","ICP":"ICP","TON":"Ton","XDC":"XDC",
        "VET":"VeChain","FLR":"Flare","MNT":"Mantle","POL":"Polygon",
    }

    # DeFi protocols — use /protocol/{slug}
    DEFILLAMA_PROTOCOL_MAP = {
        "LINK":"chainlink","UNI":"uniswap","AAVE":"aave","MKR":"maker",
        "CRV":"curve-dex","COMP":"compound-finance","SNX":"synthetix",
        "JUP":"jupiter","ONDO":"ondo-finance","ENA":"ethena",
        "MORPHO":"morpho","RENDER":"render-network",
    }

    def fetch_tvl_historical(self, symbol: str) -> pd.DataFrame:
        """
        Fetch full historical TVL from DeFiLlama.
        Uses chain endpoint for L1s, protocol endpoint for DeFi tokens.
        """
        sym = symbol.upper()

        # Try chain endpoint first
        if sym in self.DEFILLAMA_CHAIN_MAP:
            chain = self.DEFILLAMA_CHAIN_MAP[sym]
            data  = safe_get(f"https://api.llama.fi/v2/historicalChainTvl/{chain}")
            if data and isinstance(data, list) and len(data) > 0:
                df = pd.DataFrame(data)
                if "date" in df.columns and "tvl" in df.columns:
                    df["date"]    = pd.to_datetime(df["date"], unit="s")
                    df["tvl_usd"] = pd.to_numeric(df["tvl"], errors="coerce").fillna(0)
                    df["symbol"]  = sym
                    return df[["symbol","date","tvl_usd"]].sort_values("date")

        # Try protocol endpoint
        if sym in self.DEFILLAMA_PROTOCOL_MAP:
            slug = self.DEFILLAMA_PROTOCOL_MAP[sym]
            data = safe_get(f"https://api.llama.fi/protocol/{slug}")
            if data and "tvl" in data and data["tvl"]:
                rows = data["tvl"]
                df   = pd.DataFrame(rows)
                df.columns = ["timestamp","tvl_usd"]
                df["date"]    = pd.to_datetime(df["timestamp"], unit="s")
                df["tvl_usd"] = pd.to_numeric(df["tvl_usd"], errors="coerce").fillna(0)
                df["symbol"]  = sym
                return df[["symbol","date","tvl_usd"]].sort_values("date")

        return pd.DataFrame()

    def fetch_tvl_at_date(self, symbol: str, as_of_date) -> float:
        """Get TVL closest to as_of_date."""
        df = self.fetch_tvl_historical(symbol)
        if df.empty: return 0.0
        before = df[df["date"] <= pd.to_datetime(as_of_date)]
        return float(before.iloc[-1]["tvl_usd"]) if not before.empty else 0.0

    def fetch_tvl_batch_historical(self, symbols: list) -> dict:
        """
        Fetch TVL history for tracked symbols only.
        Silently skips coins not tracked by DeFiLlama.
        """
        print(f"[DATA] DeFiLlama TVL history...")
        tracked  = set(self.DEFILLAMA_CHAIN_MAP.keys()) | set(self.DEFILLAMA_PROTOCOL_MAP.keys())
        to_fetch = [s for s in symbols if s.upper() in tracked]
        skipped  = [s for s in symbols if s.upper() not in tracked]
        print(f"  Tracked: {len(to_fetch)} coins | Not tracked: {len(skipped)} coins")
        result = {}
        for sym in to_fetch:
            df = self.fetch_tvl_historical(sym)
            if not df.empty:
                result[sym] = df
                print(f"  ✅ {sym:>8}: {len(df)} rows "
                      f"({df['date'].min().date()} → {df['date'].max().date()})")
            else:
                print(f"  ⚠️  {sym}: no TVL data found")
            time.sleep(0.4)
        print(f"\n  ✅ TVL history for {len(result)} coins")
        self.tvl_cache = result
        return result

    def fetch_tvl_current(self) -> pd.DataFrame:
        """Fetch current TVL snapshot — combines protocols + chains."""
        print("[DATA] Fetching current TVL from DeFiLlama...")
        result = {}
        # Protocols
        proto_data = safe_get("https://api.llama.fi/protocols")
        if proto_data:
            for p in proto_data:
                sym = str(p.get("symbol","")).upper()
                if sym:
                    result[sym] = {"symbol":sym,"tvl_usd":p.get("tvl",0),
                                   "tvl_1d_change_pct":p.get("change_1d",0),
                                   "tvl_7d_change_pct":p.get("change_7d",0)}
        # Chains
        chain_data = safe_get("https://api.llama.fi/v2/chains")
        chain_sym  = {v:k for k,v in self.DEFILLAMA_CHAIN_MAP.items()}
        if chain_data:
            for c in chain_data:
                sym = chain_sym.get(c.get("name",""))
                if sym:
                    result[sym] = {"symbol":sym,"tvl_usd":c.get("tvl",0),
                                   "tvl_1d_change_pct":c.get("change_1d",0),
                                   "tvl_7d_change_pct":c.get("change_7d",0)}
        self.tvl_df = pd.DataFrame(list(result.values()))
        print(f"  Got TVL for {len(self.tvl_df)} protocols/chains.")
        return self.tvl_df

    # ─────────────────────────────────────────────────────────────────────────
    # DeveloperReport — full-time + total dev counts (scraped)
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_developerreport(self) -> pd.DataFrame:
        """
        Scrape developer counts from DeveloperReport.com.
        Returns DataFrame with symbol, fulltime_devs, total_devs, yoy_dev_growth.
        Falls back gracefully if scraping fails or BS4 not installed.
        Known rankings as of 2024 are used as fallback.
        """
        print("[DATA] Fetching DeveloperReport data...")

        # ── Fallback hardcoded data (2024 DeveloperReport rankings) ──────────
        DEVREPORT_FALLBACK = {
            "ETH":  {"fulltime_devs":2392,"total_devs":7864,"yoy_dev_growth":5.0},
            "DOT":  {"fulltime_devs":792, "total_devs":2107,"yoy_dev_growth":-8.0},
            "MATIC":{"fulltime_devs":790, "total_devs":2800,"yoy_dev_growth":2.0},
            "SOL":  {"fulltime_devs":671, "total_devs":2100,"yoy_dev_growth":22.0},
            "ARB":  {"fulltime_devs":592, "total_devs":1800,"yoy_dev_growth":35.0},
            "BNB":  {"fulltime_devs":498, "total_devs":1200,"yoy_dev_growth":-5.0},
            "AVAX": {"fulltime_devs":401, "total_devs":1100,"yoy_dev_growth":8.0},
            "NEAR": {"fulltime_devs":380, "total_devs":950, "yoy_dev_growth":12.0},
            "ADA":  {"fulltime_devs":360, "total_devs":900, "yoy_dev_growth":-3.0},
            "ATOM": {"fulltime_devs":320, "total_devs":850, "yoy_dev_growth":5.0},
            "OP":   {"fulltime_devs":310, "total_devs":820, "yoy_dev_growth":40.0},
            "ICP":  {"fulltime_devs":300, "total_devs":780, "yoy_dev_growth":10.0},
            "APT":  {"fulltime_devs":280, "total_devs":720, "yoy_dev_growth":50.0},
            "SUI":  {"fulltime_devs":260, "total_devs":680, "yoy_dev_growth":65.0},
            "ALGO": {"fulltime_devs":245, "total_devs":640, "yoy_dev_growth":-12.0},
            "FTM":  {"fulltime_devs":180, "total_devs":480, "yoy_dev_growth":-8.0},
            "TRX":  {"fulltime_devs":16,  "total_devs":60,  "yoy_dev_growth":-60.0},
        }

        if not BS4_AVAILABLE:
            print("  Using fallback DeveloperReport data (install beautifulsoup4 for live scraping)")
            rows = [{"symbol":k,"fulltime_devs":v["fulltime_devs"],
                     "total_devs":v["total_devs"],"yoy_dev_growth":v["yoy_dev_growth"]}
                    for k,v in DEVREPORT_FALLBACK.items()]
            self.devreport_df = pd.DataFrame(rows)
            return self.devreport_df

        # ── Live scraping attempt ─────────────────────────────────────────────
        try:
            headers = {"User-Agent":"Mozilla/5.0 (compatible; research-bot/1.0)"}
            resp = requests.get(DEVELOPERREPORT_URL, headers=headers, timeout=20)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            rows = []
            # Parse tables — DeveloperReport uses table format for rankings
            tables = soup.find_all("table")
            for table in tables:
                for tr in table.find_all("tr")[1:]:
                    cells = [td.get_text(strip=True) for td in tr.find_all("td")]
                    if len(cells) >= 3:
                        sym   = cells[0].upper().replace(" ","")
                        ft    = int("".join(filter(str.isdigit, cells[1])) or 0)
                        total = int("".join(filter(str.isdigit, cells[2])) or 0)
                        yoy   = float("".join(c for c in cells[3] if c.isdigit() or c in ".-") or 0) if len(cells) > 3 else 0.0
                        if sym and ft > 0:
                            rows.append({"symbol":sym,"fulltime_devs":ft,"total_devs":total,"yoy_dev_growth":yoy})
            if rows:
                self.devreport_df = pd.DataFrame(rows).drop_duplicates("symbol")
                print(f"  ✅ DeveloperReport: {len(self.devreport_df)} ecosystems scraped")
                return self.devreport_df
        except Exception as e:
            print(f"  WARNING: DeveloperReport scraping failed — {e}. Using fallback data.")

        rows = [{"symbol":k,"fulltime_devs":v["fulltime_devs"],
                 "total_devs":v["total_devs"],"yoy_dev_growth":v["yoy_dev_growth"]}
                for k,v in DEVREPORT_FALLBACK.items()]
        self.devreport_df = pd.DataFrame(rows)
        print(f"  Using fallback DeveloperReport data ({len(self.devreport_df)} ecosystems)")
        return self.devreport_df

    # ─────────────────────────────────────────────────────────────────────────
    # CryptoSlam — NFT volume by chain (current snapshot, free API)
    # ─────────────────────────────────────────────────────────────────────────
    def fetch_cryptoslam_nft(self) -> pd.DataFrame:
        """
        Fetch 30-day NFT volume by chain from CryptoSlam free API.
        Returns DataFrame with symbol, nft_volume_30d, nft_active flag.
        """
        print("[DATA] Fetching NFT volume from CryptoSlam...")
        data = safe_get(CRYPTOSLAM_API_URL, {"currency":"USD","days":30})
        if not data:
            print("  WARNING: CryptoSlam API failed — NFT data unavailable.")
            return pd.DataFrame(columns=["symbol","nft_volume_30d","nft_active"])

        # CryptoSlam chain → ticker mapping
        CHAIN_MAP = {
            "ethereum":"ETH","solana":"SOL","bitcoin":"BTC","polygon":"MATIC",
            "flow":"FLOW","cardano":"ADA","avalanche":"AVAX","tezos":"XTZ",
            "binancesmartchain":"BNB","arbitrum":"ARB","immutablex":"IMX",
            "aptos":"APT","sui":"SUI","near":"NEAR","wax":"WAX",
        }
        rows = []
        chains = data if isinstance(data, list) else data.get("data",[])
        for chain in chains:
            name   = str(chain.get("name","")).lower().replace(" ","").replace("-","")
            volume = chain.get("volume", chain.get("total_volume", 0)) or 0
            sym    = CHAIN_MAP.get(name, name.upper()[:6])
            rows.append({"symbol":sym,"nft_volume_30d":float(volume),
                          "nft_active": volume > 1_000_000})

        self.nft_df = pd.DataFrame(rows)
        print(f"  ✅ CryptoSlam: {len(self.nft_df)} chains, "
              f"{self.nft_df['nft_active'].sum()} with >$1M volume")
        return self.nft_df


# =============================================================================
# MODULE 2 — CYCLE DISCOVERY (unchanged from free version)
# =============================================================================

class CycleDiscovery:
    """
    Finds each coin's true cycle bottom and top within broad search windows.
    Derives confirmed cycle boundaries from actual coin data — not hardcoded dates.

    Three-tier classification per coin per cycle:
      FULL     = data before window_start (full bear + full bull)
      PARTIAL  = launched after window_start but before confirmed_bottom
      LAUNCHED = launched after confirmed_bottom (bull ride only)

    STABLECOIN / TOKENIZED_FUND / COMMODITY excluded entirely.
    confirmed_end captures ALL categories' tops — covers alt season moves.
    """

    def __init__(self, price_df: pd.DataFrame):
        self.df = price_df
        if "asset_type" in price_df.columns:
            self.asset_map = (price_df.drop_duplicates("symbol")
                              .set_index("symbol")["asset_type"].to_dict())
        else:
            self.asset_map = {}

    def classify_coin_cycle(self, symbol: str, window_start: str,
                             window_end: str, confirmed_bottom: str = None) -> dict:
        """
        Three-tier classification + low/high price discovery.
        High = highest close in window.
        Low  = lowest close BEFORE high_date (guarantees low precedes high).
        Requires 30+ rows and 5%+ move.
        Non-CRYPTO coins return None immediately.
        """
        coin = self.df[self.df["symbol"] == symbol.upper()].sort_values("date")
        if coin.empty: return None

        asset_type = self.asset_map.get(symbol.upper(), "CRYPTO")
        if asset_type != "CRYPTO": return None

        w_start = pd.to_datetime(window_start)
        w_end   = pd.to_datetime(window_end)

        pre_window = coin[coin["date"] < w_start]
        if not pre_window.empty:
            cycle_type = "FULL"
        elif confirmed_bottom is not None:
            c_bottom   = pd.to_datetime(confirmed_bottom)
            pre_bottom = coin[coin["date"] < c_bottom]
            cycle_type = "PARTIAL" if not pre_bottom.empty else "LAUNCHED"
        else:
            cycle_type = "PARTIAL"

        window = coin[(coin["date"] >= w_start) & (coin["date"] <= w_end)]
        if window.empty or len(window) < 30: return None

        high_idx   = window["close"].idxmax()
        high_price = float(window.loc[high_idx, "close"])
        high_date  = window.loc[high_idx, "date"]
        if high_price <= 0: return None

        pre_high  = window[window["date"] <= high_date]
        if pre_high.empty: return None
        low_idx   = pre_high["close"].idxmin()
        low_price = float(pre_high.loc[low_idx, "close"])
        low_date  = pre_high.loc[low_idx, "date"]
        if low_price <= 0: return None
        if high_price <= low_price * 1.05: return None

        return {
            "symbol":     symbol,
            "asset_type": asset_type,
            "cycle_type": cycle_type,
            "low_date":   low_date.date(),
            "low_price":  round(low_price, 8),
            "high_date":  high_date.date(),
            "high_price": round(high_price, 8),
            "return_pct": round(((high_price - low_price) / low_price) * 100, 2),
        }

    def run(self, search_cycles: list) -> tuple:
        """
        Two-pass discovery.
        Pass 1: FULL coins → confirmed_start.
        Pass 2: Reclassify PARTIAL/LAUNCHED with confirmed_bottom.
                confirmed_end = latest high across ALL categories.
        """
        print_section("MODULE 2 — CYCLE DISCOVERY")
        symbols, all_rows, confirmed = self.df["symbol"].unique(), [], []

        for window_start, window_end, label in search_cycles:
            print(f"\n  Discovering: {label} ({window_start} → {window_end})")

            pass1_rows = []
            for sym in symbols:
                result = self.classify_coin_cycle(sym, window_start, window_end)
                if result is not None:
                    result["cycle"] = label
                    pass1_rows.append(result)

            if not pass1_rows:
                print(f"  WARNING: no coins for {label} — skipping.")
                continue

            pass1_df   = pd.DataFrame(pass1_rows)
            full_coins = pass1_df[pass1_df["cycle_type"] == "FULL"]
            if full_coins.empty:
                full_coins = pass1_df

            confirmed_start = pd.to_datetime(full_coins["low_date"]).min().date()

            pass2_rows = []
            for sym in symbols:
                result = self.classify_coin_cycle(sym, window_start, window_end,
                                                   confirmed_bottom=str(confirmed_start))
                if result is not None:
                    result["cycle"] = label
                    pass2_rows.append(result)

            if not pass2_rows: continue

            pass2_df     = pd.DataFrame(pass2_rows)
            full_c       = pass2_df[pass2_df["cycle_type"] == "FULL"]
            partial_c    = pass2_df[pass2_df["cycle_type"] == "PARTIAL"]
            launched_c   = pass2_df[pass2_df["cycle_type"] == "LAUNCHED"]
            confirmed_end = pd.to_datetime(pass2_df["high_date"]).max().date()

            print(f"  FULL:{len(full_c)}  PARTIAL:{len(partial_c)}  LAUNCHED:{len(launched_c)}")
            print(f"  Confirmed: {confirmed_start} → {confirmed_end}")
            for grp, name in [(full_c,"FULL"),(partial_c,"PARTIAL"),(launched_c,"LAUNCHED")]:
                if not grp.empty:
                    print(f"  {name:<10} coins:{len(grp):>3}  "
                          f"avg:{grp['return_pct'].mean():>8.1f}%  "
                          f"median:{grp['return_pct'].median():>8.1f}%  "
                          f"best:{grp.loc[grp['return_pct'].idxmax(),'symbol']}({grp['return_pct'].max():.0f}%)")

            confirmed.append((str(confirmed_start), str(confirmed_end), label))
            all_rows.extend(pass2_rows)

        discovery_df = pd.DataFrame(all_rows) if all_rows else pd.DataFrame()
        if not discovery_df.empty:
            col_order = ["cycle","symbol","asset_type","cycle_type",
                         "low_date","low_price","high_date","high_price","return_pct"]
            discovery_df = discovery_df[[c for c in col_order if c in discovery_df.columns]]
            discovery_df = discovery_df.sort_values(
                ["cycle","cycle_type","return_pct"], ascending=[True,True,False])
            discovery_df.to_csv("m2_cycle_discovery.csv", index=False)
            print(f"\n  ✅ Saved m2_cycle_discovery.csv ({len(discovery_df):,} rows)")

        return discovery_df, confirmed


# =============================================================================
# MODULE 4 — THRESHOLD RESEARCH (PRO ONLY)
# =============================================================================

class ThresholdResearch:
    """
    Tests every metric systematically across all historical cycles.
    Three techniques determine which metrics and thresholds actually predict
    ATH probability and outperformance — replacing BCB's hand-picked cutoffs.

    Technique 1 — Threshold Sensitivity Sweep
        Tests every possible cutoff value for each metric.
        Measures avg return, median return, ATH hit rate, risk-adj return.
        Outputs curve showing where the knee of performance occurs.

    Technique 2 — Metric Correlation Study
        Ranks metrics by Pearson correlation with return_pct and hit_new_ath.
        Used to set Module 6 weights — highest correlation = highest weight.

    Technique 3 — Cross-Cycle Stability Check
        Tests whether each optimal threshold held across multiple cycles.
        High stability (3-4 cycles) = reliable signal.
        Low stability (1 cycle) = likely noise.

    Portfolio Simulation
        Simulates BCB's exact formula + 6 comparison portfolios.
        Monte Carlo random baseline (1000 runs) as statistical floor.

    Outputs optimal thresholds → auto-updates THRESHOLD_OVERRIDES in CONFIG.
    Also saves PNG charts for every sweep curve.
    """

    def __init__(self, backtest_results: pd.DataFrame,
                 devreport_df: pd.DataFrame = None,
                 nft_df: pd.DataFrame = None):
        self.results     = backtest_results
        self.devreport   = devreport_df if devreport_df is not None else pd.DataFrame()
        self.nft         = nft_df if nft_df is not None else pd.DataFrame()
        self.optimal     = {}   # filled by run() — {threshold_key: optimal_value}

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _research_df(self, cycle_types: list = None) -> pd.DataFrame:
        """
        Return filtered DataFrame for threshold research.
        - Always excludes 2028 Cycle (incomplete — lows still being drawn out)
        - Defaults to FULL coins only (BCB's thresholds derived from full cycle coins)
        - cycle_types param allows including LAUNCHED for supplementary analysis
        """
        if cycle_types is None:
            cycle_types = ["FULL"]

        df = self.results.copy()

        # Exclude incomplete cycles from threshold research
        df = df[df["cycle"].isin(RESEARCH_CYCLES)]

        # Filter by cycle type
        if "cycle_type" in df.columns:
            df = df[df["cycle_type"].isin(cycle_types)]

        if df.empty:
            print(f"  WARNING: no data after filtering to {cycle_types} "
                  f"in {RESEARCH_CYCLES}")
        return df

    def _full_only(self) -> pd.DataFrame:
        """Convenience wrapper — FULL coins in completed research cycles only."""
        return self._research_df(cycle_types=["FULL"])

    def _group_stats(self, df: pd.DataFrame) -> dict:
        """Compute standard performance stats for a group."""
        rets = df["return_pct"].dropna()
        if rets.empty:
            return {"coin_count":0,"avg_return":0,"median_return":0,
                    "pct_hit_ath":0,"risk_adj_return":0}
        sharpe = (rets.mean() / rets.std()) if rets.std() > 0 else 0
        return {
            "coin_count":      len(df),
            "avg_return":      round(rets.mean(), 2),
            "median_return":   round(rets.median(), 2),
            "pct_hit_ath":     round(df["hit_new_ath"].mean() * 100, 2)
                               if "hit_new_ath" in df.columns else 0,
            "risk_adj_return": round(sharpe, 4),
        }

    @staticmethod
    def _iqr_split(df: pd.DataFrame,
                   ret_col: str = "return_pct") -> tuple:
        """
        Split a portfolio into core and outlier sub-portfolios using IQR method.
        Outlier threshold = Q3 + 1.5 * IQR (standard Tukey fence).

        Returns:
            core_df       — coins below the outlier threshold
            outlier_df    — coins above the outlier threshold
            threshold     — the outlier cutoff value
            q1, q2, q3    — quartile values
            iqr           — interquartile range
        """
        rets = df[ret_col].dropna()
        if len(rets) < 4:
            return df, pd.DataFrame(), np.inf, \
                   rets.min(), rets.median(), rets.max(), 0.0

        q1  = float(rets.quantile(0.25))
        q2  = float(rets.quantile(0.50))
        q3  = float(rets.quantile(0.75))
        iqr = q3 - q1
        threshold = q3 + 1.5 * iqr

        outliers  = df[df[ret_col] > threshold].copy()
        core      = df[df[ret_col] <= threshold].copy()
        return core, outliers, round(threshold, 2), \
               round(q1, 2), round(q2, 2), round(q3, 2), round(iqr, 2)

    def _iqr_stats(self, df: pd.DataFrame,
                   ret_col: str = "return_pct") -> dict:
        """
        Full IQR statistics for a portfolio including three sub-portfolios.
        Returns dict with full/core/outlier stats plus distribution metrics.
        """
        if df.empty or ret_col not in df.columns:
            return {}

        core, outliers, threshold, q1, q2, q3, iqr = \
            self._iqr_split(df, ret_col)

        rets = df[ret_col].dropna()

        def sub_stats(sub):
            if sub.empty: return {}
            r = sub[ret_col].dropna()
            return {
                "n":           len(sub),
                "avg":         round(r.mean(), 2),
                "median":      round(r.median(), 2),
                "q1":          round(r.quantile(0.25), 2),
                "q3":          round(r.quantile(0.75), 2),
                "min":         round(r.min(), 2),
                "max":         round(r.max(), 2),
                "ath_rate":    round(sub["hit_new_ath"].mean()*100, 2)
                               if "hit_new_ath" in sub else 0,
                "coins":       "|".join(sub["symbol"].tolist())
                               if "symbol" in sub else "",
            }

        return {
            "full":            sub_stats(df),
            "core":            sub_stats(core),
            "outliers":        sub_stats(outliers),
            "outlier_threshold": threshold,
            "q1": q1, "q2": q2, "q3": q3, "iqr": iqr,
            "n_outliers":      len(outliers),
            "outlier_pct":     round(len(outliers)/len(df)*100, 1) if len(df) > 0 else 0,
            "outlier_contribution_pct": round(
                (sub_stats(df).get("avg",0) - sub_stats(core).get("avg",0))
                / sub_stats(df).get("avg",1) * 100, 1)
                if sub_stats(df).get("avg",0) > 0 else 0,
        }

    def iqr_distribution_analysis(self) -> pd.DataFrame:
        """
        Full IQR distribution analysis across all strategies and all cycles.
        Produces:
          - Distribution stats (Q1/Q2/Q3/IQR/outlier threshold) per strategy/cycle
          - Three-portfolio breakdown: Full / Core / Outliers
          - Box-and-whisker PNG charts per cycle
          - Cross-cycle summary showing realistic vs outlier returns
          - Per-coin outlier flag saved to m4_iqr_coins.csv

        This is the honest version of portfolio_simulation — it shows
        what a diversified investor realistically earns (core) vs what
        a lucky investor who happened to hold outliers earns (full avg).
        """
        print_section("MODULE 4 — IQR DISTRIBUTION ANALYSIS")
        print("  Splitting every strategy into Core / Outliers using Tukey fence")
        print("  Outlier threshold = Q3 + 1.5 × IQR per strategy per cycle\n")

        df   = self._full_only()

        # Global IQR filter — remove extreme returns before analysis
        sym_counts = df["symbol"].value_counts()
        repeated = sym_counts[sym_counts > 1].index.tolist()
        focus_df = df[df["symbol"].isin(repeated)]
        Q1_all = focus_df["return_pct"].quantile(0.25)
        Q3_all = focus_df["return_pct"].quantile(0.75)
        IQR_all = Q3_all - Q1_all
        upper_fence = Q3_all + 1.5 * IQR_all
        before = len(df)
        df = df[df["return_pct"] <= upper_fence].copy()
        print(f"  IQR filter: upper fence = {upper_fence:,.0f}% — "
              f"removed {before - len(df)} extreme rows, {len(df)} remaining\n")

        rows = []
        coin_rows = []

        strategies_def = [
            ("Shallowest Drawdown", lambda g: g.nsmallest(20, "drawdown_pct")),
            ("Top 20 by Market Cap",   lambda g: g.nsmallest(20, "mc_rank")),
            ("All Coins",  lambda g: g),
            ("Multi-Factor Model",         lambda g: self._bcb_formula(g, top_n=20)),
        ]

        for cycle, grp in df.groupby("cycle"):
            if cycle not in RESEARCH_CYCLES:
                continue

            grp = grp.copy()
            print(f"  {cycle} — {len(grp)} FULL coins")
            print(f"  {'Strategy':<28} {'N':>3} {'Full Avg':>10} "
                  f"{'Core Avg':>10} {'Outlier Avg':>12} "
                  f"{'#Out':>5} {'Out%':>6} {'ATH Core':>9}")
            print(f"  {'─'*90}")

            cycle_portfolios = []

            for name, selector in strategies_def:
                port = selector(grp)
                if port is None or port.empty: continue

                stats = self._iqr_stats(port)
                if not stats: continue

                full_avg    = stats["full"].get("avg", 0)
                core_avg    = stats["core"].get("avg", 0)
                out_avg     = stats["outliers"].get("avg", 0) if stats["outliers"] else 0
                n_out       = stats["n_outliers"]
                ath_core    = stats["core"].get("ath_rate", 0)
                threshold   = stats["outlier_threshold"]

                print(f"  {name:<28} {stats['full']['n']:>3} "
                      f"{full_avg:>9,.0f}% "
                      f"{core_avg:>9,.0f}% "
                      f"{out_avg:>11,.0f}% "
                      f"{n_out:>5} "
                      f"{stats['outlier_pct']:>5.0f}% "
                      f"{ath_core:>8.0f}%")

                # Save row per portfolio type
                for port_type, s in [("Full", stats["full"]),
                                      ("Core", stats["core"]),
                                      ("Outliers", stats["outliers"])]:
                    if not s: continue
                    rows.append({
                        "cycle":              cycle,
                        "strategy":           name,
                        "portfolio_type":     port_type,
                        "n":                  s.get("n", 0),
                        "avg_return":         s.get("avg", 0),
                        "median_return":      s.get("median", 0),
                        "q1_return":          s.get("q1", 0),
                        "q3_return":          s.get("q3", 0),
                        "ath_rate":           s.get("ath_rate", 0),
                        "outlier_threshold":  threshold,
                        "n_outliers":         stats["n_outliers"],
                        "outlier_pct":        stats["outlier_pct"],
                        "outlier_contribution_pct": stats["outlier_contribution_pct"],
                        "coins":              s.get("coins", ""),
                    })

                # Flag each coin as core vs outlier
                port_tagged = port.copy()
                port_tagged["strategy"]       = name
                port_tagged["cycle_group"]    = cycle
                port_tagged["is_outlier"]     = port_tagged["return_pct"] > threshold
                port_tagged["outlier_threshold"] = threshold
                port_tagged["portfolio_type"] = port_tagged["is_outlier"].map(
                    {True: "OUTLIER", False: "CORE"})
                save_cols = ["symbol","cycle_group","strategy",
                             "return_pct","drawdown_pct","hit_new_ath",
                             "is_outlier","portfolio_type",
                             "outlier_threshold"]
                if "exchange_token" in port_tagged.columns:
                    save_cols.append("exchange_token")
                coin_rows.append(port_tagged[save_cols])
                cycle_portfolios.append((name, port, threshold))

            # Box-and-whisker chart for this cycle
            self._save_iqr_chart(cycle_portfolios, cycle)
            print()

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        coins_df  = pd.concat(coin_rows, ignore_index=True) \
                    if coin_rows else pd.DataFrame()

        if not coins_df.empty:
            # Add exchange_token flag if not already present
            if "exchange_token" not in coins_df.columns:
                EXCHANGE_TOKENS = {"BNB","LEO","OKB","KCS","HTX","WBT","BGB",
                                   "FTN","NEXO","MX","GT","CRO","BIT","OKX",
                                   "RAY","INJ"}
                coins_df["exchange_token"] = coins_df["symbol"].isin(EXCHANGE_TOKENS)

            # Remove exchange tokens from results
            exch_removed = coins_df["exchange_token"].sum() if "exchange_token" in coins_df.columns else 0
            coins_df = coins_df[~coins_df["exchange_token"].fillna(False)].copy()
            print(f"  Removed {exch_removed} exchange token rows from coin results")

            # Build strategies_combined — one row per coin per cycle
            # with all strategies that selected it combined into one column
            grouped = (coins_df.groupby(["symbol", "cycle_group"])
                       .agg({
                           "strategy":           lambda x: "|".join(sorted(set(x))),
                           "return_pct":         "first",
                           "drawdown_pct":       "first",
                           "hit_new_ath":        "first",
                           "is_outlier":         "any",
                           "portfolio_type":     lambda x: "OUTLIER" if "OUTLIER" in x.values else "CORE",
                           "outlier_threshold":  "min",
                       })
                       .reset_index()
                       .rename(columns={"strategy": "strategies_combined"}))
            grouped["strategy_count"] = grouped["strategies_combined"].str.count("\\|") + 1

            # Save both versions
            coins_df.to_csv("m4_iqr_coins.csv", index=False)
            grouped.to_csv("m4_iqr_coins_combined.csv", index=False)
            print(f"  ✅ Saved m4_iqr_coins.csv ({len(coins_df)} rows — per strategy)")
            print(f"  ✅ Saved m4_iqr_coins_combined.csv ({len(grouped)} rows — deduplicated)")

        if not result_df.empty:
            # Cross-cycle summary
            print(f"\n  {'='*75}")
            print(f"  CROSS-CYCLE SUMMARY — Core vs Full vs Outliers")
            print(f"  {'='*75}")
            for port_type in ["Full", "Core", "Outliers"]:
                subset = result_df[result_df["portfolio_type"] == port_type]
                if subset.empty: continue
                cross = (subset.groupby("strategy")["avg_return"]
                         .mean().sort_values(ascending=False))
                print(f"\n  {port_type} Portfolio (cross-cycle avg):")
                for strat, avg in cross.items():
                    print(f"    {strat:<30} {avg:>10,.0f}%")

            result_df.to_csv("m4_iqr_analysis.csv", index=False)
            print(f"  ✅ Saved m4_iqr_analysis.csv")
            print(f"  ✅ Saved box-and-whisker charts per cycle")

        return result_df, coins_df

    def _save_iqr_chart(self, cycle_portfolios: list, cycle_label: str):
        """
        Save a box-and-whisker chart showing return distribution per strategy.
        Outliers shown as individual scatter points above the whisker.
        """
        try:
            strategies = [name for name, _, _ in cycle_portfolios]
            data       = [port["return_pct"].dropna().values
                          for _, port, _ in cycle_portfolios]
            thresholds = [thresh for _, _, thresh in cycle_portfolios]

            if not data or all(len(d) == 0 for d in data):
                return

            fig, ax = plt.subplots(figsize=(12, 6))

            bp = ax.boxplot(data, labels=strategies, patch_artist=True,
                            showfliers=True,
                            flierprops=dict(marker='o', markerfacecolor='red',
                                           markersize=6, alpha=0.7),
                            medianprops=dict(color='navy', linewidth=2),
                            boxprops=dict(facecolor='lightblue', alpha=0.7))

            ax.set_title(f"{cycle_label} — Return Distribution by Strategy\n"
                         f"(Red dots = statistical outliers via IQR method)",
                         fontsize=13)
            ax.set_ylabel("Return % (log scale)", fontsize=11)
            ax.set_xlabel("Strategy", fontsize=11)
            ax.set_yscale("symlog", linthresh=100)
            ax.grid(True, alpha=0.3, axis='y')
            ax.tick_params(axis='x', rotation=20)

            # Annotate outlier coins
            for i, (name, port, thresh) in enumerate(cycle_portfolios):
                outliers = port[port["return_pct"] > thresh]
                for _, row in outliers.iterrows():
                    ax.annotate(row["symbol"],
                               xy=(i+1, row["return_pct"]),
                               xytext=(5, 2), textcoords="offset points",
                               fontsize=7, color='darkred', alpha=0.8)

            plt.tight_layout()
            fname = f"m4_iqr_boxplot_{cycle_label.replace(' ','_').replace('-','_')}.png"
            plt.savefig(fname, dpi=120, bbox_inches='tight')
            plt.close()
            print(f"  ✅ Saved {fname}")
        except Exception as e:
            print(f"  WARNING: IQR chart failed — {e}")

    def _save_chart(self, x_vals, y_vals, xlabel: str, ylabel: str,
                    title: str, filename: str, vline: float = None):
        """Save a threshold sweep curve as PNG."""
        try:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(x_vals, y_vals, "b-o", markersize=4, linewidth=1.5)
            ax.set_xlabel(xlabel, fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_title(title, fontsize=14)
            ax.grid(True, alpha=0.3)
            if vline is not None:
                ax.axvline(x=vline, color="red", linestyle="--",
                           label=f"Optimal: {vline}")
                ax.legend()
            plt.tight_layout()
            plt.savefig(filename, dpi=120)
            plt.close()
        except Exception as e:
            print(f"  WARNING: chart save failed — {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 1A — Drawdown Threshold Sweep
    # ─────────────────────────────────────────────────────────────────────────
    def sweep_drawdown(self) -> pd.DataFrame:
        """
        Test every integer drawdown cutoff from 50% to 99%.
        For each cutoff: coins with drawdown <= cutoff are the 'shallow bear' group.
        Measures ATH hit rate and average return at each threshold.
        """
        print_section("MODULE 4 — DRAWDOWN THRESHOLD SWEEP")
        df   = self._full_only()
        rows = []

        cutoffs = range(DRAWDOWN_SWEEP_MIN, DRAWDOWN_SWEEP_MAX + 1)
        atht_vals, avg_vals = [], []

        for cycle, grp in df.groupby("cycle"):
            valid = grp[grp["drawdown_pct"].notna()]
            if valid.empty: continue

            for cutoff in cutoffs:
                passes = valid[valid["drawdown_pct"] <= cutoff]
                fails  = valid[valid["drawdown_pct"] > cutoff]
                stats_pass = self._group_stats(passes)
                stats_fail = self._group_stats(fails)
                rows.append({
                    "cycle":             cycle,
                    "drawdown_cutoff":   cutoff,
                    "group":             "passes_filter",
                    **{f"pass_{k}":v for k,v in stats_pass.items()},
                    **{f"fail_{k}":v for k,v in stats_fail.items()},
                })

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if result_df.empty:
            print("  WARNING: no drawdown data available")
            return result_df

        # Find optimal cutoff: maximize ATH hit rate cross-cycle
        summary = (result_df.groupby("drawdown_cutoff")["pass_pct_hit_ath"].mean())
        optimal_cutoff = int(summary.idxmax())
        self.optimal["drawdown_ath_cut"] = optimal_cutoff

        print(f"  Optimal drawdown ATH cutoff: <={optimal_cutoff}%  "
              f"(ATH hit rate: {summary[optimal_cutoff]:.1f}%)")
        print(f"  BCB's cutoff was 91% — data says: {optimal_cutoff}%")

        # Save chart
        self._save_chart(
            list(summary.index), list(summary.values),
            "Drawdown Cutoff (%)", "Avg ATH Hit Rate (%)",
            "Drawdown Threshold vs ATH Hit Rate",
            "m4_threshold_drawdown.png", vline=optimal_cutoff
        )
        result_df.to_csv("m4_threshold_drawdown.csv", index=False)
        print(f"  ✅ Saved m4_threshold_drawdown.csv + m4_threshold_drawdown.png")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 1B — Inflation Threshold Sweep
    # ─────────────────────────────────────────────────────────────────────────
    def sweep_inflation(self) -> pd.DataFrame:
        """
        Test every integer inflation cutoff from 0% to 50%.
        Also finds optimal sweet spot range (best lower+upper bound combo).
        New coins (cycle_type=LAUNCHED) tested separately — exemption analysis.
        """
        print_section("MODULE 4 — INFLATION THRESHOLD SWEEP")
        df    = self._full_only()
        valid = df[df["inflation_pct"] >= 0]

        if valid.empty:
            print("  WARNING: no inflation data — all values are -1.0")
            print("  Inflation sweep requires CoinGecko Pro historical supply data.")
            return pd.DataFrame()

        rows = []
        avg_by_cutoff = {}

        for cycle, grp in valid.groupby("cycle"):
            valid_grp = grp[grp["inflation_pct"] >= 0]
            if valid_grp.empty: continue

            cutoff_avgs = {}
            for cutoff in range(INFLATION_SWEEP_MIN, INFLATION_SWEEP_MAX + 1):
                passes = valid_grp[valid_grp["inflation_pct"] <= cutoff]
                stats  = self._group_stats(passes)
                rows.append({"cycle":cycle,"inflation_cutoff":cutoff,"group":"below_cutoff",**stats})
                cutoff_avgs[cutoff] = stats["avg_return"]
            avg_by_cutoff[cycle] = cutoff_avgs

            # Sweet spot sweep — best range
            best_range_avg, best_lo, best_hi = 0, 0, 0
            for lo in range(0, 25):
                for hi in range(lo+1, 40):
                    sub = valid_grp[(valid_grp["inflation_pct"] >= lo) &
                                    (valid_grp["inflation_pct"] <= hi)]
                    if len(sub) < 3: continue
                    avg = sub["return_pct"].mean()
                    if avg > best_range_avg:
                        best_range_avg = avg
                        best_lo, best_hi = lo, hi
            rows.append({"cycle":cycle,"inflation_cutoff":f"{best_lo}-{best_hi}",
                         "group":"sweet_spot","avg_return":round(best_range_avg,2),
                         "coin_count":len(valid_grp[(valid_grp["inflation_pct"]>=best_lo)&
                                                     (valid_grp["inflation_pct"]<=best_hi)])})
            print(f"  {cycle} optimal sweet spot: {best_lo}%-{best_hi}%  avg: {best_range_avg:.0f}%")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            numeric_rows = result_df[result_df["inflation_cutoff"].apply(lambda x: str(x).isdigit())]
            if not numeric_rows.empty:
                summary = numeric_rows.groupby("inflation_cutoff")["avg_return"].mean()
                # Find first cutoff where avg_return drops below 50% of peak
                # Fall back to 22 (BCB default) if no clear threshold found
                if len(summary) > 5:
                    below_half = summary[summary < summary.max() * 0.5]
                    optimal_exclude = int(below_half.index[0]) if not below_half.empty else 22
                else:
                    optimal_exclude = 22
                self.optimal["max_inflation"] = optimal_exclude
                print(f"\n  Optimal inflation hard exclude: >{optimal_exclude}%  (BCB used >22%)")
                self._save_chart(
                    [int(x) for x in summary.index], list(summary.values),
                    "Inflation Cutoff (%)", "Avg Return (%)",
                    "Inflation Threshold vs Average Return",
                    "m4_threshold_inflation.png", vline=optimal_exclude
                )
            result_df.to_csv("m4_threshold_inflation.csv", index=False)
            print(f"  ✅ Saved m4_threshold_inflation.csv + m4_threshold_inflation.png")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 1C — Developer Activity Top-N Sweep
    # ─────────────────────────────────────────────────────────────────────────
    def sweep_dev_activity(self) -> pd.DataFrame:
        """
        Test top 5, 10, 15, 20, 25, 30 dev activity coins vs rest.
        Requires dev_activity_30d column in backtest_results.
        Also cross-references DeveloperReport for confirmation.
        """
        print_section("MODULE 4 — DEV ACTIVITY TOP-N SWEEP")
        df = self._full_only()

        if "dev_activity_30d" not in df.columns or df["dev_activity_30d"].eq(0).all():
            print("  WARNING: no dev activity data — requires Santiment Pro historical data.")
            return pd.DataFrame()

        rows = []
        for cycle, grp in df.groupby("cycle"):
            grp_sorted = grp.sort_values("dev_activity_30d", ascending=False).reset_index(drop=True)
            for top_n in DEV_TOP_N_OPTIONS:
                top_group  = grp_sorted.head(top_n)
                rest_group = grp_sorted.iloc[top_n:]
                top_stats  = self._group_stats(top_group)
                rest_stats = self._group_stats(rest_group)
                rows.append({"cycle":cycle,"top_n":top_n,**{f"top_{k}":v for k,v in top_stats.items()},
                             **{f"rest_{k}":v for k,v in rest_stats.items()}})
                print(f"  {cycle} Top {top_n:>2} dev: avg {top_stats['avg_return']:>8.0f}%  "
                      f"ATH:{top_stats['pct_hit_ath']:>5.1f}%  vs rest: {rest_stats['avg_return']:>8.0f}%")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            summary = result_df.groupby("top_n")["top_avg_return"].mean()
            optimal_n = int(summary.idxmax())
            self.optimal["dev_top_n_full"] = optimal_n
            print(f"\n  Optimal dev activity top N: {optimal_n}  (BCB used 10)")
            self._save_chart(
                list(summary.index), list(summary.values),
                "Top N Dev Activity Coins", "Avg Return (%)",
                "Dev Activity Top-N vs Average Return",
                "m4_threshold_dev.png", vline=optimal_n
            )
            result_df.to_csv("m4_threshold_dev.csv", index=False)
            print(f"  ✅ Saved m4_threshold_dev.csv + m4_threshold_dev.png")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 1D — TVL Threshold Sweep
    # ─────────────────────────────────────────────────────────────────────────
    def sweep_tvl(self) -> pd.DataFrame:
        """
        Test TVL at entry as a filter metric.
        BCB found TVL group averaged 135% vs dev activity 79%.
        Sweeps $0 to $10B in log steps to find the optimal TVL filter.
        """
        print_section("MODULE 4 — TVL THRESHOLD SWEEP")
        df = self._full_only()

        if "tvl_at_entry" not in df.columns or df["tvl_at_entry"].eq(0).all():
            print("  WARNING: no TVL at entry data — run DeFiLlama historical fetch first.")
            return pd.DataFrame()

        tvl_thresholds = [0, 1e5, 5e5, 1e6, 5e6, 1e7, 5e7, 1e8, 5e8, 1e9, 5e9]
        rows = []
        for cycle, grp in df.groupby("cycle"):
            for thresh in tvl_thresholds:
                passes = grp[grp["tvl_at_entry"] >= thresh]
                stats  = self._group_stats(passes)
                rows.append({"cycle":cycle,"tvl_min_usd":thresh,"tvl_min_label":f"${thresh:,.0f}",**stats})

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            summary = result_df.groupby("tvl_min_usd")["avg_return"].mean()
            optimal_tvl = float(summary.idxmax())
            print(f"\n  Optimal TVL minimum at entry: ${optimal_tvl:,.0f}")
            self._save_chart(
                [np.log10(x+1) for x in summary.index], list(summary.values),
                "TVL Minimum (log scale)", "Avg Return (%)",
                "TVL Filter vs Average Return",
                "m4_threshold_tvl.png"
            )
            result_df.to_csv("m4_threshold_tvl.csv", index=False)
            print(f"  ✅ Saved m4_threshold_tvl.csv + m4_threshold_tvl.png")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 1E — Momentum Threshold Sweep
    # ─────────────────────────────────────────────────────────────────────────
    def sweep_momentum(self) -> pd.DataFrame:
        """
        Test 90-day momentum at entry as a filter.
        Sweeps -50% to +200% to find where positive momentum starts predicting outperformance.
        """
        print_section("MODULE 4 — MOMENTUM THRESHOLD SWEEP")
        df   = self._full_only()
        rows = []
        thresholds = list(range(-50, 201, 10))

        for cycle, grp in df.groupby("cycle"):
            for thresh in thresholds:
                passes = grp[grp["momentum_90d"] >= thresh]
                stats  = self._group_stats(passes)
                rows.append({"cycle":cycle,"momentum_cutoff":thresh,**stats})

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            summary = result_df.groupby("momentum_cutoff")["avg_return"].mean()
            optimal_mom = int(summary.idxmax())
            self.optimal["momentum_bonus_threshold"] = optimal_mom
            print(f"\n  Optimal momentum threshold: >={optimal_mom}%  (BCB used >50%)")
            self._save_chart(
                list(summary.index), list(summary.values),
                "90d Momentum Cutoff (%)", "Avg Return (%)",
                "Momentum Filter vs Average Return",
                "m4_threshold_momentum.png", vline=optimal_mom
            )
            result_df.to_csv("m4_threshold_momentum.csv", index=False)
            print(f"  ✅ Saved m4_threshold_momentum.csv + m4_threshold_momentum.png")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 1F — Sentiment Threshold Sweep
    # ─────────────────────────────────────────────────────────────────────────
    def sweep_sentiment(self) -> pd.DataFrame:
        """
        Test galaxy score at entry as a filter.
        Sweeps 0-100 to find optimal galaxy score threshold.
        """
        print_section("MODULE 4 — SENTIMENT THRESHOLD SWEEP")
        df = self._full_only()

        if "galaxy_score_at_entry" not in df.columns or df.get("galaxy_score_at_entry", pd.Series([0])).eq(0).all():
            print("  WARNING: no historical sentiment data — requires LunarCrush Pro historical.")
            return pd.DataFrame()

        rows = []
        for cycle, grp in df.groupby("cycle"):
            for thresh in range(0, 101, 5):
                passes = grp[grp["galaxy_score_at_entry"] >= thresh]
                stats  = self._group_stats(passes)
                rows.append({"cycle":cycle,"galaxy_score_cutoff":thresh,**stats})

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            summary = result_df.groupby("galaxy_score_cutoff")["avg_return"].mean()
            optimal_gs = int(summary.idxmax())
            self.optimal["sentiment_full_threshold"] = optimal_gs
            print(f"\n  Optimal galaxy score threshold: >={optimal_gs}  (BCB used >70)")
            self._save_chart(
                list(summary.index), list(summary.values),
                "Galaxy Score Cutoff", "Avg Return (%)",
                "Galaxy Score Filter vs Average Return",
                "m4_threshold_sentiment.png", vline=optimal_gs
            )
            result_df.to_csv("m4_threshold_sentiment.csv", index=False)
            print(f"  ✅ Saved m4_threshold_sentiment.csv + m4_threshold_sentiment.png")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 1G — Leverage Threshold Sweep
    # ─────────────────────────────────────────────────────────────────────────
    def sweep_leverage(self) -> pd.DataFrame:
        """
        Test open interest and funding rate as entry/exit filters.
        Two distinct research questions:

        ENTRY hypothesis A — Short squeeze fuel:
          Coins with HIGH short interest at cycle bottom may spring back harder
          because shorts get squeezed as price rises. Tests: does high OI or
          extreme negative funding at entry correlate with higher returns?

        ENTRY hypothesis B — Structural damage:
          Coins with HIGH long leverage at cycle bottom (still leveraged long
          after the crash) may continue to underperform as longs get liquidated
          on bounces. Tests: does extreme positive funding at entry correlate
          with lower returns?

        EXIT hypothesis — Cycle top signal:
          Did coins with extreme positive funding at their cycle high tend to
          top out sooner? Tests: does funding_extreme_long_exit correlate with
          the actual cycle timing?

        Data available: 2020-2021 and 2024-2025 cycles only.
        """
        print_section("MODULE 4 — LEVERAGE THRESHOLD SWEEP")
        df = self._full_only()

        if "oi_at_entry_usd" not in df.columns or df["oi_at_entry_usd"].eq(0).all():
            print("  WARNING: no leverage data — Binance Futures fetch required.")
            print("  Run fetch_leverage_batch_historical() before Module 7.")
            return pd.DataFrame()

        rows = []
        for cycle, grp in df.groupby("cycle"):
            valid = grp[grp["oi_at_entry_usd"].gt(0)]
            if valid.empty:
                print(f"  {cycle}: no leverage data — skipping")
                continue

            print(f"\n  {cycle} ({len(valid)} coins with leverage data)")

            # ── Entry OI sweep ────────────────────────────────────────────────
            oi_vals = valid["oi_at_entry_usd"]
            for pct in [25, 50, 75, 90]:
                threshold = oi_vals.quantile(pct / 100)
                high_oi   = valid[valid["oi_at_entry_usd"] >= threshold]
                low_oi    = valid[valid["oi_at_entry_usd"] < threshold]
                stats_h   = self._group_stats(high_oi)
                stats_l   = self._group_stats(low_oi)
                rows.append({
                    "cycle":         cycle,
                    "metric":        "open_interest_entry",
                    "threshold_pct": pct,
                    "threshold_usd": round(threshold, 0),
                    "group":         f"Top {100-pct}% OI (high leverage at entry)",
                    **{f"high_{k}": v for k, v in stats_h.items()},
                    **{f"low_{k}":  v for k, v in stats_l.items()},
                })
                print(f"  OI top {100-pct}%: avg {stats_h['avg_return']:>8.0f}%  "
                      f"ATH:{stats_h['pct_hit_ath']:>5.1f}%  "
                      f"vs low OI: {stats_l['avg_return']:>8.0f}%")

            # ── Funding rate at entry sweep ────────────────────────────────────
            if "funding_rate_at_entry" in valid.columns:
                # Extreme positive funding at entry (overleveraged longs)
                extreme_long  = valid[valid["funding_extreme_long_entry"] == True]
                extreme_short = valid[valid["funding_extreme_short_entry"] == True]
                normal        = valid[~valid["funding_extreme_long_entry"] &
                                      ~valid["funding_extreme_short_entry"]]

                for group_name, subgrp in [
                    ("Extreme long funding (overleveraged longs)", extreme_long),
                    ("Extreme short funding (overleveraged shorts)", extreme_short),
                    ("Normal funding (balanced leverage)", normal),
                ]:
                    if subgrp.empty: continue
                    s = self._group_stats(subgrp)
                    rows.append({
                        "cycle":   cycle,
                        "metric":  "funding_rate_entry",
                        "group":   group_name,
                        **{f"high_{k}": v for k, v in s.items()},
                    })
                    print(f"  {group_name[:45]:<45}: "
                          f"avg {s['avg_return']:>8.0f}%  ATH:{s['pct_hit_ath']:>5.1f}%")

            # ── Exit leverage — did extreme funding confirm cycle tops? ─────────
            if "funding_extreme_long_exit" in valid.columns:
                topped_leveraged   = valid[valid["funding_extreme_long_exit"] == True]
                topped_unleveraged = valid[valid["funding_extreme_long_exit"] == False]
                s_l = self._group_stats(topped_leveraged)
                s_u = self._group_stats(topped_unleveraged)
                rows.append({
                    "cycle":  cycle,
                    "metric": "funding_rate_exit",
                    "group":  "Extreme long funding AT cycle top",
                    **{f"high_{k}": v for k, v in s_l.items()},
                    **{f"low_{k}":  v for k, v in s_u.items()},
                })
                print(f"\n  Extreme funding AT exit: avg {s_l['avg_return']:>8.0f}% "
                      f"vs normal exit: {s_u['avg_return']:>8.0f}%")
                print(f"  (Tests whether extreme long funding confirmed the cycle top)")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4_threshold_leverage.csv", index=False)
            print(f"\n  ✅ Saved m4_threshold_leverage.csv")
            print(f"  Key finding will answer: does leverage position predict "
                  f"cycle returns or is it noise?")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 2 — Metric Correlation Study
    # ─────────────────────────────────────────────────────────────────────────
    def correlation_study(self) -> pd.DataFrame:
        """
        Compute Pearson correlation of every available metric with:
          - return_pct (how much did it return)
          - hit_new_ath (did it set a new ATH)

        Results determine Module 6 weight allocation.
        Higher absolute correlation = higher weight in scoring model.
        """
        print_section("MODULE 4 — METRIC CORRELATION STUDY")
        df = self._full_only()

        METRICS = {
            "drawdown_pct":          "Bear Market Drawdown %",
            "inflation_pct":         "Supply Inflation %",
            "momentum_90d":          "90-Day Momentum %",
            "mc_rank":               "Market Cap Rank",
            "dev_activity_30d":      "Dev Activity (Santiment)",
            "user_activity_30d":     "User/Tx Activity",
            "whale_tx_30d":          "Whale Transactions",
            "tvl_at_entry":          "TVL at Entry (DeFiLlama)",
            "galaxy_score_at_entry": "Galaxy Score (LunarCrush)",
            "oi_at_entry_usd":       "Open Interest at Entry (Binance)",
            "funding_rate_at_entry": "Funding Rate at Entry (Binance)",
            "oi_at_exit_usd":        "Open Interest at Exit (Binance)",
            "funding_rate_at_exit":  "Funding Rate at Exit (Binance)",
        }

        rows = []
        for cycle, grp in df.groupby("cycle"):
            for col, label in METRICS.items():
                if col not in grp.columns: continue
                valid = grp[[col,"return_pct","hit_new_ath"]].dropna()
                if len(valid) < 5: continue

                corr_return, pval_return = stats.pearsonr(valid[col], valid["return_pct"]) \
                    if valid[col].std() > 0 else (0, 1)
                corr_ath, pval_ath = stats.pearsonr(valid[col], valid["hit_new_ath"]) \
                    if valid[col].std() > 0 else (0, 1)

                rows.append({
                    "cycle":              cycle,
                    "metric":             col,
                    "metric_label":       label,
                    "corr_return":        round(corr_return, 4),
                    "pval_return":        round(pval_return, 4),
                    "corr_ath":           round(corr_ath, 4),
                    "pval_ath":           round(pval_ath, 4),
                    "abs_corr_return":    round(abs(corr_return), 4),
                    "abs_corr_ath":       round(abs(corr_ath), 4),
                    "composite_signal":   round((abs(corr_return) + abs(corr_ath)) / 2, 4),
                    "statistically_sig":  pval_return < 0.05,
                })

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            cross_cycle = (result_df.groupby(["metric","metric_label"])
                           ["composite_signal"].mean()
                           .sort_values(ascending=False)
                           .reset_index())
            print(f"\n  METRIC RANKING BY PREDICTIVE POWER (cross-cycle average):")
            print(f"  {'Rank':<5} {'Metric':<35} {'Composite Signal':>16}")
            print(f"  {'─'*60}")
            for i, row in cross_cycle.iterrows():
                print(f"  {i+1:<5} {row['metric_label']:<35} {row['composite_signal']:>16.4f}")

            # Set Module 6 weights proportional to composite signal
            total_signal = cross_cycle["composite_signal"].sum()
            total_points = 100   # weights sum to 100
            weight_map = {}
            for _, row in cross_cycle.iterrows():
                weight = max(5, round((row["composite_signal"] / total_signal) * total_points))
                weight_map[row["metric"]] = weight
            print(f"\n  DATA-DERIVED MODULE 3 WEIGHTS: {weight_map}")

            result_df.to_csv("m4_metric_correlations.csv", index=False)
            print(f"  ✅ Saved m4_metric_correlations.csv")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Technique 3 — Cross-Cycle Stability Check
    # ─────────────────────────────────────────────────────────────────────────
    def cross_cycle_stability(self) -> pd.DataFrame:
        """
        For each metric and its optimal threshold, check how many cycles
        it was actually predictive in. High stability = reliable signal.
        """
        print_section("MODULE 4 — CROSS-CYCLE STABILITY")
        df    = self._full_only()
        rows  = []
        cycles = df["cycle"].unique()

        checks = [
            ("drawdown_pct",     self.optimal.get("drawdown_ath_cut", 91),   "<=", "Drawdown filter"),
            ("inflation_pct",    self.optimal.get("max_inflation", 22),       "<=", "Inflation filter"),
            ("momentum_90d",     self.optimal.get("momentum_bonus_threshold", 50), ">=", "Momentum filter"),
        ]

        for metric, threshold, op, label in checks:
            if metric not in df.columns: continue
            cycle_results = []
            for cycle in cycles:
                grp   = df[df["cycle"] == cycle]
                valid = grp[grp[metric].notna()]
                if valid.empty: continue
                if op == "<=":
                    passes = valid[valid[metric] <= threshold]
                    fails  = valid[valid[metric] > threshold]
                else:
                    passes = valid[valid[metric] >= threshold]
                    fails  = valid[valid[metric] < threshold]
                if passes.empty or fails.empty: continue
                outperforms = passes["return_pct"].mean() > fails["return_pct"].mean()
                cycle_results.append(outperforms)

            if not cycle_results: continue
            stability  = sum(cycle_results) / len(cycle_results)
            n_cycles   = len(cycle_results)
            n_positive = sum(cycle_results)
            label_stab = "HIGH" if stability >= 0.75 else ("MEDIUM" if stability >= 0.5 else "LOW")
            rows.append({
                "metric":          metric,
                "threshold":       threshold,
                "operator":        op,
                "label":           label,
                "cycles_tested":   n_cycles,
                "cycles_positive": n_positive,
                "stability_score": round(stability, 3),
                "stability_label": label_stab,
            })
            print(f"  {label:<30} stability: {label_stab:<6} "
                  f"({n_positive}/{n_cycles} cycles positive)")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4_cross_cycle_stability.csv", index=False)
            print(f"  ✅ Saved m4_cross_cycle_stability.csv")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # Portfolio Construction Simulation
    # ─────────────────────────────────────────────────────────────────────────
    def portfolio_simulation(self) -> pd.DataFrame:
        """
        Simulate BCB's exact portfolio formula + 6 comparison portfolios.
        Runs Monte Carlo random baseline (1000 runs) as statistical floor.
        Variants: with/without exchange tokens, with/without new coin exemption.
        """
        print_section("MODULE 4 — PORTFOLIO CONSTRUCTION SIMULATION")
        df = self._full_only()
        rows = []

        for cycle, grp in df.groupby("cycle"):
            print(f"\n  Simulating: {cycle} ({len(grp)} FULL coins)")
            grp = grp.copy()

            # ── Baseline portfolios ──────────────────────────────────────────
            # 1. Top 20 by market cap rank (BCB's baseline to beat)
            top20_mc = grp.nsmallest(20, "mc_rank")

            # 2. Top 100 all coins
            top100 = grp

            # 3. Top 20 by shallowest drawdown
            shallow = grp[grp["drawdown_pct"].notna()].nsmallest(20, "drawdown_pct")

            # 4. Top 20 by dev activity
            if "dev_activity_30d" in grp.columns and grp["dev_activity_30d"].gt(0).any():
                top_dev = grp.nlargest(20, "dev_activity_30d")
            else:
                top_dev = pd.DataFrame()

            # 5. BCB's exact formula
            bcb_portfolio = self._bcb_formula(grp, top_n=PORTFOLIO_SIM_SIZE)

            # 6. Data-derived optimal (best thresholds from Module 7)
            optimal_portfolio = self._optimal_formula(grp, top_n=PORTFOLIO_SIM_SIZE)

            # 7. Monte Carlo random baseline
            random_avgs = []
            for _ in range(MONTE_CARLO_RUNS):
                sample = grp.sample(min(PORTFOLIO_SIM_SIZE, len(grp)), replace=False)
                random_avgs.append(sample["return_pct"].mean())
            random_mean   = round(np.mean(random_avgs), 2)
            random_median = round(np.median(random_avgs), 2)

            portfolios = [
                ("Top 20 by Market Cap",    top20_mc),
                ("All Coins",   top100),
                ("Shallowest Drawdown",  shallow),
                ("BCB Formula",          bcb_portfolio),
                ("Optimal Thresholds",   optimal_portfolio),
            ]
            if not top_dev.empty:
                portfolios.append(("Top Dev Activity", top_dev))

            for name, port in portfolios:
                if port is None or port.empty: continue
                s = self._group_stats(port)
                rows.append({
                    "cycle":            cycle,
                    "portfolio":        name,
                    "coin_count":       s["coin_count"],
                    "avg_return":       s["avg_return"],
                    "median_return":    s["median_return"],
                    "pct_hit_ath":      s["pct_hit_ath"],
                    "risk_adj_return":  s["risk_adj_return"],
                    "coins_over_1000x": int((port["return_pct"] >= 1000).sum()),
                    "coins_over_500x":  int((port["return_pct"] >= 500).sum()),
                    "vs_mc20_avg":      round(s["avg_return"] - self._group_stats(top20_mc)["avg_return"], 2),
                    "random_avg_baseline": random_mean,
                    "random_median_baseline": random_median,
                })
                print(f"  {name:<30} avg:{s['avg_return']:>8.0f}%  "
                      f"median:{s['median_return']:>8.0f}%  ATH:{s['pct_hit_ath']:>5.1f}%")

            print(f"  {'Random baseline (1000 sims)':<30} avg:{random_mean:>8.0f}%  "
                  f"median:{random_median:>8.0f}%")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4_portfolio_simulation.csv", index=False)
            print(f"\n  ✅ Saved m4_portfolio_simulation.csv")
        return result_df

    def _bcb_formula(self, grp: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
        """
        BCB's exact portfolio construction formula:
          1. Top 10 shallowest drawdown
          2. Top 10 dev activity
          3. Remove duplicates → replace with next on dev list
          4. Remove >22% inflation → replace with next on dev list
          5. Apply exchange token filter if column available
        """
        shallow = grp[grp["drawdown_pct"].notna()].nsmallest(10, "drawdown_pct")
        if "dev_activity_30d" in grp.columns and grp["dev_activity_30d"].gt(0).any():
            dev_sorted = grp.sort_values("dev_activity_30d", ascending=False)
        else:
            dev_sorted = grp.sort_values("mc_rank", ascending=True)

        portfolio = shallow.copy()
        used      = set(portfolio["symbol"])
        dev_idx   = 0
        dev_list  = dev_sorted["symbol"].tolist()

        # Add dev coins, skipping duplicates
        while len(portfolio) < top_n and dev_idx < len(dev_list):
            sym = dev_list[dev_idx]
            dev_idx += 1
            if sym in used: continue
            row = grp[grp["symbol"] == sym]
            if row.empty: continue
            portfolio = pd.concat([portfolio, row], ignore_index=True)
            used.add(sym)

        # Remove >22% inflation, replace with next dev coin
        inflation_cutoff = get_threshold("max_inflation", MAX_INFLATION)
        final, replaced = [], 0
        for _, row in portfolio.iterrows():
            inf = row.get("inflation_pct", -1)
            is_new = row.get("cycle_type") == "LAUNCHED"
            if inf > inflation_cutoff and not is_new:
                # Find replacement from dev list
                while dev_idx < len(dev_list):
                    rep_sym = dev_list[dev_idx]; dev_idx += 1
                    if rep_sym in used: continue
                    rep_row = grp[grp["symbol"] == rep_sym]
                    if rep_row.empty: continue
                    rep_inf = rep_row.iloc[0].get("inflation_pct", -1)
                    if rep_inf <= inflation_cutoff or rep_row.iloc[0].get("cycle_type") == "LAUNCHED":
                        final.append(rep_row.iloc[0])
                        used.add(rep_sym)
                        replaced += 1
                        break
            else:
                final.append(row)

        result = pd.DataFrame(final)
        # Exchange token filter note — not removing, just flagging
        if "exchange_token" in result.columns:
            exch_count = result["exchange_token"].sum()
            if exch_count > 0:
                print(f"    BCB Formula: {exch_count} exchange tokens included "
                      f"(use exchange_token filter for US-accessible variant)")
        return result

    def _optimal_formula(self, grp: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
        """
        Portfolio using data-derived optimal thresholds from Module 7.
        Uses best drawdown cutoff + best dev activity top-N + best inflation exclude.
        """
        drawdown_cut  = get_threshold("drawdown_ath_cut", 91)
        max_inf       = get_threshold("max_inflation", MAX_INFLATION)
        dev_n         = get_threshold("dev_top_n_full", 10)

        candidates = grp[grp["drawdown_pct"] <= drawdown_cut].copy() if "drawdown_pct" in grp.columns else grp.copy()

        if "dev_activity_30d" in candidates.columns and candidates["dev_activity_30d"].gt(0).any():
            candidates = candidates.sort_values("dev_activity_30d", ascending=False)
        else:
            candidates = candidates.sort_values("mc_rank", ascending=True)

        # Filter inflation — exempt LAUNCHED coins
        def keep_coin(row):
            inf    = row.get("inflation_pct", -1)
            is_new = row.get("cycle_type") == "LAUNCHED"
            return is_new or inf < 0 or inf <= max_inf

        candidates = candidates[candidates.apply(keep_coin, axis=1)]
        return candidates.head(top_n)

    # ─────────────────────────────────────────────────────────────────────────
    # Save Optimal Thresholds + Update CONFIG
    # ─────────────────────────────────────────────────────────────────────────
    def save_optimal_thresholds(self):
        """
        Save all derived optimal thresholds to CSV.
        Prints comparison vs BCB's original values.
        These values auto-populate THRESHOLD_OVERRIDES.
        """
        print_section("MODULE 4 — OPTIMAL THRESHOLDS SUMMARY")
        BCB_DEFAULTS = {
            "drawdown_ath_cut":        91.0,
            "drawdown_soft_cut":       94.0,
            "drawdown_exclude":        98.0,
            "max_inflation":           22.0,
            "inflation_sweet_min":     10.0,
            "inflation_sweet_max":     15.0,
            "dev_top_n_full":          10,
            "dev_top_n_partial":       20,
            "momentum_bonus_threshold":50.0,
            "whale_bonus_threshold":   100,
            "sentiment_full_threshold":70,
        }
        rows = []
        print(f"\n  {'Threshold':<35} {'BCB Value':>12} {'Data-Derived':>14} {'Change':>10}")
        print(f"  {'─'*75}")
        for key, bcb_val in BCB_DEFAULTS.items():
            derived = self.optimal.get(key, bcb_val)
            change  = "same" if derived == bcb_val else f"{'+' if derived>bcb_val else ''}{derived-bcb_val:.1f}"
            print(f"  {key:<35} {str(bcb_val):>12} {str(derived):>14} {change:>10}")
            rows.append({"threshold":key,"bcb_value":bcb_val,"data_derived":derived,
                         "changed": derived != bcb_val})
            THRESHOLD_OVERRIDES[key] = derived

        result_df = pd.DataFrame(rows)
        result_df.to_csv("m4_optimal_thresholds.csv", index=False)
        print(f"\n  ✅ Saved m4_optimal_thresholds.csv")
        print(f"  ✅ THRESHOLD_OVERRIDES updated — Module 6 will use data-derived values")
        return result_df

    # ─────────────────────────────────────────────────────────────────────────
    # ANALYSIS B — LAUNCHED COIN THRESHOLD RESEARCH
    # Novel research BCB never conducted. Tests which metrics predicted
    # returns for coins that launched DURING a cycle with no bear market history.
    # Uses launch_to_ath_pct and launch_drawdown_pct instead of standard metrics.
    # ─────────────────────────────────────────────────────────────────────────

    def _launched_only(self) -> pd.DataFrame:
        """LAUNCHED coins in completed research cycles only."""
        df = self._research_df(cycle_types=["LAUNCHED"])
        # Must have launch metrics populated
        if "launch_to_ath_pct" in df.columns:
            df = df[df["launch_to_ath_pct"].notna()]
        return df

    def _launched_stats(self, df: pd.DataFrame) -> dict:
        """
        Stats for LAUNCHED coins — uses launch_to_ath_pct as primary return metric
        alongside standard return_pct (low-to-ATH) for comparison.
        """
        if df.empty:
            return {"coin_count":0,"avg_launch_to_ath":0,"median_launch_to_ath":0,
                    "avg_low_to_ath":0,"pct_hit_ath":0,"risk_adj_return":0}

        launch_rets = df["launch_to_ath_pct"].dropna()
        low_rets    = df["return_pct"].dropna()
        sharpe      = (launch_rets.mean()/launch_rets.std()) \
                      if len(launch_rets) > 1 and launch_rets.std() > 0 else 0
        return {
            "coin_count":          len(df),
            "avg_launch_to_ath":   round(launch_rets.mean(), 2) if not launch_rets.empty else 0,
            "median_launch_to_ath":round(launch_rets.median(), 2) if not launch_rets.empty else 0,
            "avg_low_to_ath":      round(low_rets.mean(), 2) if not low_rets.empty else 0,
            "pct_hit_ath":         round(df["hit_new_ath"].mean()*100, 2) if "hit_new_ath" in df.columns else 0,
            "risk_adj_return":     round(sharpe, 4),
        }

    def sweep_launch_drawdown(self) -> pd.DataFrame:
        """
        Research question: Do LAUNCHED coins that dropped harder after launch
        then recover harder — similar to FULL coins recovering from bear markets?

        Sweeps launch_drawdown_pct from 0% to 99% and measures:
        - avg launch_to_ath_pct at each drawdown threshold
        - avg low_to_ath_pct at each drawdown threshold
        - ATH hit rate at each threshold

        Key finding this tests: is there a 'magic drawdown' for LAUNCHED coins
        the same way BCB found ~91% for FULL coins?
        """
        print_section("MODULE 4 — LAUNCHED COIN LAUNCH-DRAWDOWN SWEEP")
        df = self._launched_only()

        if df.empty or "launch_drawdown_pct" not in df.columns:
            print("  WARNING: no LAUNCHED coin data available.")
            return pd.DataFrame()

        print(f"  LAUNCHED coins in research cycles: {len(df)}")
        rows = []

        for cycle, grp in df.groupby("cycle"):
            if grp.empty: continue
            print(f"\n  {cycle} ({len(grp)} LAUNCHED coins)")

            cutoffs = range(0, 100, 5)
            for cutoff in cutoffs:
                # Coins that dropped MORE than cutoff% after launch
                dropped_more = grp[grp["launch_drawdown_pct"] >= cutoff]
                dropped_less = grp[grp["launch_drawdown_pct"] < cutoff]
                s_more = self._launched_stats(dropped_more)
                s_less = self._launched_stats(dropped_less)
                rows.append({
                    "cycle":             cycle,
                    "launch_dd_cutoff":  cutoff,
                    "group":             f"Dropped >={cutoff}% after launch",
                    **{f"more_{k}":v for k,v in s_more.items()},
                    **{f"less_{k}":v for k,v in s_less.items()},
                })

            # Find optimal launch drawdown threshold per cycle
            valid = [(r["launch_dd_cutoff"], r["more_avg_launch_to_ath"])
                     for r in rows if r["cycle"]==cycle and r["more_coin_count"]>=3]
            if valid:
                best_cut, best_avg = max(valid, key=lambda x: x[1])
                print(f"  Optimal launch drawdown: >={best_cut}%  "
                      f"avg launch-to-ATH: {best_avg:,.0f}%")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4b_launch_drawdown_sweep.csv", index=False)
            self._save_chart(
                list(range(0,100,5)),
                [result_df[result_df["launch_dd_cutoff"]==c]["more_avg_launch_to_ath"].mean()
                 for c in range(0,100,5)],
                "Launch Drawdown Cutoff (%)", "Avg Launch-to-ATH Return (%)",
                "LAUNCHED Coins: Drop After Launch vs Return",
                "m4b_launch_drawdown_sweep.png"
            )
            print(f"\n  ✅ Saved m4b_launch_drawdown_sweep.csv + .png")
        return result_df

    def sweep_launch_speed(self) -> pd.DataFrame:
        """
        Research question: Do LAUNCHED coins that find their bottom quickly
        after launching outperform coins that take longer to bottom?

        Tests days_launch_to_low from 0 to 365 days.
        Key insight: a coin that launches and immediately drops to its low
        creates a cleaner entry point than one that drifts down for months.
        """
        print_section("MODULE 4 — LAUNCHED COIN SPEED-TO-BOTTOM SWEEP")
        df = self._launched_only()

        if df.empty or "days_launch_to_low" not in df.columns:
            print("  WARNING: no days_launch_to_low data available.")
            return pd.DataFrame()

        rows = []
        day_thresholds = [7, 14, 30, 60, 90, 120, 180, 270, 365]

        for cycle, grp in df.groupby("cycle"):
            if grp.empty: continue
            valid_grp = grp[grp["days_launch_to_low"].notna()]
            if valid_grp.empty: continue
            print(f"\n  {cycle} ({len(valid_grp)} LAUNCHED coins with timing data)")

            for days in day_thresholds:
                quick   = valid_grp[valid_grp["days_launch_to_low"] <= days]
                slow    = valid_grp[valid_grp["days_launch_to_low"] > days]
                s_quick = self._launched_stats(quick)
                s_slow  = self._launched_stats(slow)
                rows.append({
                    "cycle":           cycle,
                    "days_threshold":  days,
                    "group":           f"Bottom within {days} days",
                    **{f"quick_{k}":v for k,v in s_quick.items()},
                    **{f"slow_{k}":v for k,v in s_slow.items()},
                })
                if s_quick["coin_count"] > 0 and s_slow["coin_count"] > 0:
                    print(f"  Within {days:>3}d: {s_quick['coin_count']:>3} coins  "
                          f"avg {s_quick['avg_launch_to_ath']:>8,.0f}%  "
                          f"vs slow: {s_slow['avg_launch_to_ath']:>8,.0f}%")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4b_launch_speed_sweep.csv", index=False)
            print(f"\n  ✅ Saved m4b_launch_speed_sweep.csv")
        return result_df

    def sweep_launch_inflation(self) -> pd.DataFrame:
        """
        Research question: Does supply inflation at launch predict LAUNCHED coin returns?
        BCB exempted new coins from the 22% inflation rule — was he right to do so?

        Tests whether inflation_pct at launch correlates with launch_to_ath_pct.
        Also tests whether the 22% hard exclude should apply to new coins.
        """
        print_section("MODULE 4 — LAUNCHED COIN INFLATION SWEEP")
        df = self._launched_only()

        if df.empty or "inflation_pct" not in df.columns:
            print("  WARNING: no data available.")
            return pd.DataFrame()

        valid = df[df["inflation_pct"] >= 0]
        if valid.empty:
            print("  WARNING: no inflation data for LAUNCHED coins.")
            return pd.DataFrame()

        rows = []
        for cycle, grp in valid.groupby("cycle"):
            if grp.empty: continue
            print(f"\n  {cycle} ({len(grp)} LAUNCHED coins with inflation data)")

            # Test BCB's 22% rule — does it help or hurt for new coins?
            below_22 = grp[grp["inflation_pct"] <= 22]
            above_22 = grp[grp["inflation_pct"] > 22]
            s_below  = self._launched_stats(below_22)
            s_above  = self._launched_stats(above_22)

            if s_below["coin_count"] > 0 and s_above["coin_count"] > 0:
                print(f"  Inflation <=22% ({s_below['coin_count']} coins): "
                      f"avg {s_below['avg_launch_to_ath']:,.0f}%")
                print(f"  Inflation  >22% ({s_above['coin_count']} coins): "
                      f"avg {s_above['avg_launch_to_ath']:,.0f}%")
                if s_above["avg_launch_to_ath"] > s_below["avg_launch_to_ath"]:
                    print(f"  → BCB exemption CONFIRMED: high inflation new coins "
                          f"outperformed in {cycle}")
                else:
                    print(f"  → BCB exemption QUESTIONED: low inflation new coins "
                          f"outperformed in {cycle}")

            # Sweep all inflation cutoffs
            for cutoff in range(0, 51, 5):
                passes = grp[grp["inflation_pct"] <= cutoff]
                s = self._launched_stats(passes)
                rows.append({"cycle":cycle,"inflation_cutoff":cutoff,**s})

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4b_launch_inflation_sweep.csv", index=False)
            print(f"\n  ✅ Saved m4b_launch_inflation_sweep.csv")
        return result_df

    def sweep_launch_timing(self) -> pd.DataFrame:
        """
        Research question: Does it matter WHEN during the cycle a coin launched?
        Coins that launched earlier in the cycle had more bear market exposure.
        Coins that launched near the confirmed bottom had the cleanest entry.

        Tests: days_since_launch at cycle low vs launch_to_ath_pct.
        Also tests whether coins launched in the first half of the cycle window
        outperformed coins launched in the second half.
        """
        print_section("MODULE 4 — LAUNCHED COIN TIMING SWEEP")
        df = self._launched_only()

        if df.empty or "days_since_launch" not in df.columns:
            print("  WARNING: no timing data available.")
            return pd.DataFrame()

        rows = []
        for cycle, grp in df.groupby("cycle"):
            if grp.empty: continue
            valid = grp[grp["days_since_launch"].notna()]
            if valid.empty: continue

            median_age = valid["days_since_launch"].median()
            early      = valid[valid["days_since_launch"] >= median_age]
            late        = valid[valid["days_since_launch"] < median_age]
            s_early    = self._launched_stats(early)
            s_late     = self._launched_stats(late)

            print(f"\n  {cycle} — median age at cycle low: {median_age:.0f} days")
            print(f"  Older at bottom (>={median_age:.0f}d): "
                  f"{s_early['coin_count']} coins  "
                  f"avg {s_early['avg_launch_to_ath']:,.0f}%")
            print(f"  Newer at bottom (<{median_age:.0f}d):  "
                  f"{s_late['coin_count']} coins  "
                  f"avg {s_late['avg_launch_to_ath']:,.0f}%")

            for age_threshold in [30, 90, 180, 365, 730]:
                young = valid[valid["days_since_launch"] <= age_threshold]
                old   = valid[valid["days_since_launch"] > age_threshold]
                s_y   = self._launched_stats(young)
                s_o   = self._launched_stats(old)
                rows.append({
                    "cycle":          cycle,
                    "age_threshold":  age_threshold,
                    "group":          f"Launched within {age_threshold} days of cycle low",
                    **{f"young_{k}":v for k,v in s_y.items()},
                    **{f"old_{k}":v for k,v in s_o.items()},
                })

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4b_launch_timing_sweep.csv", index=False)
            print(f"\n  ✅ Saved m4b_launch_timing_sweep.csv")
        return result_df

    def sweep_launch_tvl(self) -> pd.DataFrame:
        """
        Research question: Does TVL at launch predict LAUNCHED coin returns?
        A new coin launching on a high-TVL chain may have more ecosystem support.
        """
        print_section("MODULE 4 — LAUNCHED COIN TVL SWEEP")
        df = self._launched_only()

        if df.empty or "tvl_at_entry" not in df.columns or df["tvl_at_entry"].eq(0).all():
            print("  WARNING: no TVL data for LAUNCHED coins.")
            return pd.DataFrame()

        rows = []
        for cycle, grp in df.groupby("cycle"):
            valid = grp[grp["tvl_at_entry"] > 0]
            if valid.empty: continue
            print(f"\n  {cycle} ({len(valid)} LAUNCHED coins with TVL data)")

            for tvl_min, lbl in [(1e6,"TVL >$1M"),(1e7,"TVL >$10M"),
                                  (1e8,"TVL >$100M"),(1e9,"TVL >$1B")]:
                passes = valid[valid["tvl_at_entry"] >= tvl_min]
                s = self._launched_stats(passes)
                if s["coin_count"] > 0:
                    rows.append({"cycle":cycle,"tvl_threshold":tvl_min,
                                 "label":lbl,**s})
                    print(f"  {lbl}: {s['coin_count']} coins  "
                          f"avg {s['avg_launch_to_ath']:,.0f}%")

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df.to_csv("m4b_launch_tvl_sweep.csv", index=False)
            print(f"\n  ✅ Saved m4b_launch_tvl_sweep.csv")
        return result_df

    def correlation_study_launched(self) -> pd.DataFrame:
        """
        Correlation study specifically for LAUNCHED coins.
        Tests which metrics correlate with launch_to_ath_pct and return_pct.

        Key metrics for LAUNCHED coins:
        - launch_drawdown_pct — how far it dropped after launch
        - days_launch_to_low  — how quickly it found its bottom
        - days_since_launch   — how old the coin was at cycle entry
        - inflation_pct       — supply inflation at launch
        - tvl_at_entry        — ecosystem TVL when it launched
        - mc_rank             — market cap rank at launch
        - galaxy_score        — sentiment at launch
        - momentum_90d        — price trend at launch
        """
        print_section("MODULE 4 — LAUNCHED COIN CORRELATION STUDY")
        df = self._launched_only()

        if df.empty:
            print("  WARNING: no LAUNCHED coin data.")
            return pd.DataFrame()

        METRICS = {
            "launch_drawdown_pct": "Drop After Launch %",
            "days_launch_to_low":  "Days to Find Bottom",
            "days_since_launch":   "Age at Cycle Entry (days)",
            "inflation_pct":       "Supply Inflation at Launch",
            "tvl_at_entry":        "TVL at Launch",
            "mc_rank":             "MC Rank at Launch",
            "galaxy_score_at_entry":"Sentiment at Launch",
            "momentum_90d":        "90d Momentum at Launch",
        }

        rows = []
        # Cross-cycle analysis
        for col, label in METRICS.items():
            if col not in df.columns: continue
            valid = df[[col,"launch_to_ath_pct","return_pct","hit_new_ath"]].dropna()
            if len(valid) < 5: continue

            try:
                from scipy import stats as scipy_stats
                corr_launch, pval_launch = scipy_stats.pearsonr(
                    valid[col], valid["launch_to_ath_pct"])
                corr_low, pval_low = scipy_stats.pearsonr(
                    valid[col], valid["return_pct"])
                corr_ath, _ = scipy_stats.pearsonr(
                    valid[col], valid["hit_new_ath"])
            except Exception:
                continue

            rows.append({
                "metric":                  col,
                "metric_label":            label,
                "corr_launch_to_ath":      round(corr_launch, 4),
                "corr_low_to_ath":         round(corr_low, 4),
                "corr_ath_hit_rate":       round(corr_ath, 4),
                "abs_corr_launch":         round(abs(corr_launch), 4),
                "statistically_sig":       pval_launch < 0.05,
                "sample_size":             len(valid),
            })

        result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
        if not result_df.empty:
            result_df = result_df.sort_values("abs_corr_launch", ascending=False)
            print(f"\n  LAUNCHED COIN METRIC RANKING (by correlation with launch-to-ATH):")
            print(f"  {'Rank':<5} {'Metric':<35} {'Corr Launch→ATH':>16} "
                  f"{'Corr Low→ATH':>14} {'Sig':>5}")
            print(f"  {'─'*75}")
            for i, row in result_df.iterrows():
                sig = "✅" if row["statistically_sig"] else "  "
                print(f"  {list(result_df.index).index(i)+1:<5} "
                      f"{row['metric_label']:<35} "
                      f"{row['corr_launch_to_ath']:>16.4f} "
                      f"{row['corr_low_to_ath']:>14.4f} "
                      f"{sig:>5}")
            result_df.to_csv("m4b_launched_correlations.csv", index=False)
            print(f"\n  ✅ Saved m4b_launched_correlations.csv")
        return result_df

    def run_analysis_b(self) -> dict:
        """
        Run all Analysis B (LAUNCHED coin) research.
        Separate from the main run() which focuses on FULL coins.
        Saves all outputs with m4b_ prefix.
        """
        print_section("MODULE 4 — ANALYSIS B: LAUNCHED COIN THRESHOLD RESEARCH")
        df = self._launched_only()
        print(f"  LAUNCHED coins in research cycles: {len(df)}")
        if df.empty:
            print("  WARNING: no LAUNCHED coin data — cannot run Analysis B")
            return {}

        print(f"  Cycles: {list(df['cycle'].unique())}")
        print(f"  Coins:  {list(df['symbol'].unique())[:20]}{'...' if len(df)>20 else ''}")

        results = {}
        results["launch_drawdown"] = self.sweep_launch_drawdown()
        results["launch_speed"]    = self.sweep_launch_speed()
        results["launch_inflation"]= self.sweep_launch_inflation()
        results["launch_timing"]   = self.sweep_launch_timing()
        results["launch_tvl"]      = self.sweep_launch_tvl()
        results["correlation"]     = self.correlation_study_launched()

        print_section("MODULE 4 — ANALYSIS B COMPLETE")
        print(f"  Output files saved:")
        import os
        for f in sorted(os.listdir(".")):
            if f.startswith("m4b_"):
                print(f"    {f}")
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # Master run() — executes all techniques in sequence
    # ─────────────────────────────────────────────────────────────────────────
    def run(self) -> dict:
        """
        Run all three techniques + portfolio simulation in sequence.
        Returns dict of all result DataFrames.
        Updates THRESHOLD_OVERRIDES with optimal values at end.
        """
        print_section("MODULE 4 — THRESHOLD RESEARCH")
        print(f"  Coins in backtest: {self.results['symbol'].nunique()}")
        print(f"  Cycles:            {list(self.results['cycle'].unique())}")
        print(f"  FULL coin rows:    {len(self._full_only())}")
        print(f"  LAUNCHED coin rows:{len(self._launched_only())}")

        results = {}
        results["drawdown"]    = self.sweep_drawdown()
        results["inflation"]   = self.sweep_inflation()
        results["dev"]         = self.sweep_dev_activity()
        results["tvl"]         = self.sweep_tvl()
        results["momentum"]    = self.sweep_momentum()
        results["sentiment"]   = self.sweep_sentiment()
        results["leverage"]    = self.sweep_leverage()
        results["correlation"] = self.correlation_study()
        results["stability"]   = self.cross_cycle_stability()
        results["portfolio"]   = self.portfolio_simulation()
        results["thresholds"]  = self.save_optimal_thresholds()
        # IQR distribution analysis — honest portfolio expectations
        results["iqr"], results["iqr_coins"] = self.iqr_distribution_analysis()
        # Run Analysis B automatically after main research
        results["analysis_b"]  = self.run_analysis_b()
        return results


# =============================================================================
# MODULE 3 — HISTORICAL BACKTESTER PRO
# =============================================================================

class HistoricalBacktesterPro:
    """
    Pro version of the historical backtester.
    All metrics collected at the cycle entry date (low_date):
      - Drawdown, inflation, momentum, mc_rank (same as free)
      - Dev activity, user activity, whale tx (Santiment Pro historical)
      - TVL at entry (DeFiLlama historical — free)
      - Galaxy score / sentiment at entry (LunarCrush Pro historical)
      - Liquidation data at entry (Coinglass Pro — 2020+ only)
      - DeveloperReport cross-reference flag

    Three-tier cycle classification: FULL / PARTIAL / LAUNCHED
    CRYPTO only — stablecoins and funds excluded.
    New coin flag: LAUNCHED coins exempt from inflation penalty in Module 6.
    """

    def __init__(self, price_df: pd.DataFrame,
                 tvl_cache:      dict = None,
                 sant_hist:      dict = None,
                 lc_hist:        dict = None,
                 leverage_cache: dict = None,
                 devreport_df:   pd.DataFrame = None,
                 cg_id_map:      dict = None):
        self.df             = price_df
        self.tvl_cache      = tvl_cache      or {}
        self.sant_hist      = sant_hist      or {}
        self.lc_hist        = lc_hist        or {}
        self.leverage_cache = leverage_cache or {}
        self.devreport      = devreport_df if devreport_df is not None else pd.DataFrame()
        self.cg_id_map      = cg_id_map      or {}

    # ─────────────────────────────────────────────────────────────────────────
    # Price-derived metrics (same logic as free version)
    # ─────────────────────────────────────────────────────────────────────────
    def get_cycle_extremes(self, symbol: str, window_start: str,
                            window_end: str, confirmed_bottom: str = None) -> dict:
        """Three-tier classification + high-before-low price logic. Identical to free."""
        coin = self.df[self.df["symbol"] == symbol.upper()].sort_values("date")
        if coin.empty: return None
        asset_type = self.df[self.df["symbol"]==symbol.upper()]["asset_type"].iloc[0] \
            if "asset_type" in self.df.columns else "CRYPTO"
        if asset_type != "CRYPTO": return None

        w_start, w_end = pd.to_datetime(window_start), pd.to_datetime(window_end)
        pre_window = coin[coin["date"] < w_start]
        if not pre_window.empty:
            cycle_type = "FULL"
        elif confirmed_bottom is not None:
            pre_bottom = coin[coin["date"] < pd.to_datetime(confirmed_bottom)]
            cycle_type = "PARTIAL" if not pre_bottom.empty else "LAUNCHED"
        else:
            cycle_type = "PARTIAL"

        window = coin[(coin["date"] >= w_start) & (coin["date"] <= w_end)]
        if window.empty or len(window) < 30: return None
        high_idx   = window["close"].idxmax()
        high_price = float(window.loc[high_idx,"close"])
        high_date  = window.loc[high_idx,"date"]
        if high_price <= 0: return None
        pre_high = window[window["date"] <= high_date]
        if pre_high.empty: return None
        low_idx   = pre_high["close"].idxmin()
        low_price = float(pre_high.loc[low_idx,"close"])
        low_date  = pre_high.loc[low_idx,"date"]
        if low_price <= 0 or high_price <= low_price * 1.05: return None
        return {"cycle_type":cycle_type,"low_price":round(low_price,8),"low_date":low_date,
                "high_price":round(high_price,8),"high_date":high_date}

    def calc_drawdown(self, symbol: str, window_start: str,
                       window_end: str, confirmed_bottom: str = None) -> float:
        """
        Calculate the BEAR MARKET drawdown — how much the coin dropped
        from its pre-cycle peak down to the cycle bottom (low_date).

        This is what BCB measured: the % drop during the bear market
        leading INTO the cycle, not the cycle's own peak-to-trough.

        Formula: (pre_cycle_peak - cycle_low) / pre_cycle_peak * 100

        For LAUNCHED coins (no pre-cycle history), falls back to measuring
        the drop from the coin's own first recorded high to its cycle low.
        """
        extremes = self.get_cycle_extremes(symbol, window_start, window_end, confirmed_bottom)
        if extremes is None:
            return None

        low_price = extremes["low_price"]
        low_date  = extremes["low_date"]

        coin = self.df[self.df["symbol"] == symbol.upper()].sort_values("date")

        # For FULL coins — find the peak BEFORE the cycle window started
        # This is the pre-bear-market peak we're measuring the drawdown from
        w_start  = pd.to_datetime(window_start)
        pre_cycle = coin[coin["date"] < low_date]

        if not pre_cycle.empty:
            pre_peak = pre_cycle["close"].max()
            if pre_peak > 0 and pre_peak > low_price:
                return round(((pre_peak - low_price) / pre_peak) * 100, 2)

        # Fallback — use cycle high to low (for coins with no pre-cycle data)
        h = extremes["high_price"]
        return round(((h - low_price) / h) * 100, 2) if h > 0 else None

    def calc_momentum_90d(self, symbol: str, as_of_date) -> float:
        coin     = self.df[self.df["symbol"] == symbol.upper()].sort_values("date")
        m_date   = pd.to_datetime(as_of_date)
        ago_date = m_date - timedelta(days=90)
        now_row  = coin[coin["date"] <= m_date].tail(1)
        ago_row  = coin[coin["date"] <= ago_date].tail(1)
        if now_row.empty or ago_row.empty: return 0.0
        return pct_change(ago_row.iloc[0]["close"], now_row.iloc[0]["close"])

    def get_market_cap_rank(self, symbol: str, as_of_date) -> int:
        if "marketcap" not in self.df.columns: return 999
        m_date = pd.to_datetime(as_of_date)
        snap   = self.df[self.df["date"] <= m_date].sort_values("date")
        latest = snap.groupby("symbol").last().reset_index()
        latest = latest[latest["marketcap"].notna() & (latest["marketcap"]>0)]
        latest = latest.sort_values("marketcap", ascending=False).reset_index(drop=True)
        row    = latest[latest["symbol"] == symbol.upper()]
        return int(row.index[0]) + 1 if not row.empty else 999

    def calc_inflation_historical(self, symbol: str, as_of_date,
                                   cycle_type: str = "FULL") -> float:
        """
        Calculate annualized supply inflation from CoinGecko Pro supply data.

        For FULL coins: compares circulating_supply 365 days ago vs at as_of_date.
        Standard 1-year window — consistent with BCB's methodology.

        For LAUNCHED coins: the standard 365-day window fails because the coin
        hasn't existed that long. Instead uses a progressive fallback:
          1. Try 365 days (full year)
          2. Try 180 days and annualize (x2)
          3. Try 90 days and annualize (x4)
          4. Try 60 days and annualize (x6)
          5. Try 30 days and annualize (x12)
          6. Try all available data and annualize proportionally
        This gives meaningful inflation estimates even for very new coins.

        Returns -1.0 if no supply data available at all.
        """
        coin = self.df[self.df["symbol"] == symbol.upper()].sort_values("date")
        if "circulating_supply" not in coin.columns:
            return -1.0

        m_date   = pd.to_datetime(as_of_date)
        now_row  = coin[coin["date"] <= m_date].dropna(
            subset=["circulating_supply"]).tail(1)
        if now_row.empty:
            return -1.0
        s_now = float(now_row.iloc[0]["circulating_supply"])
        if s_now <= 0:
            return -1.0

        # Determine lookback windows to try based on cycle type
        if cycle_type == "LAUNCHED":
            windows = [365, 180, 90, 60, 30, 14]
        else:
            windows = [365]  # FULL coins — standard 1-year only

        for days in windows:
            ago_date = m_date - timedelta(days=days)
            ago_row  = coin[coin["date"] <= ago_date].dropna(
                subset=["circulating_supply"]).tail(1)
            if ago_row.empty:
                continue
            s_ago = float(ago_row.iloc[0]["circulating_supply"])
            if s_ago <= 0:
                continue
            raw_change = (s_now - s_ago) / s_ago
            # Annualize if using shorter window
            annualized = raw_change * (365 / days) * 100
            return round(annualized, 2)

        # Final fallback — use all available history and annualize
        all_supply = coin[coin["date"] <= m_date].dropna(
            subset=["circulating_supply"])
        if len(all_supply) < 2:
            return -1.0
        s_first   = float(all_supply.iloc[0]["circulating_supply"])
        first_date = all_supply.iloc[0]["date"]
        days_avail = max((m_date - pd.to_datetime(first_date)).days, 1)
        if s_first <= 0:
            return -1.0
        raw_change = (s_now - s_first) / s_first
        annualized = raw_change * (365 / days_avail) * 100
        return round(annualized, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # Pro metrics at cycle entry date
    # ─────────────────────────────────────────────────────────────────────────
    def calc_dev_at_date(self, symbol: str, as_of_date) -> dict:
        """Dev activity, user activity, whale tx at as_of_date from Santiment historical."""
        if symbol not in self.sant_hist:
            return {"dev_activity":0.0,"user_activity":0.0,"whale_tx":0.0}
        df     = self.sant_hist[symbol]
        target = pd.to_datetime(as_of_date)
        before = df[df["date"] <= target].tail(30)   # 30-day window ending at entry
        if before.empty:
            return {"dev_activity":0.0,"user_activity":0.0,"whale_tx":0.0}

        # user_activity = daily active addresses (free proxy for on-chain usage)
        # stored as "user_activity" in new free-tier fetch
        # falls back to "tx_volume" for old cache files
        if "user_activity" in before.columns:
            user_val = round(before["user_activity"].mean(), 2)
        elif "tx_volume" in before.columns:
            user_val = round(before["tx_volume"].mean(), 2)
        else:
            user_val = 0.0

        return {
            "dev_activity":  round(before["dev_activity"].mean(), 2),
            "user_activity": user_val,
            "whale_tx":      round(before["whale_tx"].sum(), 0)
                             if "whale_tx" in before.columns else 0.0,
        }

    def calc_tvl_at_date(self, symbol: str, as_of_date) -> float:
        """TVL at as_of_date from DeFiLlama historical cache."""
        if symbol not in self.tvl_cache: return 0.0
        df     = self.tvl_cache[symbol]
        target = pd.to_datetime(as_of_date)
        before = df[df["date"] <= target]
        return float(before.iloc[-1]["tvl_usd"]) if not before.empty else 0.0

    def calc_sentiment_at_date(self, symbol: str, as_of_date) -> dict:
        """Galaxy score and sentiment at as_of_date from LunarCrush historical."""
        if symbol not in self.lc_hist:
            return {"galaxy_score":0.0,"sentiment":0.0,"social_volume":0.0}
        df     = self.lc_hist[symbol]
        target = pd.to_datetime(as_of_date)
        before = df[df["date"] <= target].tail(7)   # 7-day avg at entry
        if before.empty:
            return {"galaxy_score":0.0,"sentiment":0.0,"social_volume":0.0}
        return {
            "galaxy_score":  round(before["galaxy_score"].mean(), 2),
            "sentiment":     round(before.get("sentiment", pd.Series([0])).mean(), 2),
            "social_volume": round(before.get("social_volume", pd.Series([0])).mean(), 2),
        }

    def get_devreport_rank(self, symbol: str) -> dict:
        """DeveloperReport full-time and total dev counts."""
        if self.devreport.empty or symbol not in self.devreport["symbol"].values:
            return {"fulltime_devs":0,"total_devs":0,"yoy_dev_growth":0.0}
        row = self.devreport[self.devreport["symbol"] == symbol].iloc[0]
        return {
            "fulltime_devs":  int(row.get("fulltime_devs", 0)),
            "total_devs":     int(row.get("total_devs", 0)),
            "yoy_dev_growth": float(row.get("yoy_dev_growth", 0)),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # run_cycle + run_all_cycles
    # ─────────────────────────────────────────────────────────────────────────
    def run_cycle(self, cycle: tuple, confirmed_bottom: str = None) -> pd.DataFrame:
        """
        Run backtester for one cycle — all pro metrics collected at low_date.
        """
        window_start, window_end, label = cycle
        print(f"\n  Running cycle: {label} ({window_start} → {window_end})"
              + (f"  [bottom: {confirmed_bottom}]" if confirmed_bottom else ""))

        if "asset_type" in self.df.columns:
            crypto_df = self.df[self.df["asset_type"] == "CRYPTO"]
        else:
            crypto_df = self.df
        symbols = crypto_df["symbol"].unique()
        rows, skipped = [], 0

        for sym in symbols:
            extremes = self.get_cycle_extremes(sym, window_start, window_end, confirmed_bottom)
            if extremes is None:
                skipped += 1; continue

            low_price  = extremes["low_price"]
            low_date   = extremes["low_date"]
            high_price = extremes["high_price"]
            high_date  = extremes["high_date"]
            cycle_type = extremes["cycle_type"]

            # ── Metrics at cycle entry (low_date) ─────────────────────────────
            ret       = pct_change(low_price, high_price)
            drawdown  = self.calc_drawdown(sym, window_start, window_end, confirmed_bottom)
            inflation = self.calc_inflation_historical(sym, low_date,
                                                       cycle_type=cycle_type)
            momentum  = self.calc_momentum_90d(sym, low_date)
            mc_rank   = self.get_market_cap_rank(sym, low_date)
            tvl       = self.calc_tvl_at_date(sym, low_date)
            sant      = self.calc_dev_at_date(sym, low_date)
            sent      = self.calc_sentiment_at_date(sym, low_date)
            devr      = self.get_devreport_rank(sym)

            # Leverage at cycle entry (Binance Futures — free)
            lev = DataLoaderPro().get_leverage_at_date(sym, low_date, self.leverage_cache) \
                if self.leverage_cache else {
                    "open_interest_usd":0.0,"oi_to_mcap_pct":0.0,
                    "funding_rate_30d_avg":0.0,"funding_extreme_long":False,
                    "funding_extreme_short":False,"liq_30d_prior_usd":0.0}

            # Leverage at cycle EXIT (high_date) — did leverage peak at the top?
            lev_exit = DataLoaderPro().get_leverage_at_date(sym, high_date, self.leverage_cache) \
                if self.leverage_cache else {
                    "open_interest_usd":0.0,"funding_rate_30d_avg":0.0,
                    "funding_extreme_long":False,"funding_extreme_short":False}

            # ATH check
            coin_hist = self.df[self.df["symbol"] == sym].sort_values("date")
            pre_cycle = coin_hist[coin_hist["date"] < low_date]
            prev_ath  = pre_cycle["close"].max() if not pre_cycle.empty else low_price
            hit_ath   = 1 if high_price > prev_ath else 0

            # Days since launch at entry
            first_date  = coin_hist["date"].min() if not coin_hist.empty else low_date
            days_since  = (pd.to_datetime(low_date) - first_date).days

            # Exchange token flag
            is_exch = self.df[self.df["symbol"]==sym]["exchange_token"].iloc[0] \
                if "exchange_token" in self.df.columns and len(self.df[self.df["symbol"]==sym])>0 else False

            # ── LAUNCHED coin specific metrics ────────────────────────────────
            launch_price        = None
            launch_drawdown_pct = None
            launch_to_ath_pct   = None
            days_launch_to_low  = None

            if cycle_type == "LAUNCHED" and not coin_hist.empty:
                l_price = float(coin_hist.iloc[0]["close"])
                l_date  = coin_hist.iloc[0]["date"]
                launch_price = l_price
                if l_price > 0 and low_price < l_price:
                    launch_drawdown_pct = round(((l_price - low_price) / l_price) * 100, 2)
                else:
                    launch_drawdown_pct = 0.0
                if l_price > 0:
                    launch_to_ath_pct = round(((high_price - l_price) / l_price) * 100, 2)
                days_launch_to_low = (pd.to_datetime(low_date) - l_date).days

            rows.append({
                "cycle":              label,
                "symbol":             sym,
                "cycle_type":         cycle_type,
                "exchange_token":     bool(is_exch),
                "low_date":           low_date.date(),
                "low_price":          low_price,
                "high_date":          high_date.date(),
                "high_price":         high_price,
                "return_pct":         ret,
                "hit_new_ath":        hit_ath,
                "drawdown_pct":       drawdown,
                "inflation_pct":      inflation,
                "momentum_90d":       momentum,
                "mc_rank":            mc_rank,
                "tvl_at_entry":       round(tvl, 2),
                "dev_activity_30d":   sant["dev_activity"],
                "user_activity_30d":  sant["user_activity"],
                "whale_tx_30d":       sant["whale_tx"],
                "galaxy_score_at_entry": sent["galaxy_score"],
                "sentiment_at_entry":    sent["sentiment"],
                "social_vol_at_entry":   sent["social_volume"],
                "fulltime_devs":      devr["fulltime_devs"],
                "total_devs":         devr["total_devs"],
                "yoy_dev_growth":     devr["yoy_dev_growth"],
                "days_since_launch":  days_since,
                # LAUNCHED-specific metrics (None for FULL/PARTIAL coins)
                "launch_price":        round(launch_price, 8) if launch_price else None,
                "launch_drawdown_pct": launch_drawdown_pct,
                "launch_to_ath_pct":   launch_to_ath_pct,
                "days_launch_to_low":  days_launch_to_low,
                # Leverage at cycle ENTRY
                "oi_at_entry_usd":        lev["open_interest_usd"],
                "oi_to_mcap_at_entry":    lev["oi_to_mcap_pct"],
                "funding_rate_at_entry":  lev["funding_rate_30d_avg"],
                "funding_extreme_long_entry":  lev["funding_extreme_long"],
                "funding_extreme_short_entry": lev["funding_extreme_short"],
                # Leverage at cycle EXIT
                "oi_at_exit_usd":         lev_exit["open_interest_usd"],
                "funding_rate_at_exit":   lev_exit["funding_rate_30d_avg"],
                "funding_extreme_long_exit": lev_exit["funding_extreme_long"],
            })

        full_c     = sum(1 for r in rows if r["cycle_type"]=="FULL")
        partial_c  = sum(1 for r in rows if r["cycle_type"]=="PARTIAL")
        launched_c = sum(1 for r in rows if r["cycle_type"]=="LAUNCHED")
        print(f"  Processed {len(rows)} coins (FULL:{full_c} PARTIAL:{partial_c} "
              f"LAUNCHED:{launched_c}), skipped {skipped}")
        return pd.DataFrame(rows)

    def run_all_analyses(self, results_df: pd.DataFrame,
                          print_tables: bool = True) -> dict:
        """
        Run all three analyses (A, B, C) and save separate CSV for each.
        Returns dict: {"A": df, "B": df, "C": df}
        """
        print_section("MODULE 3 PRO — METRIC SCORES (THREE ANALYSES)")
        output = {}
        labels = {
            "A": "FULL coins only — bear market survivors",
            "B": "LAUNCHED coins only — new cycle entrants",
            "C": "FULL + LAUNCHED combined — real-world portfolio view",
        }
        for analysis in ["A","B","C"]:
            print(f"\n  {'─'*65}")
            print(f"  Analysis {analysis} — {labels[analysis]}")
            print(f"  {'─'*65}")
            df = self.score_metrics(results_df, print_tables=print_tables,
                                    analysis=analysis)
            if not df.empty:
                fname = f"m3_metric_scores_{analysis}.csv"
                df.to_csv(fname, index=False)
                print(f"  ✅ Saved {fname}")
            output[analysis] = df
        return output

    def run_all_cycles(self, confirmed_cycles: list = None,
                       discovery_df: pd.DataFrame = None) -> pd.DataFrame:
        """Run all cycles with confirmed_bottom from Module 8."""
        print_section("MODULE 3 PRO — HISTORICAL BACKTESTER")
        cycles = confirmed_cycles if confirmed_cycles else BULL_CYCLES_SEARCH
        all_results = []
        for cycle in cycles:
            window_start, window_end, label = cycle
            confirmed_bottom = None
            if discovery_df is not None and not discovery_df.empty:
                cyc_disc = discovery_df[
                    (discovery_df["cycle"]==label) & (discovery_df["cycle_type"]=="FULL")]
                if not cyc_disc.empty:
                    confirmed_bottom = str(pd.to_datetime(cyc_disc["low_date"]).min().date())
            cycle_df = self.run_cycle(cycle, confirmed_bottom=confirmed_bottom)
            if not cycle_df.empty: all_results.append(cycle_df)
        if not all_results: return pd.DataFrame()
        return pd.concat(all_results, ignore_index=True)

    def score_metrics(self, results_df: pd.DataFrame,
                       cycle_types: list = None,
                       print_tables: bool = True,
                       exclude_incomplete: bool = True,
                       analysis: str = "A") -> pd.DataFrame:
        """
        Per-cycle metric group performance. Three analysis modes:

        Analysis A (default) — FULL coins only.
            BCB original basis. drawdown = bear market recovery.
            Most reliable for threshold derivation.

        Analysis B — LAUNCHED coins only.
            Uses launch_to_ath_pct and launch_drawdown_pct columns.
            Tests which metrics predicted performance for new coins.

        Analysis C — FULL + LAUNCHED combined.
            Real-world portfolio view — all available coins at cycle bottom.

        exclude_incomplete — excludes 2028 Cycle from cross-cycle averages.
        """
        if results_df.empty:
            return pd.DataFrame()

        if analysis == "A":
            cycle_types = ["FULL"]
        elif analysis == "B":
            cycle_types = ["LAUNCHED"]
        elif analysis == "C":
            cycle_types = ["FULL","PARTIAL","LAUNCHED"]
        else:
            cycle_types = cycle_types or ["FULL"]

        if "cycle_type" in results_df.columns:
            results_df = results_df[results_df["cycle_type"].isin(cycle_types)]
        if results_df.empty:
            print(f"  WARNING: no rows match analysis {analysis} filter")
            return pd.DataFrame()

        print(f"  Analysis {analysis}: {len(results_df)} coins "
              f"({', '.join(cycle_types)})")

        # For cross-cycle averages, exclude incomplete cycles
        research_df = results_df[results_df["cycle"].isin(RESEARCH_CYCLES)] \
            if exclude_incomplete else results_df


        rows = []
        def add_group(cycle, label, sub):
            if sub.empty: return
            rets   = sub["return_pct"].dropna()
            sharpe = (rets.mean()/rets.std()) if rets.std()>0 else 0
            rows.append({"cycle":cycle,"metric_group":label,"coin_count":len(sub),
                "avg_return_pct":round(rets.mean(),2),"median_return_pct":round(rets.median(),2),
                "pct_hit_ath":round(sub["hit_new_ath"].mean()*100,2) if "hit_new_ath" in sub else 0,
                "risk_adj_return":round(sharpe,4),
                "best_performer":sub.loc[sub["return_pct"].idxmax(),"symbol"] if not sub.empty else "",
                "worst_performer":sub.loc[sub["return_pct"].idxmin(),"symbol"] if not sub.empty else ""})

        for cycle, grp in results_df.groupby("cycle"):
            cycle_rows_start = len(rows)

            # Market Cap groups
            for rc, lbl in [(20,"Top 20 MC"),(50,"Top 50 MC"),(100,"Top 100 MC")]:
                add_group(cycle, lbl, grp[grp["mc_rank"]<=rc])
            # Drawdown groups
            for dd, lbl in [(91,"Drawdown <91%"),(94,"Drawdown <94%"),(96,"Drawdown <96%")]:
                add_group(cycle, lbl, grp[grp["drawdown_pct"]<=dd])
            # Inflation groups
            for lo,hi,lbl in [(0,2.5,"Inflation 0-2.5%"),(2.5,6,"Inflation 2.5-6%"),
                               (6,15,"Inflation 6-15%"),(10,15,"Inflation 10-15% (BCB sweet spot)"),
                               (15,22,"Inflation 15-22%"),(22,999,"Inflation >22% (excluded)")]:
                add_group(cycle, lbl, grp[(grp["inflation_pct"]>=lo)&(grp["inflation_pct"]<hi)&(grp["inflation_pct"]>=0)])
            # Momentum groups
            for mm, lbl in [(0,"Momentum >0%"),(50,"Momentum >50%")]:
                add_group(cycle, lbl, grp[grp["momentum_90d"]>=mm])
            # Dev activity groups (pro)
            if "dev_activity_30d" in grp.columns and grp["dev_activity_30d"].gt(0).any():
                sorted_dev = grp.sort_values("dev_activity_30d", ascending=False)
                for top_n, lbl in [(10,"Top 10 Dev Activity"),(20,"Top 20 Dev Activity")]:
                    add_group(cycle, lbl, sorted_dev.head(top_n))
            # TVL groups (pro)
            if "tvl_at_entry" in grp.columns and grp["tvl_at_entry"].gt(0).any():
                for tvl_min, lbl in [(1e6,"TVL >$1M"),(1e7,"TVL >$10M"),(1e8,"TVL >$100M"),(1e9,"TVL >$1B")]:
                    add_group(cycle, lbl, grp[grp["tvl_at_entry"]>=tvl_min])
            # Whale groups (pro)
            if "whale_tx_30d" in grp.columns and grp["whale_tx_30d"].gt(0).any():
                for wh, lbl in [(50,"Whale Tx >50"),(100,"Whale Tx >100"),(500,"Whale Tx >500")]:
                    add_group(cycle, lbl, grp[grp["whale_tx_30d"]>=wh])
            # Exchange token filter
            if "exchange_token" in grp.columns:
                add_group(cycle, "US Accessible (no exchange tokens)", grp[~grp["exchange_token"]])

            # ── LAUNCHED coin specific groups (Analysis B and C) ──────────────
            launched_grp = grp[grp["cycle_type"] == "LAUNCHED"]
            if not launched_grp.empty:
                # Launch-to-ATH return — total return from first price to cycle peak
                if "launch_to_ath_pct" in launched_grp.columns:
                    sub = launched_grp[launched_grp["launch_to_ath_pct"].notna()]
                    if not sub.empty:
                        add_group(cycle, "LAUNCHED: Launch-to-ATH return", sub)

                # Launch drawdown — did coins that dropped after launch recover harder?
                if "launch_drawdown_pct" in launched_grp.columns:
                    for dd_min, lbl in [
                        (50,  "LAUNCHED: Dropped >50% after launch"),
                        (70,  "LAUNCHED: Dropped >70% after launch"),
                        (90,  "LAUNCHED: Dropped >90% after launch"),
                    ]:
                        sub = launched_grp[launched_grp["launch_drawdown_pct"] >= dd_min]
                        if not sub.empty:
                            add_group(cycle, lbl, sub)

                # Speed to bottom — did coins that bottomed quickly outperform?
                if "days_launch_to_low" in launched_grp.columns:
                    for days_max, lbl in [
                        (30,  "LAUNCHED: Bottom within 30 days"),
                        (90,  "LAUNCHED: Bottom within 90 days"),
                        (180, "LAUNCHED: Bottom within 180 days"),
                    ]:
                        sub = launched_grp[
                            launched_grp["days_launch_to_low"].notna() &
                            (launched_grp["days_launch_to_low"] <= days_max)
                        ]
                        if not sub.empty:
                            add_group(cycle, lbl, sub)

            # Print per-cycle table
            if print_tables:
                cycle_df   = pd.DataFrame(rows[cycle_rows_start:])
                coin_count = len(grp)
                print(f"\n  {'─'*65}")
                print(f"  {cycle}  ({coin_count} {'/'.join(cycle_types)} coins)")
                print(f"  {'─'*65}")
                if not cycle_df.empty:
                    print(cycle_df[["metric_group","coin_count","avg_return_pct",
                                    "median_return_pct","pct_hit_ath","best_performer"]].to_string(index=False))

        result_df = pd.DataFrame(rows)
        if print_tables and not result_df.empty:
            # Exclude incomplete cycles from cross-cycle average
            research_result = result_df[result_df["cycle"].isin(RESEARCH_CYCLES)] \
                if exclude_incomplete else result_df
            print(f"\n  {'─'*65}")
            print(f"  CROSS-CYCLE AVERAGE (completed cycles only — excludes 2028)")
            print(f"  {'─'*65}")
            if not research_result.empty:
                summary = (research_result.groupby("metric_group")
                           [["avg_return_pct","median_return_pct",
                             "pct_hit_ath","risk_adj_return"]]
                           .mean().sort_values("avg_return_pct", ascending=False))
                print(summary.to_string())
        return result_df


# =============================================================================
# MODULE 5 — METRIC LEADERBOARDS PRO
# =============================================================================

class MetricLeaderboardsPro:
    """
    Pro edition leaderboards. All free metrics plus:
      - Dev activity leaderboard (Santiment Pro)
      - TVL leaderboard (DeFiLlama)
      - Whale activity leaderboard (Santiment Pro)
      - Sentiment leaderboard (LunarCrush Pro)
      - MULTI_SIGNAL leaderboard
      - Exchange token filtered variant
    """

    def __init__(self, backtest_results: pd.DataFrame):
        self.results = backtest_results

    def top_n_by_metric(self, cycle: str, metric: str, ascending: bool,
                         top_n: int = 20, filter_fn=None,
                         label: str = None) -> pd.DataFrame:
        df = self.results[self.results["cycle"] == cycle].copy()
        if filter_fn: df = df[filter_fn(df)]
        df = df.sort_values(metric, ascending=ascending).head(top_n)
        df["selection_metric"] = metric
        df["selection_label"]  = label if label else metric
        df["selection_rank"]   = range(1, len(df)+1)
        return df

    def build_all_leaderboards(self, top_n: int = 20,
                                confirmed_cycles: list = None) -> pd.DataFrame:
        print_section("MODULE 5 PRO — METRIC LEADERBOARDS")
        all_boards = []
        cycles = confirmed_cycles if confirmed_cycles else BULL_CYCLES_SEARCH

        for window_start, window_end, label in cycles:
            cyc = label
            if cyc not in self.results["cycle"].values: continue
            print(f"\n  Building leaderboards for: {cyc}")

            boards = [
                self.top_n_by_metric(cyc, "mc_rank", True, top_n,
                                     label="market_cap_rank"),
                self.top_n_by_metric(cyc, "drawdown_pct", True, top_n,
                                     lambda d: d["drawdown_pct"].notna(),
                                     label="shallowest_drawdown"),
                self.top_n_by_metric(cyc, "drawdown_pct", False, top_n,
                                     lambda d: d["drawdown_pct"].notna(),
                                     label="deepest_drawdown"),
                self.top_n_by_metric(cyc, "inflation_pct", True, top_n,
                                     lambda d: d["inflation_pct"] >= 0,
                                     label="lowest_inflation"),
                self.top_n_by_metric(cyc, "momentum_90d", False, top_n,
                                     label="best_momentum"),
            ]

            if "dev_activity_30d" in self.results.columns and self.results["dev_activity_30d"].gt(0).any():
                boards.append(self.top_n_by_metric(cyc, "dev_activity_30d", False, top_n,
                                                    label="top_dev_activity"))
            if "tvl_at_entry" in self.results.columns and self.results["tvl_at_entry"].gt(0).any():
                boards.append(self.top_n_by_metric(cyc, "tvl_at_entry", False, top_n,
                                                    lambda d: d["tvl_at_entry"].gt(0),
                                                    label="highest_tvl"))
            if "whale_tx_30d" in self.results.columns and self.results["whale_tx_30d"].gt(0).any():
                boards.append(self.top_n_by_metric(cyc, "whale_tx_30d", False, top_n,
                                                    label="most_whale_activity"))
            if "galaxy_score_at_entry" in self.results.columns and self.results["galaxy_score_at_entry"].gt(0).any():
                boards.append(self.top_n_by_metric(cyc, "galaxy_score_at_entry", False, top_n,
                                                    label="highest_sentiment"))
            if "fulltime_devs" in self.results.columns and self.results["fulltime_devs"].gt(0).any():
                boards.append(self.top_n_by_metric(cyc, "fulltime_devs", False, top_n,
                                                    label="most_fulltime_devs"))

            # LAUNCHED coins — launch-to-ATH leaderboard
            if "launch_to_ath_pct" in self.results.columns:
                launched = self.results[
                    (self.results["cycle"]      == cyc) &
                    (self.results["cycle_type"] == "LAUNCHED") &
                    (self.results["launch_to_ath_pct"].notna())
                ].sort_values("launch_to_ath_pct", ascending=False).head(top_n).copy()
                if not launched.empty:
                    launched["selection_metric"] = "launch_to_ath_pct"
                    launched["selection_label"]  = "launched_best_return"
                    launched["selection_rank"]   = range(1, len(launched)+1)
                    boards.append(launched)

            boards = [b for b in boards if b is not None and not b.empty]
            for b in boards:
                b["leaderboard_cycle"] = cyc
                all_boards.append(b)

        if not all_boards: return pd.DataFrame()
        result = pd.concat(all_boards, ignore_index=True)
        result["leaderboard_summary"] = result.apply(
            lambda r: f"{r['selection_label']} | Rank {r['selection_rank']} | "
                      f"Return: {r['return_pct']}% | ATH: {'YES' if r.get('hit_new_ath') else 'NO'}", axis=1)
        return result



# =============================================================================
# MODULE 6 — SCORING MODEL PRO
# =============================================================================

class ScoringModelPro:
    """
    Pro edition scoring model.
    All weights auto-derived from Module 7 correlation study.
    All thresholds replaced by data-derived optimal values.
    New additions:
      - Exchange token flag
      - New coin inflation exemption
      - DeveloperReport cross-reference (MULTI_DEV_CONFIRMED flag)
      - NFT activity flag
      - MULTI_SIGNAL bonus — counts top-20 list appearances
      - Historical pro metrics used for drawdown/dev scoring
    """

    # Default weights — overridden by Module 7 correlation study
    # Weights derived from Module 4 correlation study + Module 7 backtest validation
    # Key findings:
    #   - Drawdown: strongest predictor (0.28 corr, 85% ATH hit rate for shallowest)
    #   - Galaxy Score: #2 predictor (0.23 corr) — moved from bonus to core weight
    #   - Momentum: #3 predictor (0.20 corr) — moved from bonus to core weight
    #   - Dev Activity: module 7 showed top dev coins underperformed — reduced
    #   - TVL: worst performing strategy in module 7 backtest — reduced
    #   - Liq Risk: no historical data yet — removed until Coinglass history available
    WEIGHTS = {
        "drawdown":       35,   # was 25 — strongest signal, confirmed by module 7
        "galaxy_score":   20,   # was bonus only — #2 predictor, now core weight
        "momentum":       15,   # was bonus only — #3 predictor, now core weight
        "dev_activity":   10,   # was 25 — reduced, module 7 showed top dev underperforms
        "inflation":      10,   # was 20 — weak signal (0.11 corr), reduced
        "user_activity":   5,   # was 10 — moderate signal, sparse data
        "tvl":             5,   # was 10 — worst strategy in module 7, reduced
        "liq_risk":        0,   # was 10 — no historical data, removed for now
    }

    def __init__(self, backtest_scores: pd.DataFrame = None,
                 threshold_overrides: dict = None):
        if threshold_overrides:
            THRESHOLD_OVERRIDES.update({k:v for k,v in threshold_overrides.items() if v is not None})
        if backtest_scores is not None and not backtest_scores.empty:
            self._tune_weights(backtest_scores)

    def _tune_weights(self, scores: pd.DataFrame):
        """Auto-tune weights from Module 7 correlation study results."""
        if "m4_metric_correlations.csv" in os.listdir("."):
            try:
                corr_df = pd.read_csv("m4_metric_correlations.csv")
                cross = corr_df.groupby("metric")["composite_signal"].mean()
                total = cross.sum() or 1
                total_pts = sum(self.WEIGHTS.values())
                metric_to_weight = {
                    "dev_activity_30d":"dev_activity","drawdown_pct":"drawdown",
                    "inflation_pct":"inflation","user_activity_30d":"user_activity",
                    "tvl_at_entry":"tvl","galaxy_score_at_entry":"liq_risk",
                }
                for metric, wkey in metric_to_weight.items():
                    if metric in cross.index:
                        self.WEIGHTS[wkey] = max(5, round((cross[metric]/total)*total_pts))
                print(f"  [Module 6 Pro] Weights from correlation study: {self.WEIGHTS}")
                return
            except Exception as e:
                print(f"  WARNING: could not load correlation study — {e}")

        # Fallback: tune from backtest results directly
        metric_map = {"drawdown_pct":"drawdown","inflation_pct":"inflation",
                      "momentum_90d":"dev_activity","mc_rank":"user_activity"}
        perf = {}
        for col, wkey in metric_map.items():
            if col in scores.columns:
                corr = scores[col].corr(scores["return_pct"])
                perf[wkey] = abs(corr) if not np.isnan(corr) else 0
        if perf:
            total = sum(perf.values()) or 1
            total_pts = sum(self.WEIGHTS.values())
            for key, sig in perf.items():
                if key in self.WEIGHTS:
                    self.WEIGHTS[key] = max(5, round((sig/total)*total_pts))
            print(f"  [Module 6 Pro] Auto-tuned weights: {self.WEIGHTS}")

    def score_launched_coin(self, row: pd.Series,
                             dev_rank: int = 999,
                             devreport_rank: int = 999) -> dict:
        """
        Dedicated scoring pathway for LAUNCHED coins.
        Based on Analysis B findings — completely different logic from FULL coins.

        FULL coins scored on: how much did they recover from the bear market?
        LAUNCHED coins scored on: what characteristics predicted the biggest
        returns from launch price to cycle ATH?

        Analysis B findings (statistically significant):
          1. Drop After Launch % (+0.3509 corr with low→ATH) — PRIMARY signal
             Coins that dropped harder after launch recovered harder.
             Same principle as FULL coins — deeper dip = bigger bounce.
          2. Low Sentiment at Launch (-0.2134 corr) — SECONDARY signal
             High hype at launch = overvalued = underperforms.
             Low hype at launch = undiscovered = outperforms.

        Pending Santiment:
          - Dev activity (dev_rank) slot ready — currently returns 0
          - Whale activity slot ready — currently returns 0

        Scoring (0-100+):
          launch_drawdown  35 pts  — core signal from Analysis B
          dev_activity     20 pts  — pending Santiment (slot ready)
          inflation        10 pts  — annualized, shorter windows used
          tvl               5 pts  — ecosystem health signal
          sentiment_bonus  +5 max  — INVERSE: low sentiment = higher bonus
          momentum_bonus   +5 max  — standard momentum signal
          whale_bonus      +5 max  — pending Santiment (slot ready)
          devreport_bonus  +5 max  — DeveloperReport confirmation
          multi_signal     +10 max — cross-metric confirmation bonus
        """
        # ── Thresholds ──────────────────────────────────────────────────────────
        max_inf    = get_threshold("max_inflation", 22.0)
        sweet_lo   = get_threshold("inflation_sweet_min", 10.0)
        sweet_hi   = get_threshold("inflation_sweet_max", 19.0)
        mom_thresh = get_threshold("momentum_bonus_threshold", 0.0)
        wh_thresh  = get_threshold("whale_bonus_threshold", 100)
        gs_thresh  = get_threshold("sentiment_full_threshold", 30)

        et_val = row.get("exchange_token_x", row.get("exchange_token", False))
        is_exch_token = bool(et_val) if pd.notna(et_val) else False

        # ── 1. Launch Drawdown Score (35 pts) — PRIMARY SIGNAL ─────────────────
        # Analysis B: coins that dropped MORE after launch had BIGGER recoveries
        # Correlation 0.3509 — strongest predictor for LAUNCHED coins
        launch_dd = row.get("launch_drawdown_pct", 0) or 0
        if launch_dd >= 70:    launch_dd_s = 35    # deep drop — max score
        elif launch_dd >= 50:  launch_dd_s = 28    # significant drop
        elif launch_dd >= 30:  launch_dd_s = 21    # moderate drop
        elif launch_dd >= 15:  launch_dd_s = 14    # mild drop
        elif launch_dd >= 5:   launch_dd_s = 7     # small drop
        else:                  launch_dd_s = 3     # launched and went straight up

        # ── 2. Dev Activity Score (20 pts) — PENDING SANTIMENT ─────────────────
        dev_top_n = get_threshold("dev_top_n_full", 10)
        if dev_rank <= dev_top_n:   dev_s = 20
        elif dev_rank <= 20:        dev_s = 16
        elif dev_rank <= 50:        dev_s = 10
        else:                       dev_s = 4
        # NOTE: dev_rank = 999 until Santiment Pro data is available
        # All LAUNCHED coins get dev_s = 4 until then — will rerun after Santiment

        # ── 3. Inflation Score (10 pts) ─────────────────────────────────────────
        # Uses annualized inflation from shorter windows for new coins
        # BCB's new coin exemption — not harshly penalized for high inflation
        inf = row.get("inflation_pct", -1)
        if inf < 0:            inf_s = 5    # no data — neutral
        elif inf <= sweet_hi:  inf_s = 10   # within sweet spot
        elif inf <= max_inf:   inf_s = 7    # above sweet spot but below hard exclude
        else:                  inf_s = 4    # above 22% — still not excluded for new coins

        # ── 4. TVL Score (5 pts) ────────────────────────────────────────────────
        tvl   = row.get("tvl_usd", 0) or 0
        tvl7d = row.get("tvl_7d_change_pct", 0) or 0
        if tvl > 1e9:    tvl_s = 5
        elif tvl > 1e8:  tvl_s = 4
        elif tvl > 1e7:  tvl_s = 2
        elif tvl > 1e6:  tvl_s = 1
        else:            tvl_s = 0

        # ── 5. Sentiment Bonus (+5 max) — INVERSE SIGNAL ────────────────────────
        # Analysis B: LOW sentiment at launch predicted BETTER returns (-0.2134)
        # Coins launched with less hype were undiscovered and outperformed
        # INVERSE scoring: lower galaxy score = higher bonus
        galaxy = row.get("galaxy_score", 0) or 0
        if galaxy == 0:         sent_bonus = 3    # no data — neutral
        elif galaxy < 30:       sent_bonus = 5    # very low hype — best signal
        elif galaxy < 50:       sent_bonus = 3    # moderate hype
        elif galaxy < gs_thresh:sent_bonus = 1    # some hype
        else:                   sent_bonus = 0    # high hype — worst signal

        # ── 6. Momentum Bonus (+5 max) ──────────────────────────────────────────
        mom = row.get("momentum_90d", 0) or 0
        if mom > 50:             mom_bonus = 5
        elif mom > mom_thresh:   mom_bonus = 3
        elif mom > -10:          mom_bonus = 1
        else:                    mom_bonus = 0

        # ── 7. Whale Bonus (+5 max) — PENDING SANTIMENT ─────────────────────────
        whale = row.get("whale_tx_30d", 0) or 0
        whale_bonus = 5 if whale > 500 else (3 if whale > wh_thresh else 0)
        # NOTE: whale = 0 until Santiment Pro — will rerun after key received

        # ── 8. DeveloperReport Bonus (+5 max) ────────────────────────────────────
        devr_bonus = 5 if devreport_rank <= 10 else (3 if devreport_rank <= 20 else 0)

        # ── 9. MULTI_SIGNAL Bonus (+10 max) ─────────────────────────────────────
        # Counts independent signals pointing the same direction
        multi_count = 0
        if launch_dd      >= 30:    multi_count += 1  # dropped hard after launch
        if dev_rank        <= 20:   multi_count += 1  # strong dev (pending)
        if whale           > wh_thresh: multi_count += 1  # whale activity (pending)
        if tvl             > 1e8:   multi_count += 1  # high TVL ecosystem
        if galaxy > 0 and galaxy < 40: multi_count += 1  # low hype (inverse signal)
        if devreport_rank  <= 20:   multi_count += 1  # DeveloperReport confirmed
        if row.get("nft_active", False): multi_count += 1  # NFT activity
        multi_bonus = min(10, multi_count * 2)

        total = (launch_dd_s + dev_s + inf_s + tvl_s +
                 sent_bonus + mom_bonus + whale_bonus + devr_bonus + multi_bonus)

        # ── Flags ────────────────────────────────────────────────────────────────
        flags = ["NEW_COIN_EXEMPT"]  # always flagged for LAUNCHED coins
        if launch_dd >= 50:         flags.append("DEEP_LAUNCH_DIP")
        if launch_dd >= 30:         flags.append("SIGNIFICANT_LAUNCH_DIP")
        if launch_dd < 5:           flags.append("NO_LAUNCH_DIP")
        if inf > max_inf:           flags.append("HIGH_INFLATION")
        if sweet_lo <= inf <= sweet_hi: flags.append("BCB_SWEET_SPOT")
        if dev_rank <= 10:          flags.append("TOP10_DEV")
        if galaxy > 0 and galaxy < 30:  flags.append("LOW_LAUNCH_HYPE")   # good signal
        if galaxy > 60:             flags.append("HIGH_LAUNCH_HYPE")  # caution signal
        if mom > 0:                 flags.append("POSITIVE_MOMENTUM")
        if whale > wh_thresh:       flags.append("WHALE_ACCUMULATION")
        if multi_count >= 3:        flags.append("MULTI_SIGNAL")
        if tvl > 1e8:               flags.append("HIGH_TVL")
        if is_exch_token:           flags.append("EXCHANGE_TOKEN")

        # ATH candidate rating for LAUNCHED coins
        # 100% ATH hit rate historically — all LAUNCHED coins in bull markets hit ATH
        # Rating reflects MAGNITUDE of expected return, not whether it hits ATH
        ath_candidate = (
            "STRONG"   if launch_dd >= 30 and "HIGH_INFLATION" not in flags else
            "POSSIBLE" if total >= 40 else
            "UNLIKELY"
        )

        return {
            "score_total":             total,
            "score_launch_drawdown":   launch_dd_s,
            "score_dev":               dev_s,
            "score_inflation":         inf_s,
            "score_tvl":               tvl_s,
            "bonus_sentiment":         sent_bonus,
            "bonus_momentum":          mom_bonus,
            "bonus_whale":             whale_bonus,
            "bonus_devreport":         devr_bonus,
            "bonus_multi_signal":      multi_bonus,
            "multi_signal_count":      multi_count,
            "launch_drawdown_pct":     launch_dd,
            "bcb_flags":               "|".join(flags),
            "ath_candidate":           ath_candidate,
            "exchange_token":          is_exch_token,
            "new_coin_exemption":      True,
            "scoring_pathway":         "LAUNCHED",
        }

    def score_coin(self, row: pd.Series, dev_rank: int, user_rank: int,
                   devreport_rank: int = 999) -> dict:
        """
        Score a coin 0-100+. Pro additions:
          - Exchange token flag shown
          - New coin inflation exemption applied
          - DeveloperReport cross-reference
          - MULTI_SIGNAL bonus
          - NFT activity flag
        All thresholds from THRESHOLD_OVERRIDES (data-derived).
        """
        W = self.WEIGHTS

        # ── Thresholds from Module 7 (or BCB defaults) ─────────────────────
        ath_cut    = get_threshold("drawdown_ath_cut", ATH_DRAWDOWN_CUT)
        soft_cut   = get_threshold("drawdown_soft_cut", DRAWDOWN_THRESHOLD)
        excl_cut   = get_threshold("drawdown_exclude", 98.0)
        max_inf    = get_threshold("max_inflation", MAX_INFLATION)
        sweet_lo   = get_threshold("inflation_sweet_min", 10.0)
        sweet_hi   = get_threshold("inflation_sweet_max", 15.0)
        dev_full_n = get_threshold("dev_top_n_full", 10)
        dev_part_n = get_threshold("dev_top_n_partial", 20)
        mom_thresh = get_threshold("momentum_bonus_threshold", 50.0)
        wh_thresh  = get_threshold("whale_bonus_threshold", 100)
        gs_thresh  = get_threshold("sentiment_full_threshold", 70)

        # ── New coin flag ──────────────────────────────────────────────────────
        is_new_coin    = row.get("cycle_type") == "LAUNCHED"
        # Safely read exchange_token — NaN should be treated as False
        et_val = row.get("exchange_token_x", row.get("exchange_token", False))
        is_exch_token  = bool(et_val) if pd.notna(et_val) else False

        # ── Dev Activity score (10 pts) ────────────────────────────────────────
        # Reduced from 25 — module 7 showed top dev coins underperformed
        if dev_rank <= dev_full_n:   dev_s = W["dev_activity"]
        elif dev_rank <= dev_part_n: dev_s = int(W["dev_activity"] * 0.80)
        elif dev_rank <= 50:         dev_s = int(W["dev_activity"] * 0.48)
        else:                        dev_s = int(W["dev_activity"] * 0.20)

        # DeveloperReport cross-reference bonus
        devr_bonus = 5 if devreport_rank <= 10 else (3 if devreport_rank <= 20 else 0)

        # ── Drawdown score (35 pts) ────────────────────────────────────────────
        # Increased from 25 — strongest signal, 85% ATH hit rate for shallowest
        # Negative drawdown = coin is ABOVE its pre-cycle high — already ran,
        # not a bear market accumulation candidate — score very low
        dd = row.get("drawdown_pct")
        if dd is None:         dd_s = int(W["drawdown"] * 0.32)
        elif dd < 0:           dd_s = int(W["drawdown"] * 0.05)  # above prior ATH — penalize
        elif dd < ath_cut:     dd_s = W["drawdown"]              # shallow bear — full score
        elif dd < soft_cut:    dd_s = int(W["drawdown"] * 0.72)
        elif dd < 96:          dd_s = int(W["drawdown"] * 0.40)
        elif dd < excl_cut:    dd_s = int(W["drawdown"] * 0.16)
        else:                  dd_s = 0

        # ── Galaxy Score / Sentiment score (20 pts) ───────────────────────────
        # Moved from bonus to core weight — #2 predictor (0.23 correlation)
        # Uses RELATIVE scoring — compares coin's score to the universe median
        # This handles bear market compression where all scores shift down
        galaxy  = row.get("galaxy_score", 0) or 0
        gs_med  = row.get("galaxy_score_median_universe", gs_thresh) or gs_thresh
        gs_p75  = row.get("galaxy_score_p75_universe",   gs_thresh * 1.3) or gs_thresh * 1.3

        if galaxy >= gs_p75:            gs_s = W["galaxy_score"]         # top 25% — full score
        elif galaxy >= gs_med:          gs_s = int(W["galaxy_score"] * 0.65)  # above median
        elif galaxy >= gs_med * 0.6:    gs_s = int(W["galaxy_score"] * 0.35)  # below median
        elif galaxy > 0:                gs_s = int(W["galaxy_score"] * 0.15)  # low sentiment
        else:                           gs_s = int(W["galaxy_score"] * 0.10)  # no data

        # ── Momentum score (15 pts) ────────────────────────────────────────────
        # Moved from bonus to core weight — #3 predictor (0.20 correlation)
        mom = row.get("momentum_90d", 0) or 0
        if mom > 50:             mom_s = W["momentum"]
        elif mom > mom_thresh:   mom_s = int(W["momentum"] * 0.80)
        elif mom > -10:          mom_s = int(W["momentum"] * 0.50)
        elif mom > -30:          mom_s = int(W["momentum"] * 0.25)
        else:                    mom_s = 0

        # ── Inflation score (10 pts) — new coin exemption applied ────────────
        inf = row.get("inflation_pct", -1)
        if is_new_coin:
            inf_s = int(W["inflation"] * 0.50)
        elif inf < 0:             inf_s = int(W["inflation"] * 0.40)
        elif inf <= 2.5:          inf_s = int(W["inflation"] * 0.60)
        elif inf <= 6:            inf_s = int(W["inflation"] * 0.80)
        elif inf <= sweet_hi:     inf_s = W["inflation"]
        elif inf <= max_inf:      inf_s = int(W["inflation"] * 0.70)
        else:                     inf_s = 0

        # ── User Activity score (5 pts) ────────────────────────────────────────
        if user_rank <= 10:    usr_s = W["user_activity"]
        elif user_rank <= 25:  usr_s = int(W["user_activity"] * 0.70)
        elif user_rank <= 50:  usr_s = int(W["user_activity"] * 0.40)
        else:                  usr_s = int(W["user_activity"] * 0.10)

        # ── TVL score (5 pts) ─────────────────────────────────────────────────
        tvl   = row.get("tvl_usd", 0) or 0
        tvl7d = row.get("tvl_7d_change_pct", 0) or 0
        if tvl > 1e9 and tvl7d > 5:   tvl_s = W["tvl"]
        elif tvl > 5e8:                tvl_s = int(W["tvl"] * 0.70)
        elif tvl > 1e8:                tvl_s = int(W["tvl"] * 0.40)
        else:                          tvl_s = int(W["tvl"] * 0.10)

        # ── Liquidation Risk (0 pts until Coinglass history available) ────────
        liq_s = 0  # removed until historical data available for proper calibration

        # ── Bonuses ────────────────────────────────────────────────────────────
        whale       = row.get("whale_tx_30d", 0) or 0
        whale_bonus = 5 if whale > 500 else (3 if whale > wh_thresh else 0)

        tvl_bonus   = 3 if tvl > 1e9 else (2 if tvl > 1e8 else (1 if tvl > 1e7 else 0))

        # MULTI_SIGNAL — counts independent top-20 list appearances
        multi_count  = 0
        if dev_rank        <= 20: multi_count += 1
        if user_rank       <= 20: multi_count += 1
        if tvl             > 1e8: multi_count += 1
        if whale           > wh_thresh: multi_count += 1
        if galaxy          > gs_thresh: multi_count += 1
        if mom             > 20:  multi_count += 1
        if devreport_rank  <= 20: multi_count += 1
        if row.get("nft_active", False): multi_count += 1
        multi_bonus  = min(10, multi_count * 2)

        total = (dev_s + dd_s + gs_s + mom_s + inf_s + usr_s + tvl_s + liq_s +
                 whale_bonus + tvl_bonus + multi_bonus + devr_bonus)

        # ── Flags ──────────────────────────────────────────────────────────────
        flags = []
        if inf > max_inf and not is_new_coin:  flags.append("HIGH_INFLATION")
        if dd and dd > 96:                     flags.append("DEEP_DRAWDOWN")
        if dev_rank <= dev_full_n:             flags.append("TOP10_DEV")
        if dd and dd < 0:                      flags.append("ABOVE_PRIOR_ATH")   # already ran
        if dd and 0 <= dd < ath_cut:           flags.append("SHALLOW_BEAR")
        if sweet_lo <= inf <= sweet_hi:        flags.append("BCB_SWEET_SPOT")
        if mom > mom_thresh:                   flags.append("POSITIVE_MOMENTUM")
        if mom > 50:                           flags.append("STRONG_MOMENTUM")
        if whale > wh_thresh:                  flags.append("WHALE_ACCUMULATION")
        gs_med = row.get("galaxy_score_median_universe", gs_thresh) or gs_thresh
        gs_p75 = row.get("galaxy_score_p75_universe", gs_thresh*1.3) or gs_thresh*1.3
        if galaxy >= gs_p75:                   flags.append("HIGH_SENTIMENT")
        if galaxy >= gs_med:                   flags.append("RISING_SENTIMENT")
        if multi_count >= 3:                   flags.append("MULTI_SIGNAL")
        if tvl > 1e8:                          flags.append("HIGH_TVL")
        if is_new_coin:                        flags.append("NEW_COIN_EXEMPT")
        if is_exch_token:                      flags.append("EXCHANGE_TOKEN")
        if devreport_rank <= 20:               flags.append("DEVREPORT_CONFIRMED")
        if row.get("nft_active", False):       flags.append("NFT_ACTIVE")

        ath_candidate = (
            "STRONG"   if ("SHALLOW_BEAR" in flags or "TOP10_DEV" in flags)
                          and "HIGH_INFLATION" not in flags else
            "POSSIBLE" if total >= 55 else
            "UNLIKELY"
        )

        return {
            "score_total":             total,
            "score_dev":               dev_s,
            "score_drawdown":          dd_s,
            "score_sentiment":         gs_s,
            "score_momentum":          mom_s,
            "score_inflation":         inf_s,
            "score_user":              usr_s,
            "score_tvl":               tvl_s,
            "score_liq":               liq_s,
            "bonus_whale":             whale_bonus,
            "bonus_tvl":               tvl_bonus,
            "bonus_devreport":         devr_bonus,
            "bonus_multi_signal":      multi_bonus,
            "multi_signal_count":      multi_count,
            "bcb_flags":               "|".join(flags),
            "ath_candidate":           ath_candidate,
            "exchange_token":          is_exch_token,
            "new_coin_exemption":      is_new_coin,
            "scoring_pathway":         "LAUNCHED" if is_new_coin else "FULL",
        }

    def score_all(self, master_df: pd.DataFrame,
                  drawdown_df: pd.DataFrame,
                  devreport_df: pd.DataFrame = None,
                  nft_df: pd.DataFrame = None) -> pd.DataFrame:
        print_section("MODULE 6 PRO — SCORING MODEL")

        # Deduplicate master_df — one row per symbol, keep highest market cap
        if "market_cap" in master_df.columns:
            master_df = master_df.sort_values("market_cap", ascending=False)
        master_df = master_df.drop_duplicates(subset=["symbol"], keep="first")
        print(f"  Input: {len(master_df)} unique coins")

        # Merge drawdown data (deduplicate first)
        if not drawdown_df.empty and "symbol" in drawdown_df.columns:
            dd_merge = drawdown_df[["symbol","drawdown_pct"]].drop_duplicates(
                subset=["symbol"], keep="first")
            master_df = master_df.merge(dd_merge, on="symbol", how="left")

        # Merge NFT activity flag (deduplicate first)
        if nft_df is not None and not nft_df.empty and "symbol" in nft_df.columns:
            nft_merge = nft_df[["symbol","nft_volume_30d","nft_active"]].drop_duplicates(
                subset=["symbol"], keep="first")
            master_df = master_df.merge(nft_merge, on="symbol", how="left")
            master_df["nft_active"] = master_df["nft_active"].fillna(False)

        # Build rank maps
        dev_sorted  = master_df.sort_values("dev_activity_30d",  ascending=False).reset_index(drop=True)
        user_sorted = master_df.sort_values("user_activity_30d", ascending=False).reset_index(drop=True)
        dev_rank_map  = {r["symbol"]: i+1 for i, r in dev_sorted.iterrows()}
        user_rank_map = {r["symbol"]: i+1 for i, r in user_sorted.iterrows()}

        # Compute universe-level galaxy score stats for relative scoring
        # This makes sentiment scoring robust across bull/bear market distributions
        gs_col = "galaxy_score" if "galaxy_score" in master_df.columns else None
        if gs_col:
            gs_vals = master_df[gs_col].replace(0, np.nan).dropna()
            gs_median = float(gs_vals.median()) if not gs_vals.empty else 40.0
            gs_p75    = float(gs_vals.quantile(0.75)) if not gs_vals.empty else 55.0
            gs_p25    = float(gs_vals.quantile(0.25)) if not gs_vals.empty else 25.0
            print(f"  Galaxy score universe stats: "
                  f"median={gs_median:.1f} p25={gs_p25:.1f} p75={gs_p75:.1f}")
            master_df["galaxy_score_median_universe"] = gs_median
            master_df["galaxy_score_p75_universe"]    = gs_p75

        # DeveloperReport rank map
        devr_rank_map = {}
        if devreport_df is not None and not devreport_df.empty:
            dr_sorted = devreport_df.sort_values("fulltime_devs", ascending=False).reset_index(drop=True)
            devr_rank_map = {r["symbol"]: i+1 for i, r in dr_sorted.iterrows()}

        scores = []
        full_count     = 0
        launched_count = 0
        for _, row in master_df.iterrows():
            sym       = row["symbol"]
            dev_rank  = dev_rank_map.get(sym, 999)
            user_rank = user_rank_map.get(sym, 999)
            devr_rank = devr_rank_map.get(sym, 999)

            # Route LAUNCHED coins to dedicated Analysis B scoring pathway
            cycle_type = row.get("cycle_type", "FULL")
            if cycle_type == "LAUNCHED":
                s = self.score_launched_coin(row, dev_rank, devr_rank)
                launched_count += 1
            else:
                s = self.score_coin(row, dev_rank, user_rank, devr_rank)
                full_count += 1

            s["symbol"] = sym
            scores.append(s)

        print(f"  Scoring pathway breakdown:")
        print(f"    FULL pathway:     {full_count} coins")
        print(f"    LAUNCHED pathway: {launched_count} coins")

        scores_df = pd.DataFrame(scores)
        result    = master_df.merge(scores_df, on="symbol", how="left",
                                    suffixes=("","_score"))

        # Safety dedup — one row per symbol after merge
        result = result.drop_duplicates(subset=["symbol"], keep="first")

        # Fix exchange_token column collision — use the original from cg_df
        # not the one from score_coin which may be incorrect
        if "exchange_token_x" in result.columns:
            result["exchange_token"] = result["exchange_token_x"].fillna(False).astype(bool)
            result.drop(columns=["exchange_token_x","exchange_token_y"],
                        errors="ignore", inplace=True)
        elif "exchange_token" not in result.columns:
            result["exchange_token"] = False
        else:
            result["exchange_token"] = result["exchange_token"].fillna(False).astype(bool)

        # Filter to CRYPTO only for ranking
        if "asset_type" in result.columns:
            result = result[result["asset_type"] == "CRYPTO"]

        result = result.sort_values("score_total", ascending=False).reset_index(drop=True)
        result.insert(0, "model_rank", result.index + 1)

        # Assign tier to EVERY coin based on score — no blanks
        def assign_tier(score):
            if score >= 75:   return "TIER 1"
            elif score >= 60: return "TIER 2"
            elif score >= 45: return "TIER 3"
            else:             return "TIER 4"
        result["tier"] = result["score_total"].apply(assign_tier)

        print(f"\n  Scored {len(result)} CRYPTO coins.")

        # Show FULL and LAUNCHED separately
        full_results     = result[result["scoring_pathway"] == "FULL"]     if "scoring_pathway" in result.columns else result
        launched_results = result[result["scoring_pathway"] == "LAUNCHED"] if "scoring_pathway" in result.columns else pd.DataFrame()

        cols = ["model_rank","symbol","score_total","scoring_pathway",
                "bcb_flags","ath_candidate","exchange_token"]
        cols = [c for c in cols if c in result.columns]

        print(f"\n  TOP 10 BCB PRO RANKED (ALL COINS):")
        print(result[cols].head(10).to_string(index=False))

        if not full_results.empty:
            print(f"\n  TOP 10 FULL COINS:")
            print(full_results[cols].head(10).to_string(index=False))

        if not launched_results.empty:
            print(f"\n  TOP 10 LAUNCHED COINS (by launch_drawdown signal):")
            launched_cols = ["model_rank","symbol","score_total",
                             "launch_drawdown_pct","bcb_flags","ath_candidate"]
            launched_cols = [c for c in launched_cols if c in launched_results.columns]
            print(launched_results[launched_cols].head(10).to_string(index=False))

        # US-accessible variant
        if "exchange_token" in result.columns:
            us_result = result[~result["exchange_token"]]
            print(f"\n  TOP 10 US ACCESSIBLE (no exchange tokens):")
            print(us_result[cols].head(10).to_string(index=False))

        # Final cleanup — remove duplicate columns from merges
        result = result.loc[:, ~result.columns.duplicated()]
        print(f"\n  Final output: {len(result)} coins × {len(result.columns)} columns")

        return result


# =============================================================================
# MODULE 7 — CYCLE DASHBOARD PRO
# =============================================================================

class CycleDashboardPro:
    """
    Pro edition cycle dashboard.
    Adds dev activity and TVL comparison groups.
    Adds exchange token filtered variant.
    Uses FULL coins only for historical validation.
    Now includes full Module 6 model backtest — runs actual scoring
    model on historical metrics to validate performance across past cycles.
    """

    def __init__(self, backtest_df: pd.DataFrame, scored_df: pd.DataFrame):
        self.backtest = backtest_df
        self.scored   = scored_df

    def _score_historical_cycle(self, cyc_df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the actual Module 6 ScoringModelPro on historical cycle data.
        Uses metrics at cycle entry (from m3_backtest_results) to score
        each coin exactly as Module 6 would score them live.

        This is the true model backtest — not a proxy formula.
        Returns cyc_df with score_total column added.
        """
        from crypto_platform_pro_v31 import ScoringModelPro, THRESHOLD_OVERRIDES

        df = cyc_df.copy()

        # Map backtest columns to Module 6 input columns
        col_map = {
            "drawdown_pct":          "drawdown_pct",
            "inflation_pct":         "inflation_pct",
            "momentum_90d":          "momentum_90d",
            "mc_rank":               "mc_rank",
            "dev_activity_30d":      "dev_activity_30d",
            "user_activity_30d":     "user_activity_30d",
            "whale_tx_30d":          "whale_tx_30d",
            "tvl_at_entry":          "tvl_usd",
            "galaxy_score_at_entry": "galaxy_score",
        }
        for src, dst in col_map.items():
            if src in df.columns and dst not in df.columns:
                df[dst] = df[src]

        # Fill required columns with defaults if missing
        for col in ["dev_activity_30d","user_activity_30d","whale_tx_30d",
                    "tvl_usd","galaxy_score","liq_24h_usd",
                    "nft_active","momentum_90d"]:
            if col not in df.columns:
                df[col] = 0
        df["nft_active"]     = df["nft_active"].fillna(False)
        df["exchange_token"] = df["exchange_token"].fillna(False).astype(bool) \
            if "exchange_token" in df.columns else False
        df["cycle_type"]     = df["cycle_type"].fillna("FULL") \
            if "cycle_type" in df.columns else "FULL"

        # Build rank maps for dev and user activity
        dev_sorted  = df.sort_values("dev_activity_30d",  ascending=False).reset_index(drop=True)
        user_sorted = df.sort_values("user_activity_30d", ascending=False).reset_index(drop=True)
        dev_rank_map  = {r["symbol"]: i+1 for i, r in dev_sorted.iterrows()}
        user_rank_map = {r["symbol"]: i+1 for i, r in user_sorted.iterrows()}

        model  = ScoringModelPro(threshold_overrides=THRESHOLD_OVERRIDES)
        scores = []
        for _, row in df.iterrows():
            sym       = row["symbol"]
            dev_rank  = dev_rank_map.get(sym, 999)
            user_rank = user_rank_map.get(sym, 999)
            if row.get("cycle_type") == "LAUNCHED":
                s = model.score_launched_coin(row, dev_rank)
            else:
                s = model.score_coin(row, dev_rank, user_rank)
            scores.append({"symbol": sym, "m6_score": s["score_total"],
                           "m6_flags": s["bcb_flags"]})

        scores_df = pd.DataFrame(scores)
        return df.merge(scores_df, on="symbol", how="left")

    def build_model_backtest(self,
                              confirmed_cycles: list = None,
                              top_n: int = 20) -> pd.DataFrame:
        """
        Run the actual Module 6 scoring model on historical cycle data
        and compare performance against benchmarks.

        For each completed research cycle:
          1. Score all FULL coins using their actual metrics at cycle bottom
          2. Select top_n coins by M6 score
          3. Compare returns across THREE portfolios per strategy:
             - Full portfolio (all selected coins)
             - Core portfolio (outliers removed via IQR method)
             - Outlier portfolio (only the statistical outliers)

        IQR Outlier Method:
          Q1 = 25th percentile return
          Q3 = 75th percentile return
          IQR = Q3 - Q1
          Outlier threshold = Q3 + 1.5 * IQR
          Coins above threshold = outliers (the moonshots)
          Coins below threshold = core (the realistic expectation)

        This is the definitive answer to two questions:
          1. Would our model have worked? (full portfolio)
          2. What's the realistic expectation without lucky outliers? (core)
          3. Can we identify the outliers in advance? (outlier portfolio)
        """
        print_section("MODULE 7 — MODEL BACKTEST (Actual M6 Scoring + IQR Analysis)")
        print(f"  Running Module 6 scoring model on historical cycle data...")
        print(f"  THREE portfolios per strategy: Full | Core (no outliers) | Outliers only")
        print(f"  Top {top_n} coins selected per cycle\n")

        cycles = confirmed_cycles if confirmed_cycles else BULL_CYCLES_SEARCH
        rows        = []
        detail_rows = []

        def identify_outliers(sub, ret_col="return_pct"):
            """
            Identify outlier coins using IQR method.
            Returns (core_df, outlier_df, outlier_threshold)
            """
            rets = sub[ret_col].dropna()
            if len(rets) < 4:
                return sub, pd.DataFrame(), np.inf
            q1  = rets.quantile(0.25)
            q3  = rets.quantile(0.75)
            iqr = q3 - q1
            threshold = q3 + 1.5 * iqr
            outliers  = sub[sub[ret_col] > threshold]
            core      = sub[sub[ret_col] <= threshold]
            return core, outliers, round(threshold, 2)

        def summary(sub, group_name, cycle_label, portfolio_type="Combined",
                    ret_col="return_pct", outlier_threshold=None):
            """Build summary stats for a portfolio."""
            rets = sub[ret_col].dropna()
            if rets.empty: return {}
            sharpe = rets.mean() / rets.std() if rets.std() > 0 else 0
            return {
                "cycle":              cycle_label,
                "group":              group_name,
                "portfolio_type":     portfolio_type,
                "coin_count":         len(sub),
                "avg_return":         round(rets.mean(), 2),
                "median_return":      round(rets.median(), 2),
                "q1_return":          round(rets.quantile(0.25), 2),
                "q3_return":          round(rets.quantile(0.75), 2),
                "iqr":                round(rets.quantile(0.75) - rets.quantile(0.25), 2),
                "outlier_threshold":  outlier_threshold,
                "pct_hit_ath":        round(sub["hit_new_ath"].mean()*100, 2)
                                      if "hit_new_ath" in sub else 0,
                "risk_adj_return":    round(sharpe, 4),
                "best_coin":          sub.loc[sub[ret_col].idxmax(), "symbol"],
                "best_return":        round(sub[ret_col].max(), 2),
                "worst_coin":         sub.loc[sub[ret_col].idxmin(), "symbol"],
                "worst_return":       round(sub[ret_col].min(), 2),
                "coins_over_1000x":   int((sub[ret_col] >= 1000).sum()),
                "coins_over_500x":    int((sub[ret_col] >= 500).sum()),
                "coins":              "|".join(sub["symbol"].tolist()),
            }

        # Global IQR-based upper fence on return_pct
        bt = self.backtest[self.backtest["cycle"] != "2028 Cycle"].copy() \
             if "cycle" in self.backtest.columns else self.backtest.copy()
        sym_counts = bt["symbol"].value_counts()
        repeated = sym_counts[sym_counts > 1].index.tolist()
        focus_df = bt[bt["symbol"].isin(repeated)]
        Q1_all = focus_df["return_pct"].quantile(0.25)
        Q3_all = focus_df["return_pct"].quantile(0.75)
        IQR_all = Q3_all - Q1_all
        upper_fence = Q3_all + 1.5 * IQR_all
        bt_clean = bt[bt["return_pct"] <= upper_fence].copy()
        print(f"  IQR filter: upper fence = {upper_fence:,.0f}% — "
              f"removed {len(bt) - len(bt_clean)} extreme rows, "
              f"{len(bt_clean)} remaining")

        for _, __, label in cycles:
            if label not in RESEARCH_CYCLES:
                continue

            cyc = bt_clean[
                (bt_clean["cycle"] == label) &
                (bt_clean["cycle_type"] == "FULL")
            ].copy() if "cycle_type" in bt_clean.columns else \
                bt_clean[bt_clean["cycle"] == label].copy()

            if len(cyc) < 3:
                print(f"  {label}: skipped — only {len(cyc)} FULL coins")
                continue

            print(f"\n  {'='*70}")
            print(f"  {label} — {len(cyc)} FULL coins")
            print(f"  {'='*70}")

            scored_cyc = self._score_historical_cycle(cyc)

            # Strategy groups
            strategies = [
                (scored_cyc.nlargest(top_n, "m6_score"), "Multi-Factor Model"),
                (cyc.nsmallest(top_n, "drawdown_pct"),   "Shallowest Drawdown"),
                (cyc.nsmallest(20, "mc_rank"),            "Top 20 by Market Cap"),
                (cyc,                                      "All Coins"),
                (cyc.sample(min(20,len(cyc)),random_state=42), "Random 20 (baseline)"),
            ]

            if cyc["dev_activity_30d"].gt(0).sum() >= 5:
                strategies.append((cyc.nlargest(top_n, "dev_activity_30d"), "Top 20 Dev Activity"))
            if "tvl_at_entry" in cyc.columns and cyc["tvl_at_entry"].gt(0).sum() >= 5:
                strategies.append((cyc.nlargest(top_n, "tvl_at_entry"), "Top 20 TVL at Entry"))

            # US accessible Multi-Factor
            if "exchange_token" in scored_cyc.columns:
                top_m6_us = scored_cyc.nlargest(top_n,"m6_score")
                top_m6_us = top_m6_us[~top_m6_us["exchange_token"].fillna(False)]
                if not top_m6_us.empty:
                    strategies.append((top_m6_us, "Multi-Factor Model (US Accessible)"))

            print(f"\n  {'Strategy':<30} {'Portfolio':<12} {'N':>3} "
                  f"{'Avg Ret':>10} {'Median':>10} "
                  f"{'Q1':>8} {'Q3':>8} {'ATH%':>6}")
            print(f"  {'─'*90}")

            for grp_data, grp_name in strategies:
                if grp_data.empty: continue

                # Identify outliers
                core, outliers, threshold = identify_outliers(grp_data)

                # Full portfolio
                s_full = summary(grp_data, grp_name, label, "Combined",
                                 outlier_threshold=threshold)
                if s_full: rows.append(s_full)

                # Core portfolio (no outliers)
                if not core.empty:
                    s_core = summary(core, grp_name, label, "Core (no outliers)",
                                     outlier_threshold=threshold)
                    if s_core: rows.append(s_core)

                # Outlier portfolio
                if not outliers.empty:
                    s_out = summary(outliers, grp_name, label, "Outliers only",
                                    outlier_threshold=threshold)
                    if s_out: rows.append(s_out)

                # Print all three rows
                for s, label_suffix in [(s_full,"Combined"),(s_core if not core.empty else {},"Core"),
                                         (s_out if not outliers.empty else {},"Outliers")]:
                    if not s: continue
                    print(f"  {grp_name:<30} {label_suffix:<12} "
                          f"{s['coin_count']:>3} "
                          f"{s['avg_return']:>9,.0f}% "
                          f"{s['median_return']:>9,.0f}% "
                          f"{s['q1_return']:>7,.0f}% "
                          f"{s['q3_return']:>7,.0f}% "
                          f"{s['pct_hit_ath']:>5.0f}%")

            # Detailed M6 model coin list with outlier flag
            top_m6 = scored_cyc.nlargest(top_n, "m6_score")
            core_m6, outliers_m6, thresh_m6 = identify_outliers(top_m6)

            print(f"\n  Multi-Factor Model — {label} — Coin Detail:")
            print(f"  Outlier threshold: >{thresh_m6:,.0f}% return")
            print(f"  {'Symbol':<8} {'Score':>7} {'Return%':>10} {'ATH':>5} "
                  f"{'Type':<12} {'Flags'}")
            print(f"  {'─'*75}")
            for _, r in top_m6.sort_values("return_pct", ascending=False).iterrows():
                is_outlier = r["return_pct"] > thresh_m6
                port_type  = "OUTLIER 🚀" if is_outlier else "CORE"
                ath        = "YES" if r["hit_new_ath"] else "NO"
                flags      = str(r.get("m6_flags",""))[:30]
                print(f"  {r['symbol']:<8} {r['m6_score']:>7.0f} "
                      f"{r['return_pct']:>9,.0f}% {ath:>5} "
                      f"{port_type:<12} {flags}")

            # Save detail
            top_m6_detail = top_m6.copy()
            top_m6_detail["cycle"] = label
            top_m6_detail["is_outlier"] = top_m6_detail["return_pct"] > thresh_m6
            top_m6_detail["outlier_threshold"] = thresh_m6
            detail_rows.append(top_m6_detail)

        result_df = pd.DataFrame(rows)
        detail_df = pd.concat(detail_rows, ignore_index=True) \
                    if detail_rows else pd.DataFrame()

        if not result_df.empty:
            # Cross-cycle summary — all three portfolio types
            print(f"\n\n  {'='*90}")
            print(f"  CROSS-CYCLE SUMMARY — Combined vs Core vs Outliers")
            print(f"  {'='*90}")

            for port_type in ["Combined", "Core (no outliers)", "Outliers only"]:
                subset = result_df[
                    (result_df["cycle"].isin(RESEARCH_CYCLES)) &
                    (result_df["portfolio_type"] == port_type)
                ]
                if subset.empty: continue
                cross = (subset.groupby("group")
                         [["avg_return","median_return","pct_hit_ath"]]
                         .mean()
                         .sort_values("avg_return", ascending=False))
                print(f"\n  Portfolio: {port_type}")
                print(f"  {'Group':<35} {'Avg Return':>12} {'Median':>10} {'ATH%':>8}")
                print(f"  {'─'*70}")
                for grp, r in cross.iterrows():
                    print(f"  {grp:<35} {r['avg_return']:>11,.0f}% "
                          f"{r['median_return']:>9,.0f}% "
                          f"{r['pct_hit_ath']:>7.0f}%")

            # Key insight summary
            m6_full = result_df[
                (result_df["group"]=="Multi-Factor Model") &
                (result_df["portfolio_type"]=="Combined") &
                (result_df["cycle"].isin(RESEARCH_CYCLES))
            ]["avg_return"].mean()
            m6_core = result_df[
                (result_df["group"]=="Multi-Factor Model") &
                (result_df["portfolio_type"]=="Core (no outliers)") &
                (result_df["cycle"].isin(RESEARCH_CYCLES))
            ]["avg_return"].mean()
            m6_out  = result_df[
                (result_df["group"]=="Multi-Factor Model") &
                (result_df["portfolio_type"]=="Outliers only") &
                (result_df["cycle"].isin(RESEARCH_CYCLES))
            ]["avg_return"].mean()

            print(f"\n  KEY INSIGHT — Multi-Factor Model:")
            print(f"    Combined avg:          {m6_full:>10,.0f}%")
            print(f"    Core (no outliers):    {m6_core:>10,.0f}%  ← realistic expectation")
            print(f"    Outliers only:         {m6_out:>10,.0f}%  ← moonshot expectation")
            if m6_full > 0 and m6_core > 0:
                outlier_contribution = round((m6_full - m6_core) / m6_full * 100, 1)
                print(f"    Outlier contribution:  {outlier_contribution}% of total avg return")
            print(f"\n    The core return ({m6_core:,.0f}%) is what a diversified")
            print(f"    investor realistically earns. The combined average is skewed")
            print(f"    by {outlier_contribution}% from a few outlier coins.")

            result_df.to_csv("m7_model_backtest.csv", index=False)
            if not detail_df.empty:
                detail_df.to_csv("m7_model_backtest_coins.csv", index=False)
            print(f"\n  ✅ Saved m7_model_backtest.csv + m7_model_backtest_coins.csv")

        return result_df, detail_df
        """
        Run the actual Module 6 scoring model on historical cycle data
        and compare performance against benchmarks.

        For each completed research cycle:
          1. Score all FULL coins using their actual metrics at cycle bottom
          2. Select top_n coins by M6 score
          3. Compare returns to Top 20 MC, Top 100 MC, Shallowest Drawdown

        This is the definitive answer to: "Would our model have worked?"
        """
        print_section("MODULE 7 — MODEL BACKTEST (Actual M6 Scoring)")
        print(f"  Running Module 6 scoring model on historical cycle data...")
        print(f"  Top {top_n} coins selected per cycle\n")

        cycles = confirmed_cycles if confirmed_cycles else BULL_CYCLES_SEARCH
        rows   = []
        detail_rows = []

        def summary(sub, group_name, cycle_label, ret_col="return_pct"):
            rets = sub[ret_col].dropna()
            if rets.empty: return {}
            sharpe = rets.mean() / rets.std() if rets.std() > 0 else 0
            return {
                "cycle":             cycle_label,
                "group":             group_name,
                "coin_count":        len(sub),
                "avg_return":        round(rets.mean(), 2),
                "median_return":     round(rets.median(), 2),
                "pct_hit_ath":       round(sub["hit_new_ath"].mean()*100, 2)
                                     if "hit_new_ath" in sub else 0,
                "risk_adj_return":   round(sharpe, 4),
                "best_coin":         sub.loc[sub[ret_col].idxmax(), "symbol"],
                "best_return":       round(sub[ret_col].max(), 2),
                "worst_coin":        sub.loc[sub[ret_col].idxmin(), "symbol"],
                "worst_return":      round(sub[ret_col].min(), 2),
                "coins_over_1000x":  int((sub[ret_col] >= 1000).sum()),
                "coins_over_500x":   int((sub[ret_col] >= 500).sum()),
            }

        for _, __, label in cycles:
            if label not in RESEARCH_CYCLES:
                continue  # skip incomplete 2028 cycle

            cyc = self.backtest[
                (self.backtest["cycle"] == label) &
                (self.backtest["cycle_type"] == "FULL")
            ].copy() if "cycle_type" in self.backtest.columns else \
                self.backtest[self.backtest["cycle"] == label].copy()

            if len(cyc) < 3:
                print(f"  {label}: skipped — only {len(cyc)} FULL coins")
                continue

            print(f"  Scoring {len(cyc)} FULL coins for {label}...")

            # Run actual M6 scoring model on historical metrics
            scored_cyc = self._score_historical_cycle(cyc)

            # Strategy groups
            top_m6      = scored_cyc.nlargest(top_n, "m6_score")
            top_dd      = cyc.nsmallest(top_n, "drawdown_pct")
            top_mc20    = cyc.nsmallest(20, "mc_rank")
            top_mc100   = cyc
            random_base = cyc.sample(min(20, len(cyc)), random_state=42)

            groups = [
                (top_m6,     "Multi-Factor Model Top 20"),
                (top_dd,     "Shallowest Drawdown Top 20"),
                (top_mc20,   "Top 20 by Market Cap"),
                (top_mc100,  "All Coins"),
                (random_base,"Random 20 (baseline)"),
            ]

            # Dev activity group
            if cyc["dev_activity_30d"].gt(0).sum() >= 5:
                top_dev = cyc.nlargest(top_n, "dev_activity_30d")
                groups.append((top_dev, "Top 20 Dev Activity"))

            # TVL group
            if "tvl_at_entry" in cyc.columns and cyc["tvl_at_entry"].gt(0).sum() >= 5:
                top_tvl = cyc.nlargest(top_n, "tvl_at_entry")
                groups.append((top_tvl, "Top 20 TVL at Entry"))

            # US accessible M6 model
            if "exchange_token" in scored_cyc.columns:
                top_m6_us = top_m6[~top_m6["exchange_token"].fillna(False)]
                if not top_m6_us.empty:
                    groups.append((top_m6_us, "Multi-Factor Model (US Accessible)"))

            print(f"\n  {'Group':<35} {'N':>4} {'Avg Return':>12} "
                  f"{'Median':>10} {'ATH Hit%':>9}")
            print(f"  {'─'*75}")

            for grp_data, grp_name in groups:
                s = summary(grp_data, grp_name, label)
                if s:
                    rows.append(s)
                    print(f"  {grp_name:<35} {s['coin_count']:>4} "
                          f"{s['avg_return']:>11,.0f}% "
                          f"{s['median_return']:>9,.0f}% "
                          f"{s['pct_hit_ath']:>8.0f}%")

            # Save detailed coin-level data for M6 model picks
            top_m6_detail = scored_cyc.nlargest(top_n, "m6_score")[
                ["symbol","m6_score","m6_flags","return_pct","hit_new_ath",
                 "drawdown_pct","dev_activity_30d","galaxy_score_at_entry",
                 "momentum_90d","tvl_at_entry"]
            ].copy()
            top_m6_detail["cycle"] = label
            detail_rows.append(top_m6_detail)

            # Print M6 model picks for this cycle
            print(f"\n  Multi-Factor Model Top 20 — {label}:")
            print(f"  {'Symbol':<8} {'M6 Score':>9} {'Return%':>10} "
                  f"{'ATH':>6} {'Flags'}")
            print(f"  {'─'*70}")
            for _, r in top_m6_detail.sort_values(
                    "return_pct", ascending=False).iterrows():
                ath = "YES" if r["hit_new_ath"] else "NO"
                flags = str(r.get("m6_flags",""))[:35]
                print(f"  {r['symbol']:<8} {r['m6_score']:>9.0f} "
                      f"{r['return_pct']:>9,.0f}% {ath:>6}  {flags}")

        result_df = pd.DataFrame(rows)
        detail_df = pd.concat(detail_rows, ignore_index=True) \
            if detail_rows else pd.DataFrame()

        if not result_df.empty:
            # Cross-cycle summary
            print(f"\n\n  {'='*75}")
            print(f"  CROSS-CYCLE SUMMARY — Multi-Factor Model vs Benchmarks")
            print(f"  {'='*75}")
            cross = (result_df[result_df["cycle"].isin(RESEARCH_CYCLES)]
                     .groupby("group")[["avg_return","median_return","pct_hit_ath"]]
                     .mean()
                     .sort_values("avg_return", ascending=False))
            print(f"\n  {'Group':<35} {'Avg Return':>12} "
                  f"{'Median':>10} {'ATH Hit%':>9}")
            print(f"  {'─'*70}")
            for grp, r in cross.iterrows():
                print(f"  {grp:<35} {r['avg_return']:>11,.0f}% "
                      f"{r['median_return']:>9,.0f}% "
                      f"{r['pct_hit_ath']:>8.0f}%")

            result_df.to_csv("m7_model_backtest.csv", index=False)
            if not detail_df.empty:
                detail_df.to_csv("m7_model_backtest_coins.csv", index=False)
            print(f"\n  ✅ Saved m7_model_backtest.csv + m7_model_backtest_coins.csv")

        return result_df, detail_df

    def build_cycle_summary(self, confirmed_cycles: list = None) -> pd.DataFrame:
        print_section("MODULE 7 PRO — CYCLE DASHBOARD")
        rows   = []
        cycles = confirmed_cycles if confirmed_cycles else BULL_CYCLES_SEARCH

        # Global IQR-based upper fence on return_pct
        bt = self.backtest[self.backtest["cycle"] != "2028 Cycle"].copy() \
             if "cycle" in self.backtest.columns else self.backtest.copy()
        sym_counts = bt["symbol"].value_counts()
        repeated = sym_counts[sym_counts > 1].index.tolist()
        focus_df = bt[bt["symbol"].isin(repeated)]
        Q1_all = focus_df["return_pct"].quantile(0.25)
        Q3_all = focus_df["return_pct"].quantile(0.75)
        IQR_all = Q3_all - Q1_all
        upper_fence = Q3_all + 1.5 * IQR_all
        bt_clean = bt[bt["return_pct"] <= upper_fence].copy()
        print(f"  IQR filter: upper fence = {upper_fence:,.0f}% — "
              f"removed {len(bt) - len(bt_clean)} extreme rows")

        def summary(sub, group_name, cycle_label):
            rets = sub["return_pct"].dropna()
            if rets.empty: return {}
            sharpe = rets.mean() / rets.std() if rets.std() > 0 else 0
            return {
                "cycle":            cycle_label,
                "group":            group_name,
                "coin_count":       len(sub),
                "avg_return":       round(rets.mean(), 2),
                "median_return":    round(rets.median(), 2),
                "pct_hit_ath":      round(sub["hit_new_ath"].mean()*100, 2) if "hit_new_ath" in sub else 0,
                "risk_adj_return":  round(sharpe, 4),
                "best_coin":        sub.loc[sub["return_pct"].idxmax(), "symbol"],
                "best_return":      round(sub["return_pct"].max(), 2),
                "worst_coin":       sub.loc[sub["return_pct"].idxmin(), "symbol"],
                "worst_return":     round(sub["return_pct"].min(), 2),
                "coins_over_1000x": int((sub["return_pct"] >= 1000).sum()),
                "coins_over_500x":  int((sub["return_pct"] >= 500).sum()),
            }

        for _, __, label in cycles:
            cyc = bt_clean[
                (bt_clean["cycle"] == label) &
                (bt_clean.get("cycle_type", pd.Series(["FULL"]*len(bt_clean))) == "FULL")
            ] if "cycle_type" in bt_clean.columns else \
                bt_clean[bt_clean["cycle"] == label]
            if cyc.empty: continue

            max_inf = get_threshold("max_inflation", MAX_INFLATION)
            dd_cut  = get_threshold("drawdown_soft_cut", DRAWDOWN_THRESHOLD)

            candidates = cyc[
                (cyc["drawdown_pct"] < dd_cut) &
                (cyc["inflation_pct"].between(0, max_inf)) |
                (cyc["drawdown_pct"].isna())
            ].copy()
            candidates["proxy_score"] = (
                (100 - candidates["drawdown_pct"].fillna(90)) * 0.4 +
                (max_inf - candidates["inflation_pct"].clip(0, max_inf)) * 0.3 +
                candidates["momentum_90d"].clip(-100, 200) * 0.3
            )
            top20_model = candidates.nlargest(20, "proxy_score")
            top20_mc    = cyc.nsmallest(20, "mc_rank")
            top100      = cyc

            groups = [
                (top20_model, "Multi-Factor Model"),
                (top20_mc,    "Top 20 by Market Cap"),
                (top100,      "All Coins"),
            ]

            # Dev activity group (pro)
            if "dev_activity_30d" in cyc.columns and cyc["dev_activity_30d"].gt(0).any():
                top20_dev = cyc.nlargest(20, "dev_activity_30d")
                groups.append((top20_dev, "Top 20 Dev Activity"))

            # TVL group (pro)
            if "tvl_at_entry" in cyc.columns and cyc["tvl_at_entry"].gt(0).any():
                top20_tvl = cyc.nlargest(20, "tvl_at_entry")
                groups.append((top20_tvl, "Top 20 TVL at Entry"))

            # US accessible variant
            if "exchange_token" in cyc.columns:
                us_model = top20_model[~top20_model["exchange_token"]]
                if not us_model.empty:
                    groups.append((us_model, "Multi-Factor Model (US Accessible)"))

            for grp_data, grp_name in groups:
                s = summary(grp_data, grp_name, label)
                if s: rows.append(s)

        df = pd.DataFrame(rows)
        if not df.empty:
            print(df[["cycle","group","avg_return","median_return","pct_hit_ath"]].to_string(index=False))
        return df


# =============================================================================
# MODULE 8 — LIVE MODEL PRO
# =============================================================================

class LiveModelPro:
    """
    Pro edition live model.
    Adds whale accumulation trend, sentiment trend, NFT activity signal,
    Russell 2000 correlation check, and DeveloperReport confirmation.
    """

    def get_btc_dominance(self) -> float:
        """Fetch BTC dominance from CoinGecko Pro global endpoint."""
        # Try Pro endpoint first
        data = safe_get("https://pro-api.coingecko.com/api/v3/global",
                        headers=cg_pro_headers())
        time.sleep(0.3)
        if data and "data" in data:
            dom = data["data"].get("market_cap_percentage", {}).get("btc", 0)
            if dom > 0:
                return round(dom, 2)

        # Fallback — free CoinGecko endpoint
        data2 = safe_get("https://api.coingecko.com/api/v3/global")
        time.sleep(0.3)
        if data2 and "data" in data2:
            dom = data2["data"].get("market_cap_percentage", {}).get("btc", 0)
            if dom > 0:
                return round(dom, 2)

        # Last resort — fetch BTC market cap and total market cap separately
        try:
            btc = safe_get(
                "https://pro-api.coingecko.com/api/v3/coins/bitcoin",
                {"localization":False,"tickers":False,
                 "community_data":False,"developer_data":False},
                headers=cg_pro_headers())
            time.sleep(0.3)
            if btc:
                btc_mc = btc.get("market_data",{}).get("market_cap",{}).get("usd",0)
                # Use known approximate total market cap if needed
                if btc_mc > 0:
                    # Total crypto market cap approx from global call
                    total_mc = data.get("data",{}).get("total_market_cap",{}).get("usd",0) \
                               if data else 0
                    if total_mc > 0:
                        return round(btc_mc / total_mc * 100, 2)
        except Exception:
            pass

        print("  WARNING: BTC dominance fetch failed — returning 0")
        return 0.0

    def get_fear_greed(self) -> dict:
        """Fetch Fear & Greed Index from alternative.me (free, no key)."""
        data = safe_get("https://api.alternative.me/fng/?limit=7")
        if not data or "data" not in data:
            return {"fear_greed_value": 50, "fear_greed_label": "Neutral",
                    "fear_greed_7d_avg": 50, "fear_greed_trend": "STABLE"}
        vals = [int(d["value"]) for d in data["data"]]
        current = vals[0]
        avg_7d  = round(sum(vals) / len(vals), 1)
        trend   = "IMPROVING" if vals[0] > vals[-1] else \
                  ("DETERIORATING" if vals[0] < vals[-1] else "STABLE")
        label   = data["data"][0].get("value_classification", "Neutral")
        return {
            "fear_greed_value":  current,
            "fear_greed_label":  label,
            "fear_greed_7d_avg": avg_7d,
            "fear_greed_trend":  trend,
        }

    def get_stablecoin_flow(self) -> dict:
        """Fetch total stablecoin market cap from CoinGecko Pro."""
        stables   = ["tether","usd-coin","dai","binance-usd",
                     "true-usd","usdd","first-digital-usd"]
        total_mc  = 0
        prev_mc   = 0
        for s in stables:
            data = safe_get(
                f"https://pro-api.coingecko.com/api/v3/coins/{s}",
                {"localization":False,"tickers":False,
                 "community_data":False,"developer_data":False},
                headers=cg_pro_headers())
            time.sleep(0.2)
            if data and "market_data" in data:
                md = data["market_data"]
                total_mc += md.get("market_cap",{}).get("usd", 0)
                # Approximate 30d-ago MC from price change
                chg = md.get("market_cap_change_percentage_30d_in_currency",{}).get("usd", 0)
                if chg and total_mc:
                    prev_mc += total_mc / (1 + chg/100) if chg != -100 else total_mc
        change_30d = round(((total_mc - prev_mc) / prev_mc * 100), 2) \
                     if prev_mc > 0 else 0.0
        return {
            "total_stable_mc":        total_mc,
            "stable_mc_change_30d":   change_30d,
            "stable_signal":          "BULLISH" if change_30d > 2 else
                                      ("BEARISH" if change_30d < -2 else "NEUTRAL"),
        }

    def get_cycle_signal(self, btc_dom: float, stable_mc: float) -> dict:
        if btc_dom > 55:
            sig, score = "EARLY_CYCLE_ACCUMULATE", 90
        elif btc_dom > 50:
            sig, score = "MID_CYCLE_SELECTIVE", 70
        elif btc_dom > 45:
            sig, score = "LATE_CYCLE_CAUTION", 40
        else:
            sig, score = "ALT_SEASON_PEAK_REDUCE", 15
        return {
            "btc_dominance":    btc_dom,
            "dominance_signal": sig,
            "cycle_score":      score,
            "stablecoin_mc_usd":stable_mc,
            "deploy_model":     score >= 60,
            "recommendation": (
                "✅ DEPLOY MODEL — Conditions favorable for alt accumulation" if score >= 70 else
                "⚠️  SELECTIVE — Pick only highest-scored coins"             if score >= 40 else
                "🔴 REDUCE RISK — Late cycle, consider taking profits"
            )
        }

    def build_coin_expectations(self,
                                 scored_df: pd.DataFrame,
                                 backtest_df: pd.DataFrame,
                                 iqr_coins_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Build realistic return expectations for each current 2028 cycle coin
        based on historically similar coins from past cycles.

        For each current coin we find historical comps — coins with similar:
          - Score tier (within 15 points of M6 score)
          - Drawdown range (within 15% of current drawdown)
          - Cycle type (FULL)

        Then apply IQR analysis to those comps to show:
          - Core expectation: Q1/Median/Q3 of comparable coins (no outliers)
          - Outlier probability: % of comparable coins that became outliers
          - Realistic range: what a diversified investor should expect

        This gives each coin a personalized, historically-grounded
        return expectation rather than the misleading full-average figure.
        """
        print_section("MODULE 8 — COIN EXPECTATION PROFILER (IQR-Based)")
        print("  Building realistic return expectations from historical comps...")
        print("  Method: find similar coins from past cycles, apply IQR analysis\n")

        # Load IQR coin data if not provided
        if iqr_coins_df is None or iqr_coins_df.empty:
            try:
                iqr_coins_df = pd.read_csv("m4_iqr_coins.csv")
            except FileNotFoundError:
                print("  WARNING: m4_iqr_coins.csv not found — run Module 4 IQR analysis first")
                iqr_coins_df = pd.DataFrame()

        # Use m3_backtest_results as primary source (has all coins across all cycles)
        hist_coins = backtest_df if not backtest_df.empty else pd.DataFrame()
        if hist_coins.empty:
            try:
                hist_coins = pd.read_csv("m3_backtest_results.csv")
            except FileNotFoundError:
                hist_coins = pd.DataFrame()

        # Exclude incomplete current cycle
        if not hist_coins.empty and "cycle" in hist_coins.columns:
            hist_coins = hist_coins[hist_coins["cycle"] != "2028 Cycle"].copy()

            # IQR-based outlier removal on return_pct
            sym_counts = hist_coins["symbol"].value_counts()
            repeated = sym_counts[sym_counts > 1].index.tolist()
            focus_df = hist_coins[hist_coins["symbol"].isin(repeated)]

            Q1_all = focus_df["return_pct"].quantile(0.25)
            Q3_all = focus_df["return_pct"].quantile(0.75)
            IQR_all = Q3_all - Q1_all
            upper_fence = Q3_all + 1.5 * IQR_all

            before = len(hist_coins)
            hist_coins = hist_coins[hist_coins["return_pct"] <= upper_fence].copy()
            print(f"  Historical data: {len(hist_coins)} rows "
                  f"({hist_coins['cycle'].nunique()} completed cycles)")
            print(f"  IQR filter: upper fence = {upper_fence:,.0f}% — "
                  f"removed {before - len(hist_coins)} extreme rows")

        # Only score FULL, non-exchange-token coins
        current_coins = scored_df[
            (scored_df["scoring_pathway"] == "FULL") &
            (~scored_df["exchange_token"].fillna(False)) &
            (scored_df["ath_candidate"] == "STRONG")
        ].sort_values("score_total", ascending=False).copy()

        rows = []
        print(f"  {'Symbol':<8} {'Score':>6} {'DD%':>6} │ "
              f"{'Q1 (Core)':>10} {'Median':>10} {'Q3':>10} │ "
              f"{'Out%':>6} {'Comps':>6} {'Source'}")
        print(f"  {'─'*95}")

        for _, coin in current_coins.iterrows():
            sym   = coin["symbol"]
            score = coin.get("score_total", 50)
            dd    = coin.get("drawdown_pct", 50)

            q1, q2, q3, out_pct, n_comps = None, None, None, None, 0
            source = ""

            # Helper: find DD comps for this coin
            def get_dd_comps():
                if hist_coins.empty or "return_pct" not in hist_coins.columns:
                    return pd.DataFrame()
                dd_mask = pd.Series([True] * len(hist_coins))
                if "drawdown_pct" in hist_coins.columns and dd > 0:
                    dd_mask = (hist_coins["drawdown_pct"].between(
                        max(0, dd - 15), min(100, dd + 15)))
                comps = hist_coins[dd_mask].copy()
                if "symbol" in comps.columns:
                    comps = comps[comps["symbol"] != sym]
                return comps

            # ── Priority 1: Coin's own history — 2+ cycles → full OWN_HISTORY ──
            if not hist_coins.empty and "return_pct" in hist_coins.columns:
                own_history = hist_coins[hist_coins["symbol"] == sym].copy()
                own_rets = own_history["return_pct"].dropna()

                if len(own_rets) >= 2:
                    q1      = float(own_rets.quantile(0.25))
                    q2      = float(own_rets.quantile(0.50))
                    q3      = float(own_rets.quantile(0.75))
                    iqr     = q3 - q1
                    thresh  = q3 + 1.5 * iqr
                    out_pct = round((own_rets > thresh).mean() * 100, 1)
                    n_comps = len(own_rets)
                    source  = "OWN_HISTORY"

                # ── Priority 2: 1 cycle → HYBRID (own median, comp Q1/Q3) ──
                elif len(own_rets) == 1:
                    q2 = float(own_rets.iloc[0])  # coin's actual return
                    comps = get_dd_comps()
                    if len(comps) >= 4:
                        comp_rets = comps["return_pct"].dropna()
                        q1      = float(comp_rets.quantile(0.25))
                        q3      = float(comp_rets.quantile(0.75))
                        iqr     = q3 - q1
                        thresh  = q3 + 1.5 * iqr
                        out_pct = round((comp_rets > thresh).mean() * 100, 1)
                        n_comps = len(comps)
                        source  = "HYBRID"
                    else:
                        # No comps either — use own return as median, tier for range
                        if score >= 75:   q1, q3, out_pct = 800, 6000, 15.0
                        elif score >= 60: q1, q3, out_pct = 400, 3500, 12.0
                        elif score >= 45: q1, q3, out_pct = 200, 2000, 10.0
                        else:             q1, q3, out_pct = 100, 1200, 8.0
                        n_comps = 1
                        source  = "HYBRID_DEFAULT"

            # ── Priority 3: No own history — full DD_COMPS ──
            if q2 is None:
                comps = get_dd_comps()
                if len(comps) >= 4:
                    rets    = comps["return_pct"].dropna()
                    q1      = float(rets.quantile(0.25))
                    q2      = float(rets.quantile(0.50))
                    q3      = float(rets.quantile(0.75))
                    iqr     = q3 - q1
                    thresh  = q3 + 1.5 * iqr
                    out_pct = round((rets > thresh).mean() * 100, 1)
                    n_comps = len(comps)
                    source  = "DD_COMPS"

            # ── Priority 4: Tier-based fallback defaults ──
            if q2 is None:
                if score >= 75:
                    q1, q2, q3, out_pct = 800, 2500, 6000, 15.0
                elif score >= 60:
                    q1, q2, q3, out_pct = 400, 1200, 3500, 12.0
                elif score >= 45:
                    q1, q2, q3, out_pct = 200, 700, 2000, 10.0
                else:
                    q1, q2, q3, out_pct = 100, 400, 1200, 8.0
                n_comps = 0
                source  = "TIER_DEFAULT"

            # Assign bucket
            if score >= 75:   bucket = "TIER 1"
            elif score >= 60: bucket = "TIER 2"
            elif score >= 45: bucket = "TIER 3"
            else:             bucket = "TIER 4"

            # Assign portfolio bucket
            if bucket == "TIER 2":   portfolio_bucket = "CORE (60%)"
            elif bucket == "TIER 4": portfolio_bucket = "DEEP VALUE (15%)"
            else:                    portfolio_bucket = "MOONSHOT (25%)"

            print(f"  {sym:<8} {score:>6.0f} {dd:>5.1f}% │ "
                  f"{q1:>9,.0f}% {q2:>9,.0f}% {q3:>9,.0f}% │ "
                  f"{out_pct:>5.1f}% {n_comps:>6} {source}")

            rows.append({
                "symbol":            sym,
                "score_total":       score,
                "drawdown_pct":      dd,
                "tier":              bucket,
                "bucket":            portfolio_bucket,
                "core_q1_pct":       round(q1, 0),
                "core_median_pct":   round(q2, 0),
                "core_q3_pct":       round(q3, 0),
                "outlier_prob_pct":  out_pct,
                "n_historical_comps":n_comps,
                "source":            source,
                "bcb_flags":         coin.get("bcb_flags",""),
                "ath_candidate":     coin.get("ath_candidate",""),
            })

        result_df = pd.DataFrame(rows)

        if not result_df.empty:
            # Summary by tier
            print(f"\n\n  REALISTIC EXPECTATIONS BY TIER (Core Portfolio — no outliers)")
            print(f"  {'─'*65}")
            for tier in ["TIER 1","TIER 2","TIER 3","TIER 4"]:
                t = result_df[result_df["tier"] == tier]
                if t.empty: continue
                print(f"\n  {tier} ({len(t)} coins):")
                print(f"    Core Q1:        {t['core_q1_pct'].median():>8,.0f}%")
                print(f"    Core Median:    {t['core_median_pct'].median():>8,.0f}%")
                print(f"    Core Q3:        {t['core_q3_pct'].median():>8,.0f}%")
                print(f"    Outlier prob:   {t['outlier_prob_pct'].median():>7.1f}%")
                print(f"    Coins: {', '.join(t['symbol'].tolist())}")

            result_df.to_csv("m8_coin_expectations.csv", index=False)
            print(f"\n  ✅ Saved m8_coin_expectations.csv")

        return result_df

    def build_three_bucket_portfolio(self, exp_df: pd.DataFrame,
                                      scored_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build the three-bucket portfolio from coin expectations.
        CORE (60%)       = TIER 2 (most reliable historical comps)
        MOONSHOT (25%)   = TIER 1 + TIER 3 (high outlier potential)
        DEEP VALUE (15%) = TIER 4 (contrarian 97-99% drawdown plays)
        """
        print_section("MODULE 8 — THREE BUCKET PORTFOLIO")

        # Exclude exchange tokens
        et_coins = scored_df[
            scored_df["exchange_token"].fillna(False)
        ]["symbol"].tolist() if not scored_df.empty else []

        exp = exp_df[~exp_df["symbol"].isin(et_coins)].copy()

        bucket1 = exp[exp["tier"] == "TIER 2"].sort_values(
            "core_median_pct", ascending=False)
        bucket2 = exp[exp["tier"].isin(["TIER 1","TIER 3"])].sort_values(
            "outlier_prob_pct", ascending=False).head(15)
        bucket3 = exp[exp["tier"] == "TIER 4"].sort_values(
            "core_median_pct", ascending=False).head(10)

        print(f"\n  BUCKET 1 — Core (60% of capital) — {len(bucket1)} coins")
        if not bucket1.empty:
            print(f"  Median return: ~{bucket1['core_median_pct'].median():,.0f}%")
            print(f"  Coins: {', '.join(bucket1['symbol'].tolist())}")

        print(f"\n  BUCKET 2 — Moonshot (25% of capital) — {len(bucket2)} coins")
        if not bucket2.empty:
            print(f"  Median return: ~{bucket2['core_median_pct'].median():,.0f}%")
            print(f"  Coins: {', '.join(bucket2['symbol'].tolist())}")

        print(f"\n  BUCKET 3 — Deep Value (15% of capital) — {len(bucket3)} coins")
        if not bucket3.empty:
            print(f"  Median return: ~{bucket3['core_median_pct'].median():,.0f}%")
            print(f"  Coins: {', '.join(bucket3['symbol'].tolist())}")

        # Reassign bucket label (in case exp_df had generic labels)
        bucket1 = bucket1.copy(); bucket1["bucket"] = "CORE (60%)"
        bucket2 = bucket2.copy(); bucket2["bucket"] = "MOONSHOT (25%)"
        bucket3 = bucket3.copy(); bucket3["bucket"] = "DEEP VALUE (15%)"

        result = pd.concat([bucket1, bucket2, bucket3], ignore_index=True)
        result.to_csv("m8_three_bucket_portfolio.csv", index=False)
        print(f"\n  ✅ Saved m8_three_bucket_portfolio.csv ({len(result)} coins)")
        return result

    def get_whale_trend(self, df: pd.DataFrame, sant_hist: dict) -> pd.DataFrame:
        """
        Compare current 30-day whale tx count vs 60-day-ago whale tx count.
        Rising whale activity = accumulation signal.
        """
        now    = datetime.utcnow()
        ago_30 = now - timedelta(days=30)
        ago_60 = now - timedelta(days=60)
        trends = []
        for sym, hist in sant_hist.items():
            recent = hist[hist["date"] >= pd.to_datetime(ago_30)]["whale_tx"].sum()
            prior  = hist[(hist["date"] >= pd.to_datetime(ago_60)) &
                          (hist["date"] < pd.to_datetime(ago_30))]["whale_tx"].sum()
            trend  = "ACCUMULATING" if recent > prior * 1.1 else \
                     ("DISTRIBUTING" if recent < prior * 0.9 else "NEUTRAL")
            trends.append({"symbol":sym.upper(),"whale_trend":trend,
                           "whale_recent_30d":recent,"whale_prior_30d":prior})
        if not trends: return df
        trend_df = pd.DataFrame(trends)
        return df.merge(trend_df, on="symbol", how="left")

    def get_sentiment_trend(self, df: pd.DataFrame, lc_hist: dict) -> pd.DataFrame:
        """
        Compare current 7-day average galaxy score vs 30-day-ago average.
        Rising sentiment = bullish signal.
        """
        now    = datetime.utcnow()
        ago_7  = now - timedelta(days=7)
        ago_30 = now - timedelta(days=30)
        ago_37 = now - timedelta(days=37)
        trends = []
        for sym, hist in lc_hist.items():
            recent = hist[hist["date"] >= pd.to_datetime(ago_7)]["galaxy_score"].mean()
            prior  = hist[(hist["date"] >= pd.to_datetime(ago_37)) &
                          (hist["date"] < pd.to_datetime(ago_30))]["galaxy_score"].mean()
            if pd.isna(recent) or pd.isna(prior): continue
            trend  = "RISING" if recent > prior * 1.05 else \
                     ("FALLING" if recent < prior * 0.95 else "STABLE")
            trends.append({"symbol":sym.upper(),"sentiment_trend":trend,
                           "galaxy_recent_7d":round(recent,2),"galaxy_prior":round(prior,2)})
        if not trends: return df
        trend_df = pd.DataFrame(trends)
        return df.merge(trend_df, on="symbol", how="left")

    def add_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        col = "price_change_percentage_90d_in_currency"
        if col in df.columns:
            df["momentum_90d"] = df[col].fillna(0)
        else:
            df["momentum_90d"] = 0
        df["momentum_signal"] = df["momentum_90d"].apply(
            lambda x: "STRONG_UP" if x > 50 else
                      "UP"        if x > 0 else
                      "DOWN"      if x > -30 else "STRONG_DOWN"
        )
        return df

    def get_fear_greed_signal(self, fear_greed: dict) -> str:
        """
        Interpret Fear & Greed index as a cycle timing modifier.
        Extreme Fear (<25) during early cycle = exceptional buy signal.
        Extreme Greed (>75) during late cycle = take profits signal.
        """
        val = fear_greed.get("fear_greed_value", 50)
        if val < 25:   return "EXTREME_FEAR_BUY"
        elif val < 50: return "FEAR_ACCUMULATE"
        elif val < 75: return "GREED_SELECTIVE"
        else:          return "EXTREME_GREED_CAUTION"

    def run(self, scored_df: pd.DataFrame,
            sant_hist:   dict = None,
            lc_hist:     dict = None,
            fear_greed:  dict = None) -> tuple:
        print_section("MODULE 8 PRO — LIVE MODEL")

        print("  Fetching macro cycle signals (CoinGecko Pro)...")
        btc_dom    = self.get_btc_dominance()
        stable_mc  = self.get_stablecoin_flow().get("stablecoin_total_mc",0)
        cycle_info = self.get_cycle_signal(btc_dom, stable_mc)
        print(f"  BTC Dominance: {btc_dom}%")
        print(f"  Cycle Signal:  {cycle_info['recommendation']}")

        # Fear & Greed overlay
        if fear_greed:
            fg_signal = self.get_fear_greed_signal(fear_greed)
            cycle_info["fear_greed_value"]  = fear_greed.get("fear_greed_value", 50)
            cycle_info["fear_greed_label"]  = fear_greed.get("fear_greed_label", "Neutral")
            cycle_info["fear_greed_signal"] = fg_signal
            print(f"  Fear & Greed:  {fear_greed.get('fear_greed_value')} "
                  f"({fear_greed.get('fear_greed_label')})  signal: {fg_signal}")

        df = self.add_momentum(scored_df.copy())

        # Pro enrichments
        if sant_hist:
            df = self.get_whale_trend(df, sant_hist)
        if lc_hist:
            df = self.get_sentiment_trend(df, lc_hist)

        # Momentum filter in late cycle
        if not cycle_info["deploy_model"]:
            df = df[df["momentum_signal"].isin(["STRONG_UP","UP"])]
            print(f"  Momentum filter applied: {len(df)} coins remain")

        # Sort and rank
        df = df.sort_values("score_total", ascending=False).reset_index(drop=True)
        df.insert(0, "live_rank", df.index + 1)

        print(f"\n  FINAL TOP 20 — LIVE PRO MODEL:")
        cols = ["live_rank","symbol","score_total","momentum_signal","ath_candidate",
                "bcb_flags","exchange_token"]
        cols = [c for c in cols if c in df.columns]
        print(df[cols].head(20).to_string(index=False))

        # US accessible top 20
        if "exchange_token" in df.columns:
            us_df = df[~df["exchange_token"]].head(20)
            print(f"\n  TOP 20 US ACCESSIBLE:")
            print(us_df[cols[:-1]].to_string(index=False))

        return df, cycle_info


# =============================================================================
# MAIN ORCHESTRATOR PRO
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="BCB Crypto Research Platform — Pro Edition")
    parser.add_argument("--module",           type=str, default="all",
                        help="Run specific module: all | 2 | 3 | 4 | 5 | 6 | 7 | 8")
    parser.add_argument("--top",              type=int, default=20)
    parser.add_argument("--kaggle-folder",    type=str, default=None)
    parser.add_argument("--kaggle-csv",       type=str, default=None)
    parser.add_argument("--skip-pro-fetches", action="store_true",
                        help="Skip slow paid API fetches — use cached files")
    parser.add_argument("--skip-santiment",   action="store_true")
    parser.add_argument("--skip-lunarcrush",  action="store_true")
    parser.add_argument("--skip-coinglass",   action="store_true")
    parser.add_argument("--daily", action="store_true",
                        help="Daily mode: price action refresh only. "
                             "Loads all metric caches, skips historical fetches.")
    parser.add_argument("--refresh-metrics", action="store_true",
                        help="Every-2-week refresh: re-fetches Santiment current, "
                             "TVL, NFT volume, DeveloperReport. "
                             "Does NOT re-fetch historical data.")
    args = parser.parse_args()

    run_module = args.module.lower()

    print_section("BCB CRYPTO RESEARCH PLATFORM — PRO EDITION")
    print(f"  Run date: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Mode: {run_module}")
    print(f"  CoinGecko Pro: {'✅ configured' if COINGECKO_PRO_KEY != 'YOUR_COINGECKO_PRO_KEY' else '⚠️  placeholder — using free fallback'}")
    print(f"  Santiment:     ✅ free tier (dev_activity + active_addresses — no key needed)")
    print(f"  LunarCrush:    {'✅ configured' if LUNARCRUSH_PRO_KEY != 'YOUR_LUNARCRUSH_PRO_KEY' else '⚠️  placeholder — sentiment skipped'}")
    print(f"  Coinglass:     {'✅ configured' if COINGLASS_API_KEY != 'YOUR_COINGLASS_API_KEY' else '⚠️  placeholder — liquidation skipped'}")
    if args.daily:
        print(f"  ⚡ DAILY MODE — price action refresh only, all caches loaded")
    elif args.refresh_metrics:
        print(f"  🔄 REFRESH METRICS MODE — dev/TVL/NFT/DeveloperReport re-fetch")

    loader = DataLoaderPro()

    # ── Fear & Greed — always fetched first, free and fast ───────────────────
    fear_greed = loader.fetch_fear_greed()

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 1 — Load price data
    # In --daily mode: skip all historical fetches, load from cache
    # In --refresh-metrics mode: skip historical, refresh current metrics only
    # ──────────────────────────────────────────────────────────────────────────
    if args.daily:
        args.skip_pro_fetches = True
        args.skip_santiment   = True
        args.skip_lunarcrush  = True
        args.skip_coinglass   = True

    folder_path = args.kaggle_folder or KAGGLE_FOLDER_PATH
    csv_path    = args.kaggle_csv    or KAGGLE_CSV_PATH

    if os.path.isdir(folder_path):
        kaggle_df = loader.load_kaggle_folder(folder_path)
    elif os.path.exists(csv_path):
        kaggle_df = loader.load_kaggle(csv_path)
    else:
        print(f"[DATA] WARNING: No Kaggle data found.")
        kaggle_df = pd.DataFrame()

    cg_df = loader.fetch_coingecko_markets(TOP_N_COINS)

    # Binance.US
    binance_cache = "binance_history_cache.csv"
    if os.path.exists(binance_cache):
        print("[DATA] Loading cached Binance.US history...")
        binance_df = pd.read_csv(binance_cache, parse_dates=["date"])
    else:
        missing = list(set(cg_df["symbol"].str.upper()) - set(kaggle_df["symbol"].str.upper())) \
            if not kaggle_df.empty else list(cg_df["symbol"].str.upper())
        binance_df = loader.fetch_binance_history_batch(missing, kaggle_df)
        if not binance_df.empty: binance_df.to_csv(binance_cache, index=False)

    # Gate.io
    gateio_cache = "gateio_history_cache.csv"
    if os.path.exists(gateio_cache):
        print("[DATA] Loading cached Gate.io history...")
        gateio_df = pd.read_csv(gateio_cache, parse_dates=["date"])
    else:
        kb_covered    = pd.concat([df for df in [kaggle_df, binance_df] if not df.empty], ignore_index=True)
        missing_gate  = list(set(cg_df["symbol"].str.upper()) - set(kb_covered["symbol"].str.upper()))
        gateio_df     = loader.fetch_gateio_history_batch(missing_gate, kb_covered)
        if not gateio_df.empty: gateio_df.to_csv(gateio_cache, index=False)

    # CoinGecko Pro history (replaces free 365-day limit)
    cg_pro_cache = "cg_pro_history_cache.csv"
    if os.path.exists(cg_pro_cache) or args.skip_pro_fetches:
        if os.path.exists(cg_pro_cache):
            print("[DATA] Loading cached CoinGecko Pro history...")
            cg_history_df = pd.read_csv(cg_pro_cache, parse_dates=["date"])
        else:
            cg_history_df = pd.DataFrame()
    else:
        if COINGECKO_PRO_KEY != "YOUR_COINGECKO_PRO_KEY":
            cg_history_df = loader.fetch_coingecko_history_batch_pro(cg_df, kaggle_df)
            if not cg_history_df.empty: cg_history_df.to_csv(cg_pro_cache, index=False)
        else:
            # Fallback to free CoinGecko for missing coins
            from io import StringIO
            import sys as _sys
            print("[DATA] CoinGecko Pro key not set — using free tier fallback (365 day limit)")
            cg_history_df = pd.DataFrame()

    master_price_df = loader.merge_all_sources(kaggle_df, binance_df, gateio_df,
                                                cg_history_df, cg_df)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 2 — Load pro metric data
    # ──────────────────────────────────────────────────────────────────────────
    # DeFiLlama TVL historical (free)
    tvl_cache_file = "tvl_history_cache.pkl"
    if os.path.exists(tvl_cache_file):
        print("[DATA] Loading cached TVL history...")
        with open(tvl_cache_file, "rb") as f:
            tvl_cache = pickle.load(f)
        print(f"  Loaded TVL for {len(tvl_cache)} coins")
    else:
        crypto_syms = list(master_price_df[
            master_price_df["asset_type"]=="CRYPTO"]["symbol"].unique()) \
            if not master_price_df.empty else []
        tvl_cache = loader.fetch_tvl_batch_historical(crypto_syms[:60])
        with open(tvl_cache_file, "wb") as f: pickle.dump(tvl_cache, f)

    # Binance Futures leverage history (free — open interest + funding rates)
    leverage_cache_file = "leverage_history_cache.pkl"
    if os.path.exists(leverage_cache_file) or args.daily:
        if os.path.exists(leverage_cache_file):
            print("[DATA] Loading cached leverage history...")
            with open(leverage_cache_file, "rb") as f:
                leverage_cache = pickle.load(f)
            print(f"  Loaded leverage history for {len(leverage_cache)} coins")
        else:
            leverage_cache = {}
    else:
        crypto_syms = list(master_price_df[
            master_price_df["asset_type"]=="CRYPTO"]["symbol"].unique()) \
            if not master_price_df.empty else []
        leverage_cache = loader.fetch_leverage_batch_historical(
            crypto_syms, from_date="2019-01-01")
        if leverage_cache:
            with open(leverage_cache_file, "wb") as f:
                pickle.dump(leverage_cache, f)
            print(f"  ✅ Leverage history cached for {len(leverage_cache)} coins")

    # DeveloperReport (scraped)
    devreport_cache = "devreport_cache.csv"
    if os.path.exists(devreport_cache):
        print("[DATA] Loading cached DeveloperReport data...")
        devreport_df = pd.read_csv(devreport_cache)
    else:
        devreport_df = loader.fetch_developerreport()
        devreport_df.to_csv(devreport_cache, index=False)

    # CryptoSlam NFT
    nft_cache = "nft_volume_cache.csv"
    if os.path.exists(nft_cache):
        print("[DATA] Loading cached NFT volume data...")
        nft_df = pd.read_csv(nft_cache)
    else:
        nft_df = loader.fetch_cryptoslam_nft()
        if not nft_df.empty: nft_df.to_csv(nft_cache, index=False)

    # Santiment historical — free tier, no key needed
    # dev_activity and active_addresses_24h confirmed free back to 2015
    sant_cache = "santiment_hist_cache.pkl"
    if os.path.exists(sant_cache) and not args.refresh_metrics:
        print("[DATA] Loading cached Santiment history...")
        with open(sant_cache, "rb") as f: sant_hist = pickle.load(f)
        print(f"  Loaded dev activity for {len(sant_hist)} coins")
    elif args.skip_santiment:
        print("[DATA] Santiment historical SKIPPED (--skip-santiment flag)")
        sant_hist = {}
    else:
        crypto_syms = list(master_price_df[
            master_price_df["asset_type"]=="CRYPTO"]["symbol"].unique())
        print(f"[DATA] Santiment free tier fetch for {len(crypto_syms)} coins...")
        sant_hist = loader.fetch_santiment_batch_historical(
            crypto_syms, "2012-01-01",
            datetime.utcnow().strftime("%Y-%m-%d"))
        with open(sant_cache, "wb") as f: pickle.dump(sant_hist, f)
        print(f"  ✅ Santiment history cached for {len(sant_hist)} coins")

    # LunarCrush historical (skip if no key or flag set)
    lc_cache = "lunarcrush_hist_cache.pkl"
    if os.path.exists(lc_cache) or args.skip_lunarcrush or LUNARCRUSH_PRO_KEY == "YOUR_LUNARCRUSH_PRO_KEY":
        if os.path.exists(lc_cache):
            print("[DATA] Loading cached LunarCrush history...")
            with open(lc_cache, "rb") as f: lc_hist = pickle.load(f)
        else:
            print("[DATA] LunarCrush historical SKIPPED")
            lc_hist = {}
    else:
        crypto_syms = list(master_price_df[master_price_df["asset_type"]=="CRYPTO"]["symbol"].unique()[:50])
        lc_hist     = loader.fetch_lunarcrush_batch_historical(
            crypto_syms, "2018-01-01", datetime.utcnow().strftime("%Y-%m-%d"))
        with open(lc_cache, "wb") as f: pickle.dump(lc_hist, f)

    # Current live data for Modules 3/5
    sant_current = loader.fetch_santiment_current()
    tvl_current  = loader.fetch_tvl_current()
    liq_current  = loader.fetch_coinglass_current()
    sent_current = loader.fetch_lunarcrush_current(cg_df["symbol"].tolist())

    # Inflation (pro)
    inflation_cache = "inflation_cache_pro.csv"
    if args.skip_pro_fetches and os.path.exists(inflation_cache):
        print("[DATA] Loading cached inflation rates...")
        inf_cache = pd.read_csv(inflation_cache)
        cg_df     = cg_df.merge(inf_cache, on="symbol", how="left")
    elif COINGECKO_PRO_KEY != "YOUR_COINGECKO_PRO_KEY":
        inf_map          = loader.fetch_all_inflation_pro(cg_df[cg_df["asset_type"]=="CRYPTO"])
        cg_df["inflation_pct"] = cg_df["symbol"].map(inf_map).fillna(-1)
        cg_df[["symbol","inflation_pct"]].to_csv(inflation_cache, index=False)
    else:
        cg_df["inflation_pct"] = -1.0
        print("[DATA] Inflation SKIPPED — CoinGecko Pro key not set")

    # NFT volume — refresh on --refresh-metrics or first run, else load cache
    nft_cache_file = "nft_volume_cache.csv"
    if args.daily and os.path.exists(nft_cache_file):
        nft_df = pd.read_csv(nft_cache_file)
        print(f"[DATA] NFT cache loaded ({len(nft_df)} chains)")
    elif args.refresh_metrics or not os.path.exists(nft_cache_file):
        nft_df = loader.fetch_cryptoslam_nft()
        if not nft_df.empty: nft_df.to_csv(nft_cache_file, index=False)
    else:
        nft_df = pd.read_csv(nft_cache_file) if os.path.exists(nft_cache_file) else pd.DataFrame()

    # Build live master for Modules 3/5
    master_live = cg_df.copy()
    for df, key in [(sant_current,"symbol"),(tvl_current,"symbol"),
                    (liq_current,"symbol"),(sent_current,"symbol")]:
        if not df.empty and key in df.columns:
            master_live = master_live.merge(df, on=key, how="left", suffixes=("","_dup"))
            master_live = master_live[[c for c in master_live.columns if not c.endswith("_dup")]]

    # Merge NFT activity flag
    if not nft_df.empty and "symbol" in nft_df.columns:
        master_live = master_live.merge(
            nft_df[["symbol","nft_volume_30d","nft_active"]],
            on="symbol", how="left", suffixes=("","_dup"))
        master_live = master_live[[c for c in master_live.columns if not c.endswith("_dup")]]
        master_live["nft_active"] = master_live["nft_active"].fillna(False)

    # Add Fear & Greed market-wide sentiment
    master_live["fear_greed_value"]  = fear_greed.get("fear_greed_value", 50)
    master_live["fear_greed_label"]  = fear_greed.get("fear_greed_label", "Neutral")
    master_live["fear_greed_7d_avg"] = fear_greed.get("fear_greed_7d_avg", 50)
    master_live["fear_greed_trend"]  = fear_greed.get("fear_greed_trend", "STABLE")

    for col in ["dev_activity_30d","user_activity_30d","whale_tx_30d",
                "tvl_usd","liq_24h_usd","galaxy_score","nft_volume_30d"]:
        if col not in master_live.columns: master_live[col] = 0
        master_live[col] = master_live[col].fillna(0)

    # ── Daily price update ────────────────────────────────────────────────────
    if args.daily:
        print("\n[DAILY] Running daily price update...")
        crypto_syms = list(master_price_df[
            master_price_df["asset_type"]=="CRYPTO"]["symbol"].unique()) \
            if not master_price_df.empty else []
        master_price_df = loader.fetch_daily_prices(
            crypto_syms, existing_df=master_price_df)
        # Save updated cache
        cg_pro_df_updated = master_price_df[
            master_price_df["symbol"].isin(
                cg_pro_df["symbol"].unique() if not cg_pro_df.empty else [])]
        if not cg_pro_df_updated.empty:
            cg_pro_df_updated.to_csv("cg_pro_history_cache.csv", index=False)
            print(f"  ✅ cg_pro_history_cache.csv updated with today's prices")

    # ── Build Module 6 live input DataFrame ──────────────────────────────────
    print("\n[MODULE 6] Assembling live input DataFrame...")
    # Determine current cycle window start
    current_cycle_start = "2022-07-01"  # 2028 cycle start
    if confirmed_cycles:
        # Find the most recent cycle that's in progress
        for ws, we, lbl in reversed(confirmed_cycles):
            if "2028" in lbl or "2026" in lbl or "2027" in lbl:
                current_cycle_start = ws
                break

    module6_input = loader.build_module6_input(
        master_price_df      = master_price_df,
        cg_df                = cg_df,
        lc_hist              = lc_hist,
        tvl_cache            = tvl_cache,
        sant_current         = sant_current if 'sant_current' in dir() else None,
        liq_current          = liq_current  if 'liq_current'  in dir() else None,
        nft_df               = nft_df,
        cycle_window_start   = current_cycle_start,
    )

    # Save module6 input for notebook use
    module6_input.to_csv("module6_input.csv", index=False)
    print(f"  ✅ Saved module6_input.csv ({len(module6_input)} coins)")
    discovery_df, confirmed_cycles = pd.DataFrame(), []
    if not master_price_df.empty and run_module in ("all","2","3","4","5","6","7","8"):
        discovery      = CycleDiscovery(master_price_df)
        discovery_df, confirmed_cycles = discovery.run(BULL_CYCLES_SEARCH)
        if not confirmed_cycles:
            print("  WARNING: no confirmed cycles — falling back to search windows.")
            confirmed_cycles = BULL_CYCLES_SEARCH

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 4 — Module 6 — Historical Backtester Pro
    # ──────────────────────────────────────────────────────────────────────────
    backtest_results = pd.DataFrame()
    metric_scores    = pd.DataFrame()
    if run_module in ("all","3","4"):
        # Build drawdown_df from confirmed cycles
        backtester   = HistoricalBacktesterPro(
            master_price_df, tvl_cache=tvl_cache,
            sant_hist=sant_hist, lc_hist=lc_hist,
            leverage_cache=leverage_cache,
            devreport_df=devreport_df)
        drawdown_df  = pd.DataFrame()
        if not master_price_df.empty:
            all_dd = []
            for window_start, window_end, label in confirmed_cycles:
                confirmed_bottom = None
                if not discovery_df.empty:
                    cd = discovery_df[(discovery_df["cycle"]==label)&(discovery_df["cycle_type"]=="FULL")]
                    if not cd.empty:
                        confirmed_bottom = str(pd.to_datetime(cd["low_date"]).min().date())
                for sym in master_price_df[master_price_df["asset_type"]=="CRYPTO"]["symbol"].unique():
                    dd = backtester.calc_drawdown(sym, window_start, window_end, confirmed_bottom)
                    if dd is not None:
                        all_dd.append({"symbol":sym,"drawdown_pct":dd,"cycle":label})
            if all_dd:
                drawdown_df = (pd.DataFrame(all_dd)
                               .sort_values("drawdown_pct")
                               .drop_duplicates("symbol", keep="first"))

        backtest_results = backtester.run_all_cycles(
            confirmed_cycles=confirmed_cycles, discovery_df=discovery_df)
        metric_scores    = backtester.score_metrics(backtest_results, cycle_types=["FULL"])

        if not backtest_results.empty:
            backtest_results.to_csv("m3_backtest_results.csv", index=False)
            metric_scores.to_csv("m3_metric_scores.csv", index=False)
            print(f"\n  [Module 3 Pro] Saved m3_backtest_results.csv + m3_metric_scores.csv")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 5 — Module 7 — Threshold Research Engine
    # ──────────────────────────────────────────────────────────────────────────
    if run_module in ("all","7") and not backtest_results.empty:
        researcher = ThresholdResearch(
            backtest_results, devreport_df=devreport_df, nft_df=nft_df)
        threshold_results = researcher.run()
        print(f"\n  [Module 7] All threshold research complete")
        print(f"  THRESHOLD_OVERRIDES now populated with data-derived values")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 6 — Module 8 — Leaderboards Pro
    # ──────────────────────────────────────────────────────────────────────────
    if run_module in ("all","8") and not backtest_results.empty:
        lb           = MetricLeaderboardsPro(backtest_results)
        leaderboards = lb.build_all_leaderboards(top_n=args.top,
                                                  confirmed_cycles=confirmed_cycles)
        if not leaderboards.empty:
            leaderboards.to_csv("m5_metric_leaderboards.csv", index=False)
            print(f"  [Module 5 Pro] Saved m5_metric_leaderboards.csv")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 7 — Module 6 — Scoring Model Pro
    # ──────────────────────────────────────────────────────────────────────────
    scored_df = pd.DataFrame()
    if run_module in ("all","6"):
        model = ScoringModelPro(
            backtest_results if not backtest_results.empty else None,
            threshold_overrides=THRESHOLD_OVERRIDES)

        # Use module6_input (has current drawdown + momentum) if available
        # Falls back to master_live for backward compatibility
        m6_input = module6_input if 'module6_input' in dir() and \
                   not module6_input.empty else master_live

        scored_df = model.score_all(
            m6_input,
            drawdown_df if 'drawdown_df' in dir() else pd.DataFrame(),
            devreport_df=devreport_df, nft_df=nft_df)

        if not scored_df.empty:
            out_cols = [c for c in [
                "model_rank","symbol","id","name","image",
                "market_cap_rank","current_price",
                "market_cap","inflation_pct","drawdown_pct","momentum_90d",
                "dev_activity_30d","user_activity_30d","whale_tx_30d",
                "tvl_usd","tvl_7d_change_pct","liq_24h_usd",
                "galaxy_score","score_total","score_dev","score_drawdown",
                "score_inflation","score_user","score_tvl","score_liq",
                "bonus_momentum","bonus_whale","bonus_sentiment","bonus_tvl",
                "bonus_devreport","bonus_multi_signal","multi_signal_count",
                "bcb_flags","ath_candidate","exchange_token",
                "new_coin_exemption","scoring_pathway","cycle_type","tier",
            ] if c in scored_df.columns]
            scored_df[out_cols].to_csv("m6_combined_scores.csv", index=False)
            print(f"  [Module 6 Pro] Saved m6_combined_scores.csv "
                  f"({len(scored_df)} coins × {len(out_cols)} cols)")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8 — Module 7 — Cycle Dashboard Pro
    # ──────────────────────────────────────────────────────────────────────────
    if run_module in ("all","7") and not backtest_results.empty:
        dashboard     = CycleDashboardPro(backtest_results, scored_df)
        cycle_results = dashboard.build_cycle_summary(confirmed_cycles=confirmed_cycles)
        if not cycle_results.empty:
            cycle_results.to_csv("m7_cycle_results.csv", index=False)
            print(f"  [Module 7 Pro] Saved m7_cycle_results.csv")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 9 — Module 8 — Live Model Pro
    # ──────────────────────────────────────────────────────────────────────────
    live_df, cycle_info = pd.DataFrame(), {}
    if run_module in ("all","8") and not scored_df.empty:
        live_model  = LiveModelPro()
        live_df, cycle_info = live_model.run(scored_df, sant_hist=sant_hist,
                                               lc_hist=lc_hist, fear_greed=fear_greed)
        if not live_df.empty:
            live_df.to_csv("m8_live_model.csv", index=False)
            print(f"  [Module 8 Pro] Saved m8_live_model.csv")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 10 — Module 8b — Coin Expectations + Three Bucket Portfolio
    # ──────────────────────────────────────────────────────────────────────────
    if run_module in ("all","8") and not scored_df.empty:
        exp_df = live_model.build_coin_expectations(
            scored_df,
            backtest_results if not backtest_results.empty else pd.DataFrame())
        if not exp_df.empty:
            live_model.build_three_bucket_portfolio(exp_df, scored_df)

    # ──────────────────────────────────────────────────────────────────────────
    # FINAL — Merged report + status
    # ──────────────────────────────────────────────────────────────────────────
    if not live_df.empty:
        live_df.to_csv("full_report.csv", index=False)

    if cycle_info:
        print_section("MACRO CYCLE CONTEXT")
        print(f"  BTC Dominance:  {cycle_info.get('btc_dominance')}%")
        print(f"  Cycle Signal:   {cycle_info.get('dominance_signal')}")
        print(f"  Recommendation: {cycle_info.get('recommendation')}")
        print(f"  Stablecoin MC:  ${cycle_info.get('stablecoin_mc_usd',0):,.0f}")

    print_section("PRO RUN COMPLETE")
    all_outputs = [
        "m2_cycle_discovery.csv","m4_threshold_drawdown.csv",
        "m4_threshold_inflation.csv","m4_threshold_dev.csv",
        "m4_threshold_tvl.csv","m4_threshold_momentum.csv",
        "m4_threshold_sentiment.csv","m4_metric_correlations.csv",
        "m4_cross_cycle_stability.csv","m4_portfolio_simulation.csv",
        "m4_optimal_thresholds.csv","m3_backtest_results.csv",
        "m3_metric_scores.csv","m5_metric_leaderboards.csv",
        "m6_combined_scores.csv","m7_cycle_results.csv",
        "m8_live_model.csv","m8_coin_expectations.csv",
        "m8_three_bucket_portfolio.csv","full_report.csv",
    ]
    for fname in all_outputs:
        status = "✅" if os.path.exists(fname) else "⬜"
        print(f"  {status} {fname}")
    print("\n  All CSV files ready for Power BI import.")
    print("  PNG charts saved for each threshold sweep curve.")


if __name__ == "__main__":
    main()

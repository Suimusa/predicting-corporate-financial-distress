"""
data_loader.py
==============
CrisisNet dataset loader and preprocessor.
Downloads from Hugging Face and prepares a unified modelling DataFrame.
"""

import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import gridspec

warnings.filterwarnings("ignore")

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. DOWNLOAD FROM HUGGING FACE
# ─────────────────────────────────────────────
def download_crisisnet():
    """Download CrisisNet dataset from Hugging Face Hub."""
    try:
        from huggingface_hub import snapshot_download
        print("Downloading CrisisNet dataset from Hugging Face...")
        path = snapshot_download(
            repo_id="Sashank-810/crisisnet-dataset",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "crisisnet"),
        )
        print(f"Downloaded to: {path}")
        return path
    except Exception as e:
        print(f"Download failed: {e}")
        print("Generating synthetic data for demonstration...")
        return None


# ─────────────────────────────────────────────
# 2.  DATA GENERATOR (fallback)
# ─────────────────────────────────────────────
def generate_synthetic_data(n_companies=40, n_quarters=40, distress_rate=0.05, seed=42):
    """
    Generate realistic synthetic CrisisNet-style data for demonstration.
    Mirrors the actual dataset structure: financial statements + market + macro + labels.
    """
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    companies = [f"COMP_{str(i).zfill(3)}" for i in range(1, n_companies + 1)]
    quarters = pd.date_range("2015-01-01", periods=n_quarters, freq="QE")

    rows = []
    for comp in companies:
        is_distressed_company = rng.random() < 0.30
        for i, q in enumerate(quarters):
            distress_flag = int(is_distressed_company and i > n_quarters * 0.6 and rng.random() < 0.25)

            # Financial statement features
            revenue = rng.lognormal(mean=7, sigma=1.2)
            ebit = revenue * rng.normal(0.12, 0.08) if not distress_flag else revenue * rng.normal(-0.05, 0.1)
            total_assets = revenue * rng.lognormal(1.0, 0.5)
            total_liabilities = total_assets * (rng.beta(2, 3) + (0.3 if distress_flag else 0))
            total_equity = max(total_assets - total_liabilities, 0.01)
            current_assets = total_assets * rng.beta(2, 5)
            current_liabilities = current_assets * rng.beta(3, 2) * (1.5 if distress_flag else 1.0)
            retained_earnings = total_equity * rng.normal(0.4, 0.2)
            net_income = ebit * rng.normal(0.7, 0.2)
            operating_cf = net_income * rng.normal(1.1, 0.3)
            market_cap = total_equity * rng.lognormal(0.5, 0.8) * (0.4 if distress_flag else 1.0)

            # Derived financial ratios (Altman Z-Score components + extras)
            wc_ta = (current_assets - current_liabilities) / (total_assets + 1e-6)
            re_ta = retained_earnings / (total_assets + 1e-6)
            ebit_ta = ebit / (total_assets + 1e-6)
            mve_tl = market_cap / (total_liabilities + 1e-6)
            sales_ta = revenue / (total_assets + 1e-6)
            current_ratio = current_assets / (current_liabilities + 1e-6)
            debt_to_equity = total_liabilities / (total_equity + 1e-6)
            roa = net_income / (total_assets + 1e-6)
            roe = net_income / (total_equity + 1e-6)
            profit_margin = net_income / (revenue + 1e-6)
            ocf_ratio = operating_cf / (current_liabilities + 1e-6)
            leverage = total_liabilities / (total_assets + 1e-6)
            interest_coverage = ebit / max(revenue * 0.03, 1e-6)

            # Market features
            stock_return = rng.normal(-0.15 if distress_flag else 0.02, 0.12)
            stock_volatility = rng.lognormal(-3 + (0.5 if distress_flag else 0), 0.4)
            price_to_book = market_cap / (total_equity + 1e-6)
            volume_change = rng.normal(0.1 if distress_flag else 0.02, 0.2)

            # Macroeconomic features
            vix = rng.normal(22 + (8 if distress_flag else 0), 5)
            hy_spread = rng.normal(450 + (200 if distress_flag else 0), 80)
            treasury_10y = rng.normal(2.5, 0.8)
            oil_price = rng.lognormal(4.0, 0.3)
            gdp_growth = rng.normal(2.0 - (1.5 if distress_flag else 0), 0.8)
            unemployment = rng.normal(5.5 + (2 if distress_flag else 0), 0.8)

            rows.append({
                "company_id": comp,
                "date": q,
                # Raw financials
                "revenue": revenue,
                "ebit": ebit,
                "net_income": net_income,
                "total_assets": total_assets,
                "total_liabilities": total_liabilities,
                "total_equity": total_equity,
                "current_assets": current_assets,
                "current_liabilities": current_liabilities,
                "retained_earnings": retained_earnings,
                "operating_cf": operating_cf,
                "market_cap": market_cap,
                # Financial ratios
                "wc_ta": wc_ta,           # Working Capital / Total Assets
                "re_ta": re_ta,           # Retained Earnings / Total Assets
                "ebit_ta": ebit_ta,       # EBIT / Total Assets
                "mve_tl": mve_tl,         # Market Value Equity / Total Liabilities
                "sales_ta": sales_ta,     # Sales / Total Assets
                "current_ratio": current_ratio,
                "debt_to_equity": debt_to_equity,
                "roa": roa,
                "roe": roe,
                "profit_margin": profit_margin,
                "ocf_ratio": ocf_ratio,
                "leverage": leverage,
                "interest_coverage": interest_coverage,
                # Market features
                "stock_return": stock_return,
                "stock_volatility": stock_volatility,
                "price_to_book": price_to_book,
                "volume_change": volume_change,
                # Macro features
                "vix": vix,
                "hy_spread": hy_spread,
                "treasury_10y": treasury_10y,
                "oil_price": oil_price,
                "gdp_growth": gdp_growth,
                "unemployment": unemployment,
                # Label
                "distress_label": distress_flag,
            })

    df = pd.DataFrame(rows)
    df.to_parquet(PROCESSED_DIR / "crisisnet_processed.parquet", index=False)
    df.to_csv(PROCESSED_DIR / "crisisnet_processed.csv", index=False)
    print(f"Synthetic dataset created: {len(df)} rows, {df['distress_label'].mean():.2%} distress rate")
    return df


# ─────────────────────────────────────────────
# 3. MAIN LOAD FUNCTION
# ─────────────────────────────────────────────
def load_data(force_synthetic=False):
    """Load processed data; download or generate if not present."""
    processed_path = PROCESSED_DIR / "crisisnet_processed.parquet"

    if processed_path.exists() and not force_synthetic:
        print("Loading cached processed data...")
        return pd.read_parquet(processed_path)

    if not force_synthetic:
        path = download_crisisnet()
        if path:
            # Parse actual CrisisNet files if download succeeded
            return _parse_crisisnet(path)

    return generate_synthetic_data()


def _parse_crisisnet(raw_path):
    """Attempt to parse actual CrisisNet files; fall back to synthetic on error."""
    try:
        raw = Path(raw_path)
        csvs = list(raw.rglob("*.csv")) + list(raw.rglob("*.parquet"))
        if not csvs:
            raise FileNotFoundError("No CSV/Parquet files found in downloaded dataset.")
        print(f"Found {len(csvs)} data files. Parsing...")
        dfs = []
        for f in csvs[:5]:
            try:
                df = pd.read_csv(f) if str(f).endswith(".csv") else pd.read_parquet(f)
                dfs.append(df)
            except Exception:
                pass
        if dfs:
            combined = pd.concat(dfs, ignore_index=True)
            combined.to_parquet(PROCESSED_DIR / "crisisnet_processed.parquet", index=False)
            return combined
    except Exception as e:
        print(f"Parsing failed ({e}), using synthetic data.")
    return generate_synthetic_data()


# ─────────────────────────────────────────────
# 4. FEATURE DEFINITIONS
# ─────────────────────────────────────────────
ALTMAN_FEATURES = ["wc_ta", "re_ta", "ebit_ta", "mve_tl", "sales_ta"]

FINANCIAL_FEATURES = [
    "wc_ta", "re_ta", "ebit_ta", "mve_tl", "sales_ta",
    "current_ratio", "debt_to_equity", "roa", "roe",
    "profit_margin", "ocf_ratio", "leverage", "interest_coverage",
]

MARKET_FEATURES = [
    "stock_return", "stock_volatility", "price_to_book", "volume_change",
]

MACRO_FEATURES = [
    "vix", "hy_spread", "treasury_10y", "oil_price", "gdp_growth", "unemployment",
]

ALL_FEATURES = FINANCIAL_FEATURES + MARKET_FEATURES + MACRO_FEATURES
TARGET = "distress_label"


if __name__ == "__main__":
    df = load_data(force_synthetic=True)
    print(df.head())
    print(df.dtypes)
    print(f"Shape: {df.shape}")
    print(f"Distress rate: {df[TARGET].mean():.2%}")

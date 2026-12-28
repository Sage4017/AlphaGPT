
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PATHS AND DATA LOADING
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
clean_dir = PROJECT_ROOT / "data" / "clean"

open_ = pd.read_parquet(clean_dir / "open.parquet")
close = pd.read_parquet(clean_dir / "close.parquet")
high = pd.read_parquet(clean_dir / "high.parquet")
low = pd.read_parquet(clean_dir / "low.parquet")
returns = pd.read_parquet(clean_dir / "returns.parquet")

# Ensure consistent ordering
open_ = open_.sort_index().sort_index(axis=1)
close = close.reindex(index=open_.index, columns=open_.columns)
high = high.reindex(index=open_.index, columns=open_.columns)
low = low.reindex(index=open_.index, columns=open_.columns)
returns = returns.reindex(index=open_.index, columns=open_.columns)

e = 1e-8

# --------------------------------------------------
# 2. HELPER CALCULATIONS
# --------------------------------------------------

daily_range = (high - low).replace(0, np.nan)

# Daily return volatility
vol_5 = returns.rolling(5, min_periods=5).std()
vol_20 = returns.rolling(20, min_periods=20).std()

# Moving averages
ma_10 = close.rolling(10, min_periods=10).mean()
ma_20 = close.rolling(20, min_periods=20).mean()
ma_50 = close.rolling(50, min_periods=50).mean()

# --------------------------------------------------
# 3. MOMENTUM / TREND
# --------------------------------------------------

# 1. Kaufman's Efficiency Ratio
efficiency_ratio = (
    close.diff(10).abs()
    / (close.diff().abs().rolling(10, min_periods=10).sum() + e)
)

# 2. 12-1 Momentum (skip most recent 21 trading days)
momentum_12_1 = close.shift(21) / close.shift(252) - 1

# 3. Volatility-scaled Momentum
vol_scaled_momentum = (
    (close / close.shift(20) - 1)
    / (vol_20 + e)
)

# 4. 52-week High Proximity
week_high_proximity = (
    close / high.rolling(252, min_periods=252).max() - 1
)

# 5. Momentum Acceleration
momentum_10 = close / close.shift(10) - 1
previous_momentum_10 = close.shift(10) / close.shift(20) - 1

momentum_acceleration = momentum_10 - previous_momentum_10

# --------------------------------------------------
# 4. PRICE ACTION / REVERSAL
# --------------------------------------------------

# 6. Overnight vs Intraday Return Split
overnight_return = np.log(open_ / close.shift(1))
intraday_return = np.log(close / open_)

on_id = (
    overnight_return.rolling(10, min_periods=10).sum()
    - intraday_return.rolling(10, min_periods=10).sum()
)

# 7. WQ Alpha #101 (Body-to-Range)
alpha101 = (close - open_) / (daily_range + e)

# 8. Overnight Gap Reversal
gaprev = -overnight_return

# 9. Upper / Lower Shadow Asymmetry
body_top = np.maximum(open_, close)
body_bottom = np.minimum(open_, close)

shadow_asym = (
    (high - body_top) - (body_bottom - low)
) / (daily_range + e)

# 10. Short-Term Reversal
short_reversal = -(close / close.shift(5) - 1)

# --------------------------------------------------
# 5. PRICE STRUCTURE
# --------------------------------------------------

# 11. Distance from 20-day Moving Average
ma_dist_20 = close / ma_20 - 1

# 12. Distance from 50-day Moving Average
ma_dist_50 = close / ma_50 - 1

# 13. 10-day Price Reversal
reversal_10 = -(close / close.shift(10) - 1)

# 14. Close Position in Daily Range
close_pos = (close - low) / (daily_range + e)

# 15. Intraday Reversal
intraday_reversal = -intraday_return

# --------------------------------------------------
# 6. VOLATILITY / RISK
# --------------------------------------------------

# 16. Parkinson Volatility
log_hl_sq = np.log(high / low) ** 2

parkinson_vol = np.sqrt(
    log_hl_sq.rolling(20, min_periods=20).mean()
    / (4 * np.log(2))
)

# 17. Garman-Klass Volatility
log_co_sq = np.log(close / open_) ** 2

gk_variance = (
    0.5 * log_hl_sq
    - (2 * np.log(2) - 1) * log_co_sq
)

garman_klass_vol = np.sqrt(
    gk_variance.rolling(20, min_periods=20)
    .mean()
    .clip(lower=0)
)

# 18. Downside-to-Upside Semivariance
down_sq = returns.clip(upper=0) ** 2
up_sq = returns.clip(lower=0) ** 2

semivar_ratio = (
    down_sq.rolling(20, min_periods=20).sum()
    / (up_sq.rolling(20, min_periods=20).sum() + e)
)

# 19. Realized Skewness
realized_skew = returns.rolling(
    20, min_periods=20
).skew()

# 20. Volatility of Volatility
vol_of_vol = (
    vol_5.rolling(20, min_periods=20).std()
    / (vol_5.rolling(20, min_periods=20).mean() + e)
)

# --------------------------------------------------
# 7. COLLECT ALL 20 FACTORS
# --------------------------------------------------

alpha_factors = {
    "efficiency_ratio": efficiency_ratio,
    "momentum_12_1": momentum_12_1,
    "vol_scaled_momentum": vol_scaled_momentum,
    "week_high_proximity": week_high_proximity,
    "momentum_acceleration": momentum_acceleration,

    "on_id": on_id,
    "alpha101": alpha101,
    "gaprev": gaprev,
    "shadow_asym": shadow_asym,
    "short_reversal": short_reversal,

    "ma_dist_20": ma_dist_20,
    "ma_dist_50": ma_dist_50,
    "reversal_10": reversal_10,
    "close_pos": close_pos,
    "intraday_reversal": intraday_reversal,

    "parkinson_vol": parkinson_vol,
    "garman_klass_vol": garman_klass_vol,
    "semivar_ratio": semivar_ratio,
    "realized_skew": realized_skew,
    "vol_of_vol": vol_of_vol,
}

# --------------------------------------------------
# 8. BASIC DIAGNOSTICS
# --------------------------------------------------

print("\n========== ALPHA FACTOR DIAGNOSTICS ==========")

for name, df in alpha_factors.items():

    infinite_count = np.isinf(df.to_numpy()).sum()

    print(f"\n{name}")
    print("Shape:", df.shape)
    print("Missing:", round(df.isna().mean().mean() * 100, 2), "%")
    print("Infinite:", infinite_count)
    print("Mean:", df.stack().mean())
    print("Std:", df.stack().std())

# --------------------------------------------------
# 9. SAVE FACTORS
# --------------------------------------------------

alpha_dir = clean_dir / "alpha_factors"
alpha_dir.mkdir(parents=True, exist_ok=True)

for name, df in alpha_factors.items():

    df = df.replace([np.inf, -np.inf], np.nan)

    df.to_parquet(alpha_dir / f"{name}.parquet")

print("\n==============================================")
print("Successfully calculated and saved all 20 factors.")
print("Saved to:", alpha_dir)
print("==============================================")

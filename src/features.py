import pandas as pd
import numpy as np
from pathlib import Path

clean_dir = Path(r"C:\Users\Adil\Desktop\AlphaGPT\data\clean")

close = pd.read_parquet(clean_dir/"close.parquet")
high = pd.read_parquet(clean_dir / "high.parquet")
low = pd.read_parquet(clean_dir / "low.parquet")
volume = pd.read_parquet(clean_dir / "volume.parquet")

#returns

ret_1 = close.pct_change(1)
ret_5 = close.pct_change(5)
ret_20 = close.pct_change(20)

vol_20 = ret_1.rolling(20,min_periods=20).std()
vol_avg_20 = vol_20.rolling(20,min_periods=20).mean()
volume_ratio = volume / vol_avg_20.replace(0, np.nan)

#RSI
delta = close.diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
avg_loss = loss.ewm(
    alpha=1/14, adjust=False, min_periods=14
).mean()
rs = avg_gain / avg_loss.replace(0, np.nan)
rsi_14 = 100 - (100 / (1 + rs))
rsi_14 = rsi_14.mask(
    (avg_loss == 0) & (avg_gain > 0), 100
)


# 5. Moving average distance
ma_20 = close.rolling(20, min_periods=20).mean()
ma_dist_20 = close / ma_20 - 1

# 6. Intraday range
range_ratio = (high - low) / close

# 7. Closing position
daily_range = (high - low).replace(0, np.nan)
close_pos = (close - low) / daily_range

# 8. Price-volume correlation
volume_returns = volume.pct_change(fill_method=None)

corr_pv_10 = ret_1.rolling(10, min_periods=10).corr(
    volume_returns
)


features = {
    "ret_1": ret_1,
    "ret_5": ret_5,
    "ret_20": ret_20,
    "vol_20": vol_20,
    "volume_ratio": volume_ratio,
    "rsi_14": rsi_14,
    "ma_dist_20": ma_dist_20,
    "range_ratio": range_ratio,
    "close_pos": close_pos,
    "corr_pv_10": corr_pv_10
}


#feature_dir = clean_dir/ "features"
#feature_dir.mkdir(parents=True, exist_ok=True)

#for name,table in features.items():
    #table.to_parquet(feature_dir/f"{name}.parquet")

for name,table in features.items():
    total = table.size
    missing = table.isna().sum().sum()
    print(f"{name}: " 
          f"{missing:,}/ {total:,}"
          f"({missing/total * 100:.2f})")
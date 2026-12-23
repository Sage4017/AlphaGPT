import pandas as pd
import numpy as np
from pathlib import Path

clean_dir = Path(r"C:\Users\Adil\Desktop\AlphaGPT\data\clean")

close = pd.read_parquet(clean_dir/"close.parquet")
high = pd.read_parquet(clean_dir / "high.parquet")
low = pd.read_parquet(clean_dir / "low.parquet")
volume = pd.read_parquet(clean_dir / "volume.parquet")
open = pd.read_parquet(clean_dir/"open.parquet")
valid_mask = pd.read_parquet(clean_dir/"valid_mask.parquet")
returns = pd.read_parquet(clean_dir/"returns.parquet")


#to avoid lookahead we take shift(-1) to see the next day close
future_returns = (close.shift(-6)/close.shift(-1)) - 1

eligible = valid_mask & future_returns.notna()
future_returns = future_returns.where(eligible)

daily_average = future_returns.mean(axis=1)

target = future_returns.sub(daily_average, axis=0)

#target.to_parquet(clean_dir / "target.parquet")



from pathlib import Path
import pandas as pd

feature_dir = clean_dir / "features"

features = {
    file.stem: pd.read_parquet(file)
    for file in feature_dir.glob("*.parquet")
}

X = pd.concat({name:df.stack() for name,df in features.items()},axis = 1)

y = target.stack().rename("target")
dataset = X.join(y, how="inner")
dataset = dataset.dropna()

dates = pd.DatetimeIndex(
    dataset.index.get_level_values(0).unique()
).sort_values()

print(dates.min(), dates.max())
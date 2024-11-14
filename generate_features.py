import pandas as pd
import numpy as np

# Create sample features data
np.random.seed(42)
n_samples = 10000

data = {
    "amt_z": np.random.randn(n_samples),
    "time_since_last": np.random.exponential(2, n_samples),
    "Class": np.random.binomial(1, 0.001, n_samples),  # 0.1% anomalies
}

df = pd.DataFrame(data)
df.to_parquet("features.parquet", index=False)
print(f"Created features.parquet with {len(df)} rows")

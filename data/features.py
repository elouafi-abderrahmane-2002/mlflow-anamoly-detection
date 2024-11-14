from pyspark.sql import SparkSession
from pyspark.sql.functions import col, stddev, mean, lag, when, window, count
from pyspark.sql.window import Window
import os

# Initialize Spark session
spark = (
    SparkSession.builder.appName("FraudFeatures")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

data_path = os.getenv("DATA_PATH", "data/creditcard.csv")
try:
    df = spark.read.csv(data_path, header=True, inferSchema=True, sep=",")
except Exception as e:
    print(f"Warning: Could not load {data_path}. Using synthetic data. Error: {e}")
    # Fallback to synthetic data generation
    import pandas as pd
    import numpy as np

    np.random.seed(42)
    n = 10000
    pdf = pd.DataFrame(
        {
            "Time": np.arange(n),
            "Amount": np.random.gamma(shape=2, scale=100, size=n),
            "Class": np.random.binomial(1, 0.001, n),
        }
    )
    df = spark.createDataFrame(pdf)

# Feature engineering (velocity, z-score, time since last)
windowSpec = Window.partitionBy("Class").orderBy("Time")
windowAll = Window.partitionBy().orderBy("Time")

df_features = (
    df.withColumn(
        "amt_z",
        (col("Amount") - mean("Amount").over(windowAll))
        / (stddev("Amount").over(windowAll) + 1e-6),
    )
    .withColumn("time_since_last", col("Time") - lag("Time", 1, 0).over(windowSpec))
    .withColumn(
        "amt_ma_5",
        mean("Amount").over(Window.partitionBy().orderBy("Time").rangeBetween(-4, 0)),
    )
    .filter(col("Amount").isNotNull())
)

# Keep target variable for evaluation
df_final = df_features.select("amt_z", "time_since_last", "amt_ma_5", "Class")

# Output path
output_path = os.getenv("OUTPUT_PATH", "features.parquet")
df_final.coalesce(1).write.mode("overwrite").parquet(output_path)
print(f"Features ready: {df_final.count()} samples saved to {output_path}")

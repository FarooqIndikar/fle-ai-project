import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# Load processed dataset
df = pd.read_csv("data/processed_fle_data.csv")


# Select features for clustering
features = df[[
    "units_produced",
    "idle_time",
    "error_rate",
    "efficiency_score"
]]


# Standardize features
scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)


# Apply KMeans
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

df["cluster"] = kmeans.fit_predict(scaled_features)


# Show cluster assignments
print(df[["employee_id", "cluster"]].head())


# Save results
df.to_csv("data/clustered_fle_data.csv", index=False)


print("Clustering completed")

plt.scatter(
    df["units_produced"],
    df["idle_time"],
    c=df["cluster"]
)

plt.xlabel("Units Produced")

plt.ylabel("Idle Time")

plt.title("Employee Performance Clusters")

plt.show()

cluster_summary = df.groupby("cluster")[[
    "units_produced",
    "idle_time",
    "error_rate"
]].mean()

print(cluster_summary)

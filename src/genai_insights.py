import pandas as pd

# Load clustered data
df = pd.read_csv("data/clustered_fle_data.csv")

# Cluster summary
summary = df.groupby("cluster")[[
    "units_produced",
    "idle_time",
    "error_rate"
]].mean()

print(summary)


def generate_insight(cluster, units, idle, error):

    insight = f"""
Cluster {cluster} Analysis

Average Units Produced: {units}
Average Idle Time: {idle}
Average Error Rate: {error}

Insight:
"""

    if idle > 50:
        insight += "High idle time detected. Possible machine downtime or workflow bottlenecks.\n"

    if error > 0.03:
        insight += "High error rate observed. Worker training or quality checks recommended.\n"

    if units > 600:
        insight += "This cluster represents high-performing employees.\n"

    if units < 450:
        insight += "Low productivity cluster. Performance improvement plan recommended.\n"

    return insight


# Generate insights
for cluster in summary.index:

    units = summary.loc[cluster, "units_produced"]
    idle = summary.loc[cluster, "idle_time"]
    error = summary.loc[cluster, "error_rate"]

    insight = generate_insight(cluster, units, idle, error)

    print(insight)
    
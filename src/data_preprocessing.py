import pandas as pd
""" 
1.Load dataset

2.Data cleaning

3.Feature engineering

4.Save processed dataset
"""

def load_data(path):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    
    # remove duplicates
    df = df.drop_duplicates()

    # handle missing values
    df = df.dropna()

    return df


def feature_engineering(df):

    # labour productivity
    df["labour_productivity"] = df["units_produced"] / df["shift_hours"]

    # efficiency score
    df["efficiency_score"] = (
        df["machine_utilization"] * 0.5
        + (1 - df["error_rate"]) * 0.3
        + (1 - df["idle_time"]/100) * 0.2
    )

    return df


def save_processed_data(df):

    df.to_csv("data/processed_fle_data.csv", index=False)


def main():

    df = load_data("data/fle_labour_data.csv")

    df = clean_data(df)

    df = feature_engineering(df)

    save_processed_data(df)

    print("Data preprocessing completed.")


if __name__ == "__main__":
    main()
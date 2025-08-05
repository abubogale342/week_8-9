import pandas as pd

from engineer_fraud_analysis import engineer_fraud_features

print("Feature interaction")
print("\n")

merged_df = pd.read_csv("./data/merged_df.csv")

# Apply feature engineering
df_engineered = engineer_fraud_features(merged_df)

df_engineered.to_csv("./data/df_engineered.csv", index=False)

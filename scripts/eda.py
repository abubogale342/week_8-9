import pandas as pd

from bivariate_analysis import plot_bivariate_analysis, plot_correlation_matrix
from map_ip_to_country import map_ip_to_country
from univariate_analysis import plot_univariate_analysis

credit_card_df = pd.read_csv("./data/creditcard.csv")

fraud_data_df = pd.read_csv("./data/Fraud_Data.csv")

ip_address_to_country_df = pd.read_csv("./data/IpAddress_to_Country.csv")

# Check for null values
print(credit_card_df.isnull().sum())
print("\n")
print(fraud_data_df.isnull().sum())
print("\n")
print(ip_address_to_country_df.isnull().sum())
print("\n")

# Check for duplicate values
print(credit_card_df.duplicated().sum())
print("\n")
print(fraud_data_df.duplicated().sum())
print("\n")
print(ip_address_to_country_df.duplicated().sum())
print("\n")

# Show the duplicate rows
duplicates = credit_card_df[credit_card_df.duplicated(keep=False)]

# Check if any duplicates are in the fraud class
duplicate_frauds = duplicates[duplicates['Class'] == 1]

# Check the distribution of duplicate counts
credit_card_duplicate_counts = duplicates.groupby(list(duplicates.columns)).size().reset_index(name='duplicate_count')

credit_card_df_clean = credit_card_df.copy()

# Split the data into fraud and non-fraud cases
non_fraud = credit_card_df_clean[credit_card_df_clean['Class'] == 0]
fraud = credit_card_df_clean[credit_card_df_clean['Class'] == 1]

# Remove duplicates from non-fraud cases
non_fraud = non_fraud.drop_duplicates(keep='first')
credit_card_df_clean = pd.concat([non_fraud, fraud])

# univariate analysis
print(credit_card_df_clean.columns)
print("\n")

print(fraud_data_df.head(5))
print("\n")

plot_univariate_analysis(credit_card_df_clean, 'Amount')
plot_univariate_analysis(fraud_data_df, 'purchase_value')   
plot_univariate_analysis(ip_address_to_country_df, 'country', target='class')   

plot_univariate_analysis(
    credit_card_df_clean, 
    'Amount', 
    target='Class',
)

# # Bivariate analysis
plot_bivariate_analysis(
    credit_card_df_clean,
    x_col='Amount',
    y_col='Time',
    hue='Class',
    output_dir='plots/credit_card'
)

# # Correlation matrix for numeric columns
plot_correlation_matrix(
    credit_card_df_clean,
    output_dir='plots/credit_card',
    figsize=(20, 16)
)

# Bivariate analysis
plot_bivariate_analysis(
    fraud_data_df,
    x_col='purchase_value',
    y_col='purchase_time',
    hue='class',
    output_dir='plots/fraud_data'
)

# Correlation matrix for numeric columns
plot_correlation_matrix(
    fraud_data_df,
    output_dir='plots/fraud_data',
    figsize=(20, 16)
)

# merge ip_address_to_country_df with fraud_data_df
merged_df = map_ip_to_country(fraud_data_df, ip_address_to_country_df)

merged_df.to_csv("./data/merged_df.csv", index=False)

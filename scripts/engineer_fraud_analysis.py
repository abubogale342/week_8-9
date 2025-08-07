import pandas as pd

def engineer_fraud_features(df, 
                          user_col='user_id',
                          signup_col='signup_time', 
                          purchase_col='purchase_time',
                          amount_col='purchase_value'):
    """
    Engineer features for fraud detection including time-based and transaction patterns.
    """
    # Ensure datetime
    df[signup_col] = pd.to_datetime(df[signup_col])
    df[purchase_col] = pd.to_datetime(df[purchase_col])
    
    # 1. Time since signup (in hours)
    df['hours_since_signup'] = (df[purchase_col] - df[signup_col]).dt.total_seconds() / 3600
    
    # 2. Time-based features
    df['hour_of_day'] = df[purchase_col].dt.hour
    df['day_of_week'] = df[purchase_col].dt.dayofweek  # Monday=0, Sunday=6
    df['is_weekend'] = df[purchase_col].dt.dayofweek >= 5
    
    # Sort by user and purchase time
    df = df.sort_values([user_col, purchase_col])
    
    # 3. Transaction velocity (time since last transaction in minutes)
    df['mins_since_last_txn'] = df.groupby(user_col)[purchase_col].diff().dt.total_seconds() / 60
    
    # Helper function for rolling calculations
    def rolling_count(group, time_col, window='24h'):
        return group.rolling(window, on=time_col, closed='left').count()[time_col]
    
    def rolling_sum(group, value_col, time_col, window='24h'):
        return group.rolling(window, on=time_col, closed='left')[value_col].sum()
    
    # 4. Transaction frequency (count in last 24 hours)
    df['txn_count_24h'] = df.groupby(user_col, group_keys=False).apply(
        lambda x: rolling_count(x, purchase_col, '24h')
    ).fillna(0)
    
    # 5. Spending velocity (amount in last 24 hours)
    df['spend_24h'] = df.groupby(user_col, group_keys=False).apply(
        lambda x: rolling_sum(x, amount_col, purchase_col, '24h')
    ).fillna(0)
    
    return df

def check_data_readiness(df, target_col='class'):
    """Check if data is ready for modeling preprocessing."""
    print("\n=== Data Readiness Check ===")
    
    # 1. Check class distribution
    print("\n1. Class Distribution:")
    print(df[target_col].value_counts(normalize=True).mul(100))
    
    # 2. Check data types
    print("\n2. Data Types:")
    print(df.dtypes)
    
    # 3. Check for missing values
    print("\n3. Missing Values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    
    # 4. Check numerical features range
    print("\n4. Numerical Features Summary:")
    print(df.describe().T)
    
    # 5. Check categorical features
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    print("\n5. Categorical Features:")
    print(categorical_cols)
    
    return df
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import numpy as np

def preprocess_data(df, target_col='class', test_size=0.2, random_state=42):
    """
    Preprocess the data with feature engineering, encoding, and scaling.
    
    Returns:
    - X_train, X_test, y_train, y_test: Split and preprocessed data
    - preprocessor: Fitted preprocessing pipeline
    """
    # Create a copy to avoid modifying the original
    df = df.copy()
    
    # 1. Convert timestamps
    df['signup_time'] = pd.to_datetime(df['signup_time'])
    df['purchase_time'] = pd.to_datetime(df['purchase_time'])
    
    # 2. Handle missing values in country
    df['country'] = df['country'].fillna('Unknown')
    
    # 3. Feature engineering (using our previous function)
    from engineer_fraud_analysis import engineer_fraud_features
    df = engineer_fraud_features(df)
    
    # 4. Define features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 5. Define preprocessing for different column types
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Remove target and datetime columns if they exist
    for col in [target_col, 'signup_time', 'purchase_time']:
        if col in numeric_features:
            numeric_features.remove(col)
        if col in categorical_features:
            categorical_features.remove(col)
    
    # 6. Create preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # 7. Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # 8. Create full pipeline with SMOTE
    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=random_state))
    ])
    
    # 9. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 10. Fit and transform the training data
    X_train = pipeline.fit_transform(X_train, y_train)
    
    # 11. Only transform the test data
    X_test = pipeline.named_steps['preprocessor'].transform(X_test)
    
    return X_train, X_test, y_train, y_test, pipeline

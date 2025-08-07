from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import pandas as pd
import numpy as np

def preprocess_data(df, target_col='class', test_size=0.2, random_state=42):
    """
    Preprocess the data with feature engineering, encoding, and scaling.
    Handles missing values and class imbalance.
    """
    # Create a copy to avoid modifying the original
    df = df.copy()
    
    # 1. Handle timestamps
    if 'signup_time' in df.columns:
        df['signup_time'] = pd.to_datetime(df['signup_time'])
    if 'purchase_time' in df.columns:
        df['purchase_time'] = pd.to_datetime(df['purchase_time'])
    
    # 2. Feature engineering
    if all(col in df.columns for col in ['user_id', 'purchase_time', 'purchase_value']):
        from engineer_fraud_analysis import engineer_fraud_features
        df = engineer_fraud_features(df)
    
    # 3. Define features and target
    X = df.drop(columns=[target_col] if target_col in df.columns else [])
    y = df[target_col] if target_col in df.columns else None
    
    # 4. Identify column types
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # 5. Remove date columns from features
    date_columns = [col for col in X.columns if 'time' in col.lower() or 'date' in col.lower()]
    for col in date_columns:
        if col in numeric_features:
            numeric_features.remove(col)
        if col in categorical_features:
            categorical_features.remove(col)
    
    # 6. Separate high and low cardinality categorical features
    categorical_low = [col for col in categorical_features if X[col].nunique() < 10]
    categorical_high = [col for col in categorical_features if col not in categorical_low]
    
    # 7. Create transformers with imputation
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    low_card_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=True))
    ])
    
    high_card_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', 
                                 unknown_value=-1))
    ])
    
    # 8. Create column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('low_card', low_card_transformer, categorical_low),
            ('high_card', high_card_transformer, categorical_high)
        ],
        remainder='drop'
    )
    
    # 9. Split data
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    else:
        X_train, X_test = train_test_split(
            X, test_size=test_size, random_state=random_state
        )
        y_train, y_test = None, None
    
    # 10. Create final pipeline
    if y_train is not None:
        # First fit and transform the preprocessor
        X_train = preprocessor.fit_transform(X_train)
        X_test = preprocessor.transform(X_test) if X_test is not None else None
        
        # Apply SMOTE to training data only
        smote = SMOTE(random_state=random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        
        # Create a simple pipeline for future transformations
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor)
        ])
    else:
        # For unsupervised learning (no y)
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor)
        ])
        X_train = pipeline.fit_transform(X_train)
        X_test = None
    
    return X_train, X_test, y_train, y_test, pipeline

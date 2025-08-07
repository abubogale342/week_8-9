import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_recall_curve, average_precision_score,
                            classification_report, confusion_matrix, 
                            roc_auc_score, f1_score, precision_recall_curve)
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump
import os

def evaluate_model(y_true, y_pred, y_prob, model_name="", dataset_name=""):
    """Helper function to evaluate and plot model performance"""
    print(f"\n{'='*50}")
    print(f"Evaluation for {model_name} on {dataset_name}")
    print('='*50)
    
    # Calculate metrics
    auc_pr = average_precision_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    print(f"AUC-PR: {auc_pr:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}\n{dataset_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    os.makedirs('plots', exist_ok=True)
    plt.savefig(f'plots/confusion_matrix_{model_name.lower().replace(" ", "_")}_{dataset_name}.png')
    plt.close()
    
    # Plot Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, marker='.')
    plt.title(f'Precision-Recall Curve - {model_name}\n{dataset_name}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.tight_layout()
    plt.savefig(f'plots/pr_curve_{model_name.lower().replace(" ", "_")}_{dataset_name}.png')
    plt.close()
    
    return {
        'model': model_name,
        'dataset': dataset_name,
        'auc_pr': auc_pr,
        'f1': f1,
        'roc_auc': roc_auc
    }

def train_and_evaluate(X, y, dataset_name):
    """Train and evaluate models on a given dataset"""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            class_weight='balanced',
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
    }
    
    results = []
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(
            y_test, y_pred, y_prob, 
            model_name=name,
            dataset_name=dataset_name
        )
        results.append(metrics)
        
        # Save model
        os.makedirs('models', exist_ok=True)
        dump(model, f'models/{name.lower().replace(" ", "_")}_{dataset_name}.joblib')
    
    return pd.DataFrame(results)

def main():
    # Load datasets
    print("Loading data...")
    
    # 1. Fraud Data
    fraud_df = pd.read_csv('./data/df_engineered.csv')
    
    # 2. Credit Card Data
    cc_df = pd.read_csv('./data/creditcard.csv')
    
    # Process Fraud Data
    print("\nPreprocessing Fraud Data...")
    from preprocessing import preprocess_data
    X_train_fraud, X_test_fraud, y_train_fraud, y_test_fraud, fraud_pipeline = preprocess_data(
        fraud_df, 
        target_col='class',
        test_size=0.2,
        random_state=42
    )
    
    # Process Credit Card Data
    print("\nPreprocessing Credit Card Data...")
    # Rename target to match expected column name
    cc_df_renamed = cc_df.rename(columns={'Class': 'class'})
    X_train_cc, X_test_cc, y_train_cc, y_test_cc, cc_pipeline = preprocess_data(
        cc_df_renamed,
        target_col='class',
        test_size=0.2,
        random_state=42
    )
    
    # Train and evaluate models
    results = []
    
    # 1. Fraud Data
    print("\nTraining on Fraud Data...")
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
    }
    
    for name, model in models.items():
        # Train
        model.fit(X_train_fraud, y_train_fraud)
        
        # Predict
        y_pred = model.predict(X_test_fraud)
        y_prob = model.predict_proba(X_test_fraud)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(
            y_test_fraud, y_pred, y_prob,
            model_name=name,
            dataset_name="Fraud_Data"
        )
        results.append(metrics)
        
        # Save model
        os.makedirs('models', exist_ok=True)
        dump({
            'model': model,
            'pipeline': fraud_pipeline
        }, f'models/{name.lower().replace(" ", "_")}_fraud_data.joblib')
    
    # 2. Credit Card Data
    print("\nTraining on Credit Card Data...")
    for name, model in models.items():
        # Train
        model.fit(X_train_cc, y_train_cc)
        
        # Predict
        y_pred = model.predict(X_test_cc)
        y_prob = model.predict_proba(X_test_cc)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(
            y_test_cc, y_pred, y_prob,
            model_name=name,
            dataset_name="CreditCard"
        )
        results.append(metrics)
        
        # Save model with pipeline
        dump({
            'model': model,
            'pipeline': cc_pipeline
        }, f'models/{name.lower().replace(" ", "_")}_creditcard.joblib')
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('model_results.csv', index=False)
    print("\nModel evaluation complete. Results saved to model_results.csv")

if __name__ == "__main__":
    main()

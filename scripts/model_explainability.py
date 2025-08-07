# model_explainability.py
import os
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from preprocessing import preprocess_data

def load_data(data_path, target_col='class'):
    """Load and preprocess the data."""
    print("Loading data...")
    df = pd.read_csv(data_path)
    return df

def explain_model(model_path, data_path, output_dir='results/explainability'):
    """
    Generate SHAP explanations for a trained model.
    
    Args:
        model_path: Path to the saved model (.joblib file)
        data_path: Path to the input data
        output_dir: Directory to save the explanation plots
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"Loading model from {model_path}...")
    model_dict = joblib.load(model_path)
    model = model_dict['model']  # Extract the actual model
    pipeline = model_dict.get('pipeline')  # Get the pipeline if it exists

    # Load and preprocess data
    print("Preprocessing data...")
    df = load_data(data_path)
    
    # Get feature names before preprocessing
    feature_names = [col for col in df.columns if col != 'class']
    
    # Preprocess the data
    X_train, X_test, y_train, y_test, _ = preprocess_data(df)
    
    # For SHAP, we'll use a sample of the test data
    sample_size = min(100, X_test.shape[0])
    X_sample = X_test[:sample_size]
    
    # Initialize SHAP explainer
    print("Initializing SHAP explainer...")
    explainer = shap.TreeExplainer(model)
    
    # Calculate SHAP values
    print("Calculating SHAP values...")
    try:
        shap_values = explainer.shap_values(X_sample)
        
        # Handle binary classification case
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]  # Take SHAP values for class 1
            
        # 1. Summary Plot
        print("Generating summary plot...")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title('SHAP Feature Importance')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shap_summary.png')
        plt.close()
        
        # 2. Bar Plot (Global Importance)
        print("Generating global importance plot...")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                         plot_type="bar", show=False)
        plt.title('Global Feature Importance')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/shap_global_importance.png')
        plt.close()
        
        # 3. Dependence Plots for top features
        print("Generating dependence plots...")
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        top_features = np.argsort(mean_abs_shap)[-3:]  # Top 3 features
        
        # In the dependence plots section, replace the loop with:
        for i in top_features:
            if isinstance(i, (int, np.integer)) and i < len(feature_names):
                try:
                    plt.figure(figsize=(10, 6))
                    shap.dependence_plot(
                        i, 
                        shap_values, 
                        X_sample, 
                        feature_names=feature_names,
                        show=False
                    )
                    feature_name = feature_names[i]
                    plt.title(f'Dependence Plot for {feature_name}')
                    plt.tight_layout()
                    plt.savefig(f'{output_dir}/dependence_plot_{feature_name}.png')
                    plt.close()
                except Exception as e:
                    print(f"Could not create dependence plot for feature {i}: {str(e)}")
                    continue
                
        print(f"SHAP analysis complete. Plots saved to {output_dir}")
        
    except Exception as e:
        print(f"Error generating SHAP plots: {str(e)}")
        raise

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate SHAP explanations for a trained model.')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the trained model (.joblib file)')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to the input data (CSV file)')
    parser.add_argument('--output_dir', type=str, default='results/explainability',
                        help='Directory to save the explanation plots')
    
    args = parser.parse_args()
    
    explain_model(
        model_path=args.model,
        data_path=args.data,
        output_dir=args.output_dir
    )
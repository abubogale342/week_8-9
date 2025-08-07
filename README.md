# Fraud Detection System

An end-to-end fraud detection system using machine learning with explainable AI.

## Project Overview
This project implements a robust fraud detection system using:
- Feature engineering for fraud indicators
- Machine learning models (Logistic Regression, Random Forest)
- SHAP for model interpretability
- Comprehensive evaluation and visualization

## Setup
1. Clone the repository:
```bash
git clone [your-repo-url]
cd fraud-detection
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure
```
fraud-detection/
├── data/                   # Raw and processed data
├── models/                 # Trained models
├── notebooks/              # Jupyter notebooks for analysis
├── results/                # Output files and visualizations
│   ├── explainability/     # SHAP plots
│   └── metrics/            # Model evaluation metrics
└── scripts/                # Python scripts
    ├── preprocessing.py    # Data preprocessing
    ├── model_training.py   # Model training and evaluation
    ├── model_explainability.py  # SHAP analysis
    └── utils/              # Utility functions
```

## Usage
1. Run the full pipeline:
```bash
# Preprocess data
python scripts/preprocessing.py

# Train models and evaluate
python scripts/model_training.py

# Generate SHAP explanations
python scripts/model_explainability.py --model models/random_forest_fraud_data.joblib --data data/df_engineered.csv
```

## Results
- **Best Model**: Random Forest achieved [metrics]
- **Key Findings**: 
  - [Top feature 1] was most predictive of fraud
  - [Top feature 2] showed interesting patterns
  - Model achieved [performance metrics]

## License
MIT

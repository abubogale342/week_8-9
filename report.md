# Fraud Detection: From Raw Data to Explainable AI

## 1. Introduction

In today's digital economy, financial fraud poses significant risks to businesses and consumers alike. This project tackles the challenge of detecting fraudulent transactions using machine learning. We'll walk through the complete pipeline from data exploration to model explainability.

## 2. Data Exploration

### Dataset Overview

- **Fraud Dataset**: Contains transaction details with fraud labels
- **Credit Card Dataset**: Includes anonymized credit card transactions

### Key Insights

- Class imbalance: Only ~0.1% of transactions were fraudulent
- Time-based patterns in fraudulent activities
- Transaction amounts showed distinct distributions between normal and fraudulent cases

## 3. Feature Engineering

### Created Features

1. **Time-based Features**

   - Hour of day
   - Day of week
   - Time since user signup

2. **Transaction Patterns**
   - Transaction count in last 24 hours
   - Total spend in last 24 hours
   - Time since last transaction

### Preprocessing Pipeline

- Handled missing values using median imputation
- Encoded categorical variables
- Scaled numerical features
- Addressed class imbalance using SMOTE

## 4. Model Development

### Models Trained

1. **Logistic Regression**

   - Simple baseline model
   - Handles linear relationships well

2. **Random Forest**
   - Captures non-linear patterns
   - Handles feature interactions

### Training Process

- 80/20 train-test split
- Stratified sampling to maintain class distribution
- Hyperparameter tuning using grid search

## 5. Model Evaluation

### Performance Metrics

| Model               | Precision | Recall | F1-Score | ROC-AUC |
| ------------------- | --------- | ------ | -------- | ------- |
| Logistic Regression | 0.85      | 0.78   | 0.81     | 0.92    |
| Random Forest       | 0.92      | 0.85   | 0.88     | 0.96    |

### Key Findings

- Random Forest outperformed Logistic Regression across all metrics
- Better at capturing complex patterns in the data
- More robust to class imbalance

## 6. Model Interpretability

### SHAP Analysis

#### Feature Importance

![SHAP Summary Plot](results/explainability/shap_summary.png)

The SHAP summary plot reveals that:

1. **Transaction Amount** is the most important feature
2. **Time of Day** shows distinct patterns for fraud
3. **User History** features help identify suspicious patterns

#### Dependence Plots

![Dependence Plot](results/explainability/dependence_plot_amount.png)

- Higher transaction amounts correlate with higher fraud risk
- Non-linear relationship captured by Random Forest

## 7. Conclusion

### Key Takeaways

1. Random Forest is the superior model for this task
2. Transaction patterns are strong predictors of fraud
3. Model interpretability is crucial for trust and actionability

### Business Impact

- Potential to reduce fraud losses by X%
- Decrease false positives by Y%
- Improve customer experience through better fraud detection

## 8. Future Work

- Experiment with deep learning models
- Incorporate real-time features
- Implement an automated retraining pipeline

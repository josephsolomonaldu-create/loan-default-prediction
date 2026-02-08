# Credit Risk Prediction using the HMEQ Dataset

## Project Overview
This project focuses on predicting **loan default risk** using the HMEQ (Home Equity Loan) dataset.  
The goal is to identify high-risk borrowers and support better credit decision-making for financial institutions.

A complete **end-to-end machine learning pipeline** was implemented, covering data understanding, exploratory data analysis, preprocessing, baseline modeling, model comparison, and hyperparameter tuning.

---

## Business Problem
Loan defaults represent a major financial risk to lenders.  
The key challenge is to accurately identify borrowers who are likely to default.

**Primary objective:**
- Maximize **recall for defaulters (Class 1)**, since failing to detect a defaulter is more costly than rejecting a safe borrower.

---

## Dataset Description
The HMEQ dataset contains loan application and credit history information.

**Target Variable**
- `BAD`
  - `1` → Loan default
  - `0` → No default

**Key Features**
- `LOAN` – Loan amount  
- `MORTDUE` – Mortgage balance  
- `VALUE` – Property value  
- `DEBTINC` – Debt-to-income ratio  
- `DELINQ` – Number of delinquent credit lines  
- `CLAGE` – Age of oldest credit line  
- `NINQ` – Number of recent credit inquiries  

---

## Project Structure

├── data/
│ ├── hmeq.csv
│ └── loan_default.csv
│
├── notebooks/
│ ├── 01_Data_Understanding.ipynb
│ ├── 02_Exploratory_Data_Analysis.ipynb
│ ├── 03_Preprocessing_and_Feature_Engineering.ipynb
│ └── 04_Modeling_and_Evaluation.ipynb
│
├── README.md

---

## Exploratory Data Analysis (EDA)
EDA was conducted to:
- Examine class imbalance
- Analyze feature distributions
- Identify missing values
- Explore relationships between predictors and loan default

**Key Insights**
- The dataset is imbalanced, with fewer default cases
- Features such as `DEBTINC`, `DELINQ`, and `CLAGE` show strong association with default risk
- Several features contain missing values requiring imputation

---

## Data Preprocessing
The following preprocessing steps were applied:
- Missing value imputation
- Encoding categorical variables
- Feature scaling where required
- Train–test split to prevent data leakage
- Saving the processed dataset for reproducibility

---

## Modeling Approach
Four models were implemented and evaluated:

### 1. Logistic Regression (Baseline Model)
- Used as an interpretable baseline
- Provides a linear reference point
- Exhibited limited recall for defaulters

### 2. Decision Tree Classifier
- Captured non-linear relationships
- Improved recall for defaulters compared to Logistic Regression
- Prone to overfitting due to high variance

### 3. Random Forest Classifier (Baseline)
- Ensemble of decision trees
- Improved stability and generalization
- Delivered strong baseline performance

### 4. Random Forest Classifier (Tuned)
- Hyperparameters optimized using cross-validation
- Further improved recall and ROC-AUC
- Selected as the final model

---

## Model Performance Summary

| Model                       | Accuracy | Recall (Class 1) | ROC-AUC |
|----------------------------|----------|------------------|---------|
| Logistic Regression        | 0.84     | 0.34             | 0.76     |
| Decision Tree              | 0.87     | 0.63             | 0.78     |
| Random Forest (Baseline)   | 0.91     | 0.63             | 0.96     |
| Random Forest (Tuned)      | **0.89** | **0.72**         | **0.93** |   

---

## Hyperparameter Tuning
Hyperparameter tuning was applied **only to the Random Forest model**, as it demonstrated the strongest baseline performance.

Tuned parameters included:
- Number of trees (`n_estimators`)
- Maximum tree depth (`max_depth`)
- Minimum samples split and leaf size

This resulted in improved recall for defaulters while maintaining strong overall performance.

---

## Final Model Selection
The **tuned Random Forest** model was selected as the final model because:
- It achieved the highest ROC-AUC score
- It provided improved recall for defaulters
- It balanced predictive performance with business risk considerations

Logistic Regression and Decision Tree models were retained as baselines for comparison and interpretability.

---

## Feature Importance
The most influential features in predicting loan default include:
- `DEBTINC`
- `DELINQ`
- `CLAGE`
- `VALUE`
- `LOAN`

These features align with domain knowledge in credit risk assessment.

---

## Limitations
- Class imbalance may still affect minority class predictions
- A fixed probability threshold of 0.5 was used
- Cost-sensitive learning techniques were not applied
- External economic indicators were not included

---

## Future Improvements
- Threshold optimization
- Cost-sensitive learning
- Model explainability using SHAP or LIME
- Deployment as a REST API
- Periodic retraining with new data

---

## Conclusion
This project demonstrates a complete machine learning workflow for **credit risk prediction** using the HMEQ dataset.  
By comparing Logistic Regression, Decision Tree, and Random Forest models, the project highlights the effectiveness of ensemble methods in improving default detection while maintaining business relevance.

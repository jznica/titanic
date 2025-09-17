Titanic Survival Prediction –  Solution
Overview

This project predicts passenger survival on the Titanic using a  machine learning pipeline with feature engineering, model tuning, and ensemble methods for maximum accuracy.

Features & Improvements

Handled missing values (Age, Cabin, Embarked) with intelligent imputation (e.g., median by Title for Age).

Engineered new features: Title, FamilySize, IsAlone, AgeGroup, FarePerPerson to capture meaningful patterns in the data.

Encoded categorical variables (Sex, Embarked, Title) for machine learning models.

Scaled numerical features (to prevent features with larger ranges from dominating).

Cross-validation: Used k-fold cross-validation to ensure stable and reliable model performance.

Built and tuned multiple models: RandomForest, XGBoost, GradientBoosting.

Applied ensemble techniques (combining multiple models to improve prediction stability and accuracy) for final predictions.

Usage

Load the datasets (train.csv and test.csv).

Run advanced_solution.py to preprocess data, train models, and generate predictions.

Submission file submission.csv will be saved in the project folder.

python advanced_solution.py

Requirements

Python 3.x

pandas

numpy

scikit-learn

xgboost

Install dependencies:

pip install pandas numpy scikit-learn xgboost

Results

Accuracy on validation: ~82.5% (replace with your actual score after training)

Submission ready for Kaggle competition.

Author

Jenica A. – AI/ML Enthusiast
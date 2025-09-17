# advanced_solution_cv.py
# Titanic Survival Prediction – Advanced Solution with K-Fold CV
# Author: Jenica A.

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

# ----------------------------
# 1. Load Data
# ----------------------------
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# ----------------------------
# 2. Feature Engineering
# ----------------------------
def preprocess(df):
    # Fill missing Embarked
    df['Embarked'].fillna('S', inplace=True)
    
    # Fill missing Fare
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    
    # Fill missing Age using median of Title group
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'],'Rare')
    df['Title'] = df['Title'].replace(['Mlle','Ms'],'Miss')
    df['Title'] = df['Title'].replace(['Mme'],'Mrs')
    df['Age'] = df.groupby('Title')['Age'].transform(lambda x: x.fillna(x.median()))
    
    # Family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = 1
    df.loc[df['FamilySize'] > 1, 'IsAlone'] = 0
    
    # Fare per person
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    # Age groups
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0,12,20,40,60,80], labels=[0,1,2,3,4])
    
    # Drop unnecessary columns
    df.drop(['PassengerId','Name','Ticket','Cabin'], axis=1, inplace=True)
    
    # Encode categorical variables
    for col in ['Sex','Embarked','Title']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    
    return df

train_processed = preprocess(train)
test_processed = preprocess(test)

# Separate target and features
X = train_processed.drop('Survived', axis=1)
y = train_processed['Survived']
X_test = test_processed

# ----------------------------
# 3. Scaling
# ----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# 4. Model Building
# ----------------------------
rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=42, use_label_encoder=False, eval_metric='logloss')
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)

ensemble = VotingClassifier(estimators=[('rf', rf), ('xgb', xgb), ('gb', gb)], voting='soft')

# ----------------------------
# 5. Cross-Validation
# ----------------------------
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(ensemble, X_scaled, y, cv=kf, scoring='accuracy')
print(f"✅ Cross-validation scores: {cv_scores}")
print(f"✅ Mean CV accuracy: {cv_scores.mean():.4f}")

# ----------------------------
# 6. Train on full data and predict
# ----------------------------
ensemble.fit(X_scaled, y)
predictions = ensemble.predict(X_test_scaled)

# Save submission
submission = pd.DataFrame({
    "PassengerId": pd.read_csv('test.csv')['PassengerId'],
    "Survived": predictions
})
submission.to_csv('submission.csv', index=False)
print("✅ Submission file 'submission.csv' is ready!")

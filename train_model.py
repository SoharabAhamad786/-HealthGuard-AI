import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import numpy as np

# 1. Simulate a Health Dataset (Mirroring WHO/Kaggle structure)
# Features: Age, BMI, Systolic BP, Glucose, Cholesterol, Physical_Activity_Score (0-10)
# Target: Risk_Level (0: Low, 1: High)

data = {
    'Age': np.random.randint(20, 80, 1000),
    'BMI': np.random.uniform(18, 35, 1000),
    'Systolic_BP': np.random.randint(90, 180, 1000),
    'Glucose': np.random.randint(70, 200, 1000),
    'Cholesterol': np.random.randint(150, 300, 1000),
    'Activity_Score': np.random.randint(0, 10, 1000) # 0= sedentary, 10=active
}

df = pd.DataFrame(data)

# Logic: High risk if BP > 140 OR Glucose > 140 OR BMI > 30
def categorize_risk(row):
    if row['Systolic_BP'] > 140 or row['Glucose'] > 140 or row['BMI'] > 30:
        return 1 # High Risk
    return 0 # Low Risk

df['Risk_Class'] = df.apply(categorize_risk, axis=1)

# 2. Train Model
X = df.drop('Risk_Class', axis=1)
y = df['Risk_Class']

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 3. Save Model
joblib.dump(model, 'health_model.pkl')
print("Model trained and saved as 'health_model.pkl'")
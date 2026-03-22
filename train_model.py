import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from who_rules import who_label_from_features

print("Generating WHO-grounded Health Model...")

np.random.seed(42)
data = {
    "Age": np.random.randint(18, 90, 800),
    "BMI": np.random.uniform(15.0, 45.0, 800),
    "Systolic_BP": np.random.randint(90, 190, 800),
    "Glucose": np.random.randint(70, 260, 800),
    "Cholesterol": np.random.randint(120, 320, 800),
    "Activity_Score": np.random.randint(0, 11, 800),
    "Sleep_Hours": np.random.randint(4, 10, 800),
}
df = pd.DataFrame(data)

df["Target"] = df.apply(who_label_from_features, axis=1)

feature_columns = ["Age", "BMI", "Systolic_BP", "Glucose", "Cholesterol", "Activity_Score"]
X = df[feature_columns]
y = df["Target"]

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X, y)
model.model_source = "who_guideline_grounded"
model.feature_columns = feature_columns

joblib.dump(model, "health_model.pkl")
print("Success! 'health_model.pkl' has been regenerated using WHO-grounded labels.")

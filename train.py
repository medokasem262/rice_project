import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

data = pd.read_csv("features.csv")
X = data.drop(columns="label")
encoder = LabelEncoder()
y = encoder.fit_transform(data["label"])         # الأسامي تبقى أرقام

# 70% تدريب، 15% تحقق، 15% اختبار
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, random_state=42),
}

scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = model.score(X_val, y_val)
    print(name, round(scores[name], 3))

best = max(scores, key=scores.get)
print("Best:", best)

pred = models[best].predict(X_test)
pd.DataFrame({"true": encoder.inverse_transform(y_test),
              "pred": encoder.inverse_transform(pred)}).to_csv("predictions.csv", index=False)
joblib.dump({"model": models[best], "classes": list(encoder.classes_)}, "model.joblib")
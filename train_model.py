"""
Train the stroke-risk model and save model.pkl for app.py.

Put stroke.csv (same columns as in your notebooks) next to this file, then run:
    python train_model.py
It compares Logistic Regression, Decision Tree, Random Forest and SVC on a
70:30 stratified split, prints the real metrics, and saves the model with the
best F1-score on the stroke class. Nothing here is hard-coded: the numbers you
see are the numbers you report in the viva.
"""
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("stroke.csv").dropna()          # drops rows with missing BMI
df = df[(df["gender"] != "Other") & (df["work_type"] != "Never_worked")]

# Encodings MUST match the dropdown values in templates/index.html
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
df["ever_married"] = df["ever_married"].map({"Yes": 1, "No": 0})
df["work_type"] = df["work_type"].map({"Govt_job": 0, "Private": 1, "Self-employed": 2, "children": 3})
df["Residence_type"] = df["Residence_type"].map({"Urban": 1, "Rural": 0})
df["smoking_status"] = df["smoking_status"].map(
    {"Unknown": 0, "formerly smoked": 1, "never smoked": 2, "smokes": 3})

features = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type",
            "Residence_type", "avg_glucose_level", "bmi", "smoking_status"]   # same order as app.py
X, y = df[features], df["stroke"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print(f"Rows: {len(df)} | stroke cases: {int(y.sum())} ({y.mean():.1%}) | train {len(X_tr)} / test {len(X_te)}")

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "SVC": make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=42)),
}

rows, fitted = [], {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    p = m.predict(X_te)
    rows.append({"model": name,
                 "accuracy": accuracy_score(y_te, p),
                 "precision": precision_score(y_te, p, zero_division=0),
                 "recall": recall_score(y_te, p),
                 "f1": f1_score(y_te, p),
                 "roc_auc": roc_auc_score(y_te, m.decision_function(X_te) if hasattr(m, "decision_function") else m.predict_proba(X_te)[:, 1])})
    fitted[name] = m

res = pd.DataFrame(rows).set_index("model").round(3)
print(res)
res.to_csv("model_results.csv")

best = res["f1"].idxmax()
with open("model.pkl", "wb") as f:
    pickle.dump(fitted[best], f)
print(f"\nSaved model.pkl -> {best} (highest F1 on stroke class)")
print("Note: accuracy alone is misleading here because stroke cases are rare; also look at recall and F1.")

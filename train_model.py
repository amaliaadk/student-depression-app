import os
import joblib
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# LOAD DATASET
data = pd.read_csv("Depression Student Dataset.csv")

# UBAH TARGET
data["Depression"] = data["Depression"].map({
    "Yes": 1,
    "No": 0
})

# FITUR DAN TARGET
X = data.drop("Depression", axis=1)
y = data["Depression"]

# FITUR NUMERIK DAN KATEGORIKAL
numeric_features = [
    "Age",
    "Academic Pressure",
    "Study Satisfaction",
    "Study Hours",
    "Financial Stress"
]

categorical_features = X.select_dtypes(include=["object"]).columns

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# PREPROCESSING
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# MODEL SESUAI KODE KAMU
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        random_state=42,
        n_estimators=100,
        max_depth=5,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        random_state=42,
        max_iter=1000
    ),

    "Naive Bayes": GaussianNB(),

    "SVM": SVC(
        random_state=42,
        kernel="linear",
        probability=True
    ),

    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="logloss"
    )
}

results = []
fitted_models = {}

# TRAINING DAN EVALUASI
for name, model in models.items():
    model.fit(X_train_processed, y_train)

    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)[:, 1]

    fitted_models[name] = model

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_prob)
    })

results_df = pd.DataFrame(results)

print("HASIL EVALUASI:")
print(results_df)

# PILIH MODEL TERBAIK BERDASARKAN AUC
best_result = results_df.loc[results_df["AUC"].idxmax()]
best_model_name = best_result["Model"]
best_model = fitted_models[best_model_name]

print("\nMODEL TERBAIK:")
print(best_result)

# SIMPAN MODEL
os.makedirs("model", exist_ok=True)

joblib.dump(best_model, "model/best_model.pkl")
joblib.dump(preprocessor, "model/preprocessor.pkl")
joblib.dump(best_model_name, "model/best_model_name.pkl")
results_df.to_csv("hasil_evaluasi_model.csv", index=False)

print("\nModel terbaik berhasil disimpan.")
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# Load and merge data

df = pd.read_csv("~/Downloads/Credit_card.csv")
labels = pd.read_csv("~/Downloads/Credit_card_label.csv")

df = df.merge(labels, on="Ind_ID")

print("Shape:", df.shape)
print(df.head())
print("\nLabel distribution:")
print(df["label"].value_counts(dropna=False))


# Basic cleanup

df = df.dropna(subset=["label"]).copy()

# Drop ID because it is not a real predictive feature
X = df.drop(columns=["label", "Ind_ID"])
y = df["label"].astype(int)

print("\nFinal X shape:", X.shape)
print("Final y distribution:")
print(y.value_counts(normalize=True))


# Train/test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=1
)


# Identify column types from training data only

categorical_cols = X_train.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numerical_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nNumerical columns:", numerical_cols)
print("Categorical columns:", categorical_cols)


# 5. Build preprocessing
# Random Forest does not need scaling

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])


# 6. Build baseline Random Forest pipeline

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        random_state=1,
        n_jobs=-1
    ))
])


# 7. Cross-validated baseline

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=1
)

baseline_scores = cross_val_score(
    rf_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)

print("\nBaseline Random Forest CV ROC-AUC:")
print("Mean:", baseline_scores.mean())
print("Std:", baseline_scores.std())


# Hyperparameter tuning
# Only uses training data through cross-validation
# ============================================================

param_dist = {
    "model__n_estimators": [100, 200, 400, 800],
    "model__max_depth": [None, 5, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", "log2", 0.3, 0.5],
    "model__class_weight": [None, "balanced", "balanced_subsample"]
}

search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=param_dist,
    n_iter=40,
    scoring="roc_auc",
    cv=cv,
    random_state=1,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)

print("\nBest params:")
print(search.best_params_)

print("\nBest CV ROC-AUC:")
print(search.best_score_)


# ============================================================
# 9. Final evaluation on untouched test set
# ============================================================

best_model = search.best_estimator_

test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = best_model.predict(X_test)

print("\nFinal Test ROC-AUC:")
print(roc_auc_score(y_test, test_probs))

print("\nClassification Report at default threshold 0.50:")
print(classification_report(y_test, test_preds))

print("\nConfusion Matrix at default threshold 0.50:")
print(confusion_matrix(y_test, test_preds))


# ============================================================
# 10. Threshold analysis
# This shows the precision/recall tradeoff
# ============================================================

print("\nThreshold analysis:")
thresholds = np.arange(0.10, 0.91, 0.05)

threshold_results = []

for threshold in thresholds:
    preds_t = (test_probs >= threshold).astype(int)

    precision = precision_score(y_test, preds_t, zero_division=0)
    recall = recall_score(y_test, preds_t, zero_division=0)
    f1 = f1_score(y_test, preds_t, zero_division=0)

    threshold_results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

threshold_df = pd.DataFrame(threshold_results)

print(threshold_df.round(3))


# ============================================================
# 11. Feature importance
# These are model reliance scores, not causal effects
# ============================================================

feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()
importances = best_model.named_steps["model"].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTop 20 feature importances:")
print(importance_df.head(20))


# ============================================================
# 12. Optional: Save outputs
# ============================================================

importance_df.to_csv("random_forest_feature_importance.csv", index=False)
threshold_df.to_csv("random_forest_threshold_analysis.csv", index=False)

print("\nSaved:")
print("- random_forest_feature_importance.csv")
print("- random_forest_threshold_analysis.csv")
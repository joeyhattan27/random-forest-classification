import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, classification_report

# Load data
df = pd.read_csv("~/Downloads/Credit_card.csv")
df2 = pd.read_csv("~/Downloads/Credit_card_label.csv")
df = pd.merge(df, df2, on="Ind_ID")

# Basic cleanup
df = df.drop(columns=["Ind_ID"])
df = df.loc[df["label"].notna()].copy()

X = df.drop(columns="label")
y = df["label"]

categorical_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()

# Split once: final untouched test set
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=1
)

# Preprocessing
num_transformer = SimpleImputer(strategy="median")
cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, numerical_cols),
    ("cat", cat_transformer, categorical_cols),
])

# Pipeline
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=1, n_jobs=-1))
])

# Joint hyperparameter search
param_dist = {
    "model__n_estimators": [100, 200, 400, 800],
    "model__max_depth": [None, 5, 10, 20, 30],
    "model__max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__class_weight": [None, "balanced", "balanced_subsample"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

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

print("Best params:", search.best_params_)
print("Best CV ROC-AUC:", search.best_score_)

# Final evaluation on untouched test set
best_model = search.best_estimator_
test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = best_model.predict(X_test)

print("Test ROC-AUC:", roc_auc_score(y_test, test_probs))
print(classification_report(y_test, test_preds))
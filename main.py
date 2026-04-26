import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import zero_one_loss, make_scorer

# Import and view dataset
df = pd.read_csv("~/Downloads/Credit_card.csv")
df2 = pd.read_csv("~/Downloads/Credit_card_label.csv")
df = pd.merge(df, df2, on="Ind_ID")
df.head()
df.info()

# Drop useless stuff
df.drop(columns=["Ind_ID"], inplace=True)
df = df.loc[df["label"].notna()]

# Seperate column types
X = df.drop(columns="label")
y = df["label"]
categorical_cols = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()
numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()

# Fix up and split the data
X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=1)

# Preprocess
num_transformer = SimpleImputer(strategy="median")
cat_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, numerical_cols),
        ("cat", cat_transformer, categorical_cols),
    ]
)

# Build model and pipeline
model = RandomForestClassifier(random_state=1)

my_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

# Fit and run the model
my_pipeline.fit(X_train, y_train)
predictions = my_pipeline.predict(X_valid)
error = zero_one_loss(y_valid, predictions)
print(f"Missclassificaiton error rate: {error}")
# Evaluate performance with cross validation
scores = -1 * cross_val_score(
    my_pipeline, X, y, cv=10, scoring=make_scorer(zero_one_loss, greater_is_better=False)
)
print(f"Average error rate: {scores.mean()}")

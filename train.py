import pandas as pd
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("diabetes.csv")

cols_to_drop = [c for c in df.columns if c.lower() in ("id", "date")]
if cols_to_drop:
    df.drop(columns=cols_to_drop, inplace=True)


TARGET = "Outcome"
X = df.drop(columns=[TARGET])
y = df[TARGET]


numeric_features     = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore")),
])

transformers = [("num",numeric_transformer, numeric_features)]
if categorical_features:
    transformers.append(("cat",categorical_transformer, categorical_features))

preprocessor=ColumnTransformer(transformers=transformers)

model = Pipeline(steps=[ 
    ("preprocessor",preprocessor),
    ("classifier",RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )),
])


X_train, X_test, y_train, y_test =train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy : {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

with open("diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Pipeline saved as diabetes_model.pkl")
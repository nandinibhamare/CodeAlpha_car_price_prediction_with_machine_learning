

# CAR PRICE PREDICTION USING MACHINE LEARNING

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# LOAD DATASET

data = pd.read_csv("car data.csv")

print("\nDataset Shape:", data.shape)

# 2. DATA CLEANING

data.columns = data.columns.str.strip()

data.drop_duplicates(inplace=True)

print("\nMissing Values:")
print(data.isnull().sum())

# FEATURE ENGINEERING

CURRENT_YEAR = 2026

# Car Age

data["Car_Age"] = CURRENT_YEAR - data["Year"]

# Extract Brand

data["Brand"] = data["Car_Name"].apply(
    lambda x: str(x).split()[0].lower()
)

# Brand Goodwill Score

brand_goodwill = {
    "maruti": 8,
    "hyundai": 8,
    "honda": 9,
    "toyota": 10,
    "mahindra": 7,
    "tata": 7,
    "ford": 6,
    "renault": 6,
    "skoda": 7,
    "volkswagen": 7,
    "bmw": 10,
    "audi": 10,
    "mercedes-benz": 10
}

data["Brand_Goodwill"] = (
    data["Brand"]
    .map(brand_goodwill)
    .fillna(5)
)

# Remove columns that are no longer needed

data.drop(
    columns=["Car_Name", "Year"],
    inplace=True
)

# TARGET VARIABLE

y_original = data["Selling_Price"]

# Log transformation

y = np.log1p(y_original)

X = data.drop("Selling_Price", axis=1)

# COLUMN TYPES

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumeric Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)

# PREPROCESSING

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# MODEL

model = RandomForestRegressor(
    n_estimators=500,
    max_depth=15,
    min_samples_split=3,
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

# TRAIN MODEL

print("\nTraining Model...")

pipeline.fit(X_train, y_train)

print("Training Completed.")

#  PREDICTIONS

pred_log = pipeline.predict(X_test)

predictions = np.expm1(pred_log)

actual = np.expm1(y_test)

# EVALUATION

mae = mean_absolute_error(
    actual,
    predictions
)

mse = mean_squared_error(
    actual,
    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(
    actual,
    predictions
)

print("\n MODEL PERFORMANCE ")

print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2 Score : {r2:.4f}")

#  SAMPLE PREDICTIONS

comparison = pd.DataFrame({
    "Actual Price": actual.values[:10],
    "Predicted Price": predictions[:10]
})

print("\nSample Predictions:")
print(comparison)

# ACTUAL VS PREDICTED GRAPH


plt.figure(figsize=(8,6))

plt.scatter(
    actual,
    predictions,
    alpha=0.7
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.title(
    "Actual vs Predicted Car Prices"
)

plt.grid(True)

plt.show()

# FEATURE IMPORTANCE

encoded_features = pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = pipeline.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": encoded_features,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(
    importance_df.head(10)
)

plt.figure(figsize=(10,6))

plt.barh(
    importance_df.head(10)["Feature"],
    importance_df.head(10)["Importance"]
)

plt.title("Top 10 Important Features")

plt.tight_layout()

plt.show()


#SAVE MODEL


joblib.dump(
    pipeline,
    "car_price_prediction_model.pkl"
)

print(
    "\nModel saved as car_price_prediction_model.pkl"
)


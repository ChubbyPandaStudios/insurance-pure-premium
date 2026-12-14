import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import TweedieRegressor
import joblib

freq = pd.read_csv("C:/Users/adyke/OneDrive/Desktop/Insurance_Dataset/freMTPL2freq.csv")
sev = pd.read_csv("C:/Users/adyke/OneDrive/Desktop/Insurance_Dataset/freMTPL2sev.csv")

sev_agg = sev.groupby("IDpol")["ClaimAmount"].sum().reset_index()
df = freq.merge(sev_agg, on="IDpol", how="left")
df["ClaimAmount"] = df["ClaimAmount"].fillna(0)

#Clip and create target
df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
df["ClaimAmount"] = df["ClaimAmount"].clip(upper=200_000)
df["PurePremium"] = df["ClaimAmount"] / df["Exposure"]

#Prepare the modeling data
df_model = df.drop(columns=["IDpol", "ClaimNb", "ClaimAmount"])

X = df_model.drop(columns=["PurePremium"])
y = df_model["PurePremium"]
weights = df_model["Exposure"]

X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
    X, y, weights, test_size=0.2, random_state=42
)

numeric_features = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density", "Exposure"]
categorical_features = ["Area", "VehBrand", "VehGas", "Region"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
])

#Best settings from grid search
tweedie_model = Pipeline([
    ("prep", preprocessor),
    ("model", TweedieRegressor(power=1.9, alpha=1.0, max_iter=1000))  # adjust alpha if you remember the best one
])

tweedie_model.fit(X_train, y_train, model__sample_weight=w_train)

#Save
joblib.dump(tweedie_model, "tweedie_pure_premium.pkl")
print("Model re-saved with modern scikit-learn")
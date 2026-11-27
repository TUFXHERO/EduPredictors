import pandas as pd, joblib
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("student-mat.csv", sep=";")
full_cols  = ["G1", "G2", "studytime", "failures", "absences", "goout", "health", "age"]
early_cols = ["studytime", "failures", "absences", "goout", "health", "age", "Medu", "Fedu", "freetime", "traveltime"]

joblib.dump(RandomForestRegressor(n_estimators=300, random_state=42).fit(df[full_cols], df["G3"]), "model_full.joblib")
joblib.dump(RandomForestRegressor(n_estimators=300, random_state=42).fit(df[early_cols], df["G3"]), "model_early.joblib")
print("Saved model_full.joblib and model_early.joblib")

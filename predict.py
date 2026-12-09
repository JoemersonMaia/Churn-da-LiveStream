# %%

import mlflow.sklearn
import pandas as pd
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

models = mlflow.search_registered_models(filter_string="name='model_churn'")
latest_version = max([i.version for i in models[0].latest_versions])
latest_version

model = mlflow.sklearn.load_model(f"models:/model_churn/{latest_version}")

features = model.feature_names_in_

# %%

df = pd.read_csv("abt_churn.csv")
amostra = df[df["dtRef"] == df["dtRef"].max()].sample()

amostra = df[df["dtRef"] == df["dtRef"].max()].sample(3)
amostra = amostra.drop("flagChurn", axis=1)
# %%

predicao = model.predict_proba(amostra[features])[:,1]
amostra["proba"] = predicao
amostra

# %%

models = mlflow.search_registered_models(filter_string="name='model_churn'")
latest_version = max([i.version for i in models[0].latest_versions])
latest_version
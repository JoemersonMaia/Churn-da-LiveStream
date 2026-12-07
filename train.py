# %%

import pandas as pd 

df = pd.read_csv("abt_churn.csv")
df.head()

# %%
oot = df[df["dtRef"] == df["dtRef"].max()]

# %%
df_train  = df[df["dtRef"] < df["dtRef"].max()].copy()

# %%
features =df_train.columns[2:-1]
target = "flagChurn"

X,y = df_train[features], df_train[target]
# %%
#### SAMPLE #####

from sklearn import model_selection

X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y,
                                                                    random_state=42,
                                                                    test_size=0.2,  
                                                                    stratify=y,
                                                                    )


print("Taxa variável respota geral:", y.mean())
print("Taxa variável respota Treino:", y_train.mean())
print("Taxa variável respota Test:", y_test.mean())
# %%
#### EXPLORE (MISSINGS)

X_train.isna().sum().sort_values(ascending=False)

# %%
df_analise =X_train.copy() 
df_analise[target] = y_train
sumario = df_analise.groupby(by=target).agg(["mean", "median"]).T
sumario

#%%
sumario["diff_abs"] = sumario[0] - sumario[1]
sumario["diff_rel"] = sumario[0] / sumario[1]
sumario.sort_values(by=["diff_rel"], ascending=False)

# %%
from sklearn import tree
import matplotlib.pyplot as plt

arvore = tree.DecisionTreeClassifier(random_state=42)
arvore.fit(X_train, y_train)

# %%

features_importances = (pd.Series(arvore.feature_importances_, 
                                 index= X_train.columns
                                ).sort_values(ascending=False)
                                .reset_index())

features_importances["acum"] = features_importances[0].cumsum()
features_importances[features_importances["acum"] < 0.96]

# %%

best_freatures = features_importances[features_importances["acum"] < 0.96]["index"].tolist()

best_freatures
# %%

## MODIFY ##

from feature_engine import discretisation, encoding
from sklearn import pipeline   


## Discretizar ##
tree_discretisation = discretisation.DecisionTreeDiscretiser(variables=best_freatures,
                                                             regression=False,
                                                             bin_output= 'bin_number',
                                                             cv=3)


## Ondehote ##

onehot = encoding.OneHotEncoder(variables=best_freatures, ignore_format=True)

# %%

## MODEL ##

from sklearn import ensemble

model = ensemble.RandomForestClassifier(random_state=42,
                                        n_jobs=2,
                                        )


params = {
    "Model__min_samples_leaf" : [15,20,25,30,50],
    "Model__n_estimators": [100,200,500,1000],
    "Model__criterion" : ["gini", "entropy", "log_loss"] 
}

grid = model_selection.GridSearchCV(model, 
                                    params, 
                                    cv=3, 
                                    scoring="roc_auc",
                                    verbose=4
                                    )

model_pipeline = pipeline.Pipeline(
    steps=[
        ("Discretizar", tree_discretisation),
        ("Onehot", onehot),
        ("Model", model)
    ]
)

import mlflow
from sklearn import metrics

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment(experiment_name="Churn_exp")
mlflow.sklearn.autolog()

with mlflow.start_run(run_name=model.__str__()):

    grid.fit(X_train[best_freatures], y_train)

    y_train_predict = grid.predict(X_train[best_freatures])
    y_train_proba = grid.predict_proba(X_train[best_freatures])[:, 1]
    acc_train = metrics.accuracy_score(y_train, y_train_predict)
    auc_train = metrics.roc_auc_score(y_train, y_train_proba)
    roc_train = metrics.roc_curve(y_train, y_train_proba)
    print("acuracia treino", acc_train)
    print("AUC treino", auc_train)

    y_test_predict = grid.predict(X_test[best_freatures])
    y_test_proba = grid.predict_proba(X_test[best_freatures])[:, 1]
    acc_test = metrics.accuracy_score(y_test, y_test_predict)
    auc_test = metrics.roc_auc_score(y_test, y_test_proba)
    roc_test = metrics.roc_curve(y_test, y_test_proba)
    print("acuracia test", acc_test)
    print("AUC test", auc_test)

    y_oot_predict = grid.predict(oot[best_freatures])
    y_oot_proba = grid.predict_proba(oot[best_freatures])[:, 1]
    acc_oot = metrics.accuracy_score(oot[target], y_oot_predict)
    auc_oot = metrics.roc_auc_score(oot[target], y_oot_proba)
    roc_oot = metrics.roc_curve(oot[target], y_oot_proba)
    print("acuracia oot", acc_oot)
    print("AUC oot", auc_oot)

    mlflow.log_metrics({
        "acc_train": acc_train,
        "auc_train": auc_train,
        "acc_test": acc_test,
        "auc_test": auc_test,
        "acc_oot": acc_oot,
        "auc_oot": auc_oot,
    })
    
# %%

plt.plot(roc_train[0], roc_train[1])
plt.plot(roc_test[0], roc_test[1])
plt.plot(roc_oot[0], roc_oot[1])
plt.grid(True)
plt.title("Curca Roc")
plt.legend([
    f"Treino: {100*auc_train:.2f}",
    f"Teste: {100*auc_test:.2f}",
    f"Out-of-Time: {100*auc_oot:.2f}",
])

plt.show()
# %%

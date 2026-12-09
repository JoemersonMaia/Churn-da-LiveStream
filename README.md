# 📉 Churn da LiveStream — Previsão de Churn com SEMMA e MLflow

<p align="left">
  <img src="https://img.shields.io/badge/PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/SCIKIT--LEARN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/PANDAS-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/MLFLOW-0194E2?style=for-the-badge&logo=mlflow&logoColor=white" alt="MLflow" />
  <img src="https://img.shields.io/badge/FEATURE--ENGINE-4B8BBE?style=for-the-badge" alt="Feature-engine" />
  <img src="https://img.shields.io/badge/MATPLOTLIB-11557C?style=for-the-badge" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/GIT-F05032?style=for-the-badge&logo=git&logoColor=white" alt="Git" />
</p>

Projeto de Machine Learning que prevê **quais usuários de uma comunidade de lives têm probabilidade de deixar de interagir (churn)**. O treino segue as cinco etapas do método **SEMMA** (*Sample, Explore, Modify, Model, Assess*), com um **Random Forest** ajustado por busca em grade e os experimentos rastreados no **MLflow**.

---

## 📑 Sumário

- [Sobre o projeto](#-sobre-o-projeto)
- [O método SEMMA](#-o-método-semma)
- [Pipeline etapa por etapa](#-pipeline-etapa-por-etapa)
- [Resultados](#-resultados)
- [Rastreamento com MLflow](#-rastreamento-com-mlflow)
- [Dados](#-dados)
- [Estrutura do repositório](#-estrutura-do-repositório)
- [Instalação e execução](#-instalação-e-execução)
- [Aprendizados técnicos](#-aprendizados-técnicos)
- [Autor e contato](#-autor-e-contato)
- [Créditos](#-créditos)

---

## 💡 Sobre o projeto

**Churn** é quando alguém para de interagir com um produto ou serviço. Identificar esses usuários antes que isso aconteça permite agir com antecedência. Neste projeto, o alvo é a variável binária `flagChurn`, e o objetivo é estimar a **probabilidade de churn** de cada usuário a partir do histórico dele.

A base é uma **ABT** (*Analytical Base Table*) com dados de engajamento de usuários de uma comunidade de live: transações de pontos, dias ativos, mensagens no chat, presença e resgates de itens. Cada linha é um usuário em uma data de referência (`dtRef`).

O trabalho faz parte do módulo **"Projeto de Churn (SEMMA)"** do curso de Machine Learning do Téo Me Why e reúne:

- o treino do modelo (`train.py`), organizado nas etapas do SEMMA;
- o registro dos experimentos, métricas e modelos no MLflow;
- a previsão com o modelo registrado (`predict.py`).

---

## 🧭 O método SEMMA

O SEMMA é um ciclo para organizar projetos de mineração de dados. A tabela mostra o que cada etapa faz neste projeto.

| Etapa | Objetivo | No código (`train.py`) |
|-------|----------|------------------------|
| **S**ample | Separar os dados de forma confiável | Out-of-Time (último mês), divisão treino/teste estratificada |
| **E**xplore | Entender os dados e escolher variáveis | Contagem de nulos, média e mediana por classe, importância de variáveis em uma árvore |
| **M**odify | Preparar as variáveis para o modelo | Seleção das variáveis mais importantes e preparação com `feature-engine` |
| **M**odel | Treinar e ajustar o algoritmo | `RandomForestClassifier` com `GridSearchCV` |
| **A**ssess | Avaliar o modelo | Acurácia e AUC em treino, teste e Out-of-Time, curva ROC |

---

## 🔬 Pipeline etapa por etapa

### 1. Sample

- A base inteira é lida de `abt_churn.csv`.
- O **Out-of-Time (OOT)** reúne as linhas da data de referência mais recente. Elas ficam de fora do treino para simular o uso do modelo no futuro.
- As demais linhas formam a base de treino, dividida em **80% treino e 20% teste** com `train_test_split`, usando `random_state=42` e `stratify` pela variável alvo, para manter a proporção de churn nos dois grupos.
- O script imprime a taxa de churn geral, no treino e no teste para conferir a estratificação.

### 2. Explore

- Verifica valores ausentes nas variáveis de treino.
- Compara **média e mediana de cada variável** entre usuários com e sem churn, com diferença absoluta e relativa.
- Treina uma `DecisionTreeClassifier` só para medir a **importância das variáveis** (`feature_importances_`).
- Calcula a importância acumulada e guarda as variáveis cuja soma fica **abaixo de 96%** (`best_freatures`).

### 3. Modify

- **Seleção de variáveis:** só as variáveis mais importantes da etapa anterior entram no treino.
- **Discretização e codificação:** o código configura um `DecisionTreeDiscretiser` (`feature-engine`, `bin_output='bin_number'`, `cv=3`) e um `OneHotEncoder` (`ignore_format=True`), reunidos em um `Pipeline` com a busca em grade.

### 4. Model

- Algoritmo: `RandomForestClassifier(random_state=42, n_jobs=2)`.
- Ajuste de hiperparâmetros com `GridSearchCV` (`cv=3`, `scoring="roc_auc"`):

| Hiperparâmetro | Valores testados |
|----------------|------------------|
| `min_samples_leaf` | 15, 20, 25, 30, 50 |
| `n_estimators` | 100, 200, 500, 1000 |
| `criterion` | gini, entropy, log_loss |

São 60 combinações, cada uma avaliada em 3 *folds*.

### 5. Assess

- Calcula **acurácia** e **AUC** em três conjuntos: treino, teste e Out-of-Time.
- Registra as seis métricas no MLflow (`acc_train`, `auc_train`, `acc_test`, `auc_test`, `acc_oot`, `auc_oot`).
- Plota as curvas ROC dos três conjuntos no mesmo gráfico.

---

## 📊 Resultados

Métricas do run registrado como `model_churn` (versão 1) no MLflow, com os melhores hiperparâmetros encontrados pela busca em grade: `criterion="gini"`, `min_samples_leaf=30` e `n_estimators=100`.

| Conjunto | Acurácia | AUC |
|----------|:--------:|:---:|
| Treino | 0,7677 | 0,8616 |
| Teste | 0,7546 | 0,8249 |
| Out-of-Time | 0,7657 | 0,8373 |

O Out-of-Time usa o mês mais recente da base, que não participou do treino, e o AUC fica em **0,8373**.

As imagens abaixo foram geradas automaticamente pelo `mlflow.sklearn.autolog()` e são calculadas **nos dados de treino**:

<p align="center">
  <img src="mlruns/3/352e00e1c160454f9176b12244037ffb/artifacts/training_roc_curve.png" alt="Curva ROC de treino" width="48%" />
  <img src="mlruns/3/352e00e1c160454f9176b12244037ffb/artifacts/training_confusion_matrix.png" alt="Matriz de confusão de treino" width="48%" />
</p>

---

## 🛰️ Rastreamento com MLflow

| Item | Configuração |
|------|--------------|
| Servidor de rastreamento | `http://127.0.0.1:5000` (local) |
| Experimento | `Churn_exp` |
| Registro automático | `mlflow.sklearn.autolog()` (parâmetros, modelo e gráficos) |
| Métricas manuais | `mlflow.log_metrics(...)` com as seis métricas do SEMMA |
| Modelo registrado | `model_churn` (versão 1) |

O `predict.py` usa o modelo registrado:

1. Conecta ao servidor MLflow e procura o modelo `model_churn`.
2. Descobre a versão mais recente e carrega o modelo com `mlflow.sklearn.load_model`.
3. Lê as variáveis esperadas em `model.feature_names_in_`.
4. Sorteia 3 usuários da data de referência mais recente de `abt_churn.csv`.
5. Calcula a probabilidade de churn com `predict_proba` e mostra o resultado na coluna `proba`.

---

## 📖 Dados

`abt_churn.csv` tem **5.496 linhas e 43 colunas**, de **2.251 usuários**, com 14 datas de referência mensais (de 2024-03-01 a 2025-04-01). A taxa geral de churn é de aproximadamente **47,1%**.

| Grupo | Colunas |
|-------|---------|
| Identificação | `dtRef`, `idUsuario` |
| Totais do usuário | `qtdeTransacoes`, `qtdeDias`, `mediaTransacoesDias`, `saldoPontos`, `qtdePontosPos`, `qtdePontosNeg`, `qtdeDiasUltimaTransacao`, `qtdeDiasPrimeiraTransacao`, `qtdSkuDistintos` |
| Interações e produtos | `qtdeChatMessage`, `qtdePresença`, `qtdeTrocaStreamElements`, `qtdeChurn`, `qtdePonei`, `qtdeAirflowLover`, `qtdePresencaStreak`, `qtdeDailyLoot`, `qtdeRLover`, `qtdeVendaItemRPG` |
| Janelas de 7, 14 e 28 dias | `qtdeTransacoes`, `qtdeDias`, `saldoPontos`, `qtdePontosPos` e `qtdePontosNeg` com os sufixos `D7`, `D14` e `D28` |
| Proporção em relação à média | `propAvgQtdeTransacoes`, `propAvgQtdeDias`, `propAvgMediaTransacoesDias`, `propAvgSaldoPontos`, `propAvgQtdePontosPos`, `propAvgQtdePontosNeg` |
| Alvo | `flagChurn` (1 = churn, 0 = não churn) |

As variáveis de entrada são as 40 colunas entre `idUsuario` e `flagChurn`. A base não tem valores ausentes.

> O `.gitignore` ignora arquivos `.csv`. Por isso **`abt_churn.csv` não está disponível no GitHub**. Para rodar os scripts, coloque o arquivo na raiz do projeto.

---

## 🗂️ Estrutura do repositório

```text
Churn-da-LiveStream/
├── .vscode/
│   └── settings.json          # ambiente conda como padrão no VS Code
├── mlartifacts/               # artefatos gerados pelo servidor MLflow
├── mlruns/                    # runs e modelos do experimento Churn_exp
├── .gitignore                 # ignora *.csv
├── abt_churn.csv              # base analítica (não versionada)
├── mlflow.db                  # banco local do MLflow (SQLite)
├── model.pkl                  # modelo serializado
├── predict.py                 # previsão com o modelo registrado
└── train.py                   # treino seguindo o SEMMA (células "# %%")
```

---

## 🚀 Instalação e execução

**1. Clonar o repositório**

```bash
git clone https://github.com/JoemersonMaia/Churn-da-LiveStream.git
cd Churn-da-LiveStream
```

**2. Criar o ambiente** (escolha uma das opções)

```bash
# Opção A: venv
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
.venv\Scripts\Activate.ps1         # Windows (PowerShell)

# Opção B: conda
conda create -n churn python=3
conda activate churn
```

**3. Instalar as dependências**

O repositório não tem `requirements.txt` na raiz. As versões abaixo são as registradas no ambiente do modelo (`requirements.txt` dentro de `mlruns/`):

```bash
pip install mlflow==3.18.0 feature-engine==1.9.4 scikit-learn==1.5.1 pandas==2.2.2 numpy==1.26.4 matplotlib
```

**4. Adicionar os dados**

Coloque `abt_churn.csv` na raiz do projeto.

**5. Iniciar o servidor MLflow** (em um terminal separado, na raiz do projeto)

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Esse comando é uma sugestão coerente com o `mlflow.db` e a pasta `mlartifacts/` do repositório. O importante é o servidor responder em `http://127.0.0.1:5000`, que é o endereço usado nos scripts. A interface fica disponível nesse mesmo endereço.

**6. Treinar o modelo**

`train.py` foi escrito em células `# %%`, no estilo notebook do VS Code. Abra o arquivo no VS Code e execute célula por célula. A busca em grade pode demorar, porque testa 60 combinações de hiperparâmetros.

**7. Fazer previsões**

Depois que o modelo estiver registrado como `model_churn` no MLflow, execute as células de `predict.py`.

---

## 🎓 Aprendizados técnicos

- **Método SEMMA** aplicado de ponta a ponta em um problema de classificação.
- **Validação em três níveis:** treino, teste e Out-of-Time, com divisão estratificada.
- **Seleção de variáveis** por importância acumulada em árvore de decisão.
- **Random Forest** com `GridSearchCV` e AUC como métrica de otimização.
- **MLOps com MLflow:** rastreamento de experimentos, métricas, modelos, registro de modelos e carregamento da versão mais recente.
- **Feature engineering** com `feature-engine` (discretização por árvore e *one-hot encoding*).

---

## 👤 Autor e contato

**Joemerson Maia**

- GitHub: [@JoemersonMaia](https://github.com/JoemersonMaia)
- LinkedIn: [Joemerson Maia](https://www.linkedin.com/in/joemerson-maia-198b39365/)

---

## 🙏 Créditos

Projeto desenvolvido a partir do curso de Machine Learning do **Téo Me Why**, no módulo "Projeto de Churn (SEMMA)". Este repositório contém o meu código de estudo a partir das aulas.

Veja também: [Machine-learning](https://github.com/JoemersonMaia/Machine-learning), com os demais exercícios do curso.

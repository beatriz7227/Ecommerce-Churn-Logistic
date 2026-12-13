# Ecommerce-Churn-Logistic

> Atividade desenvolvida para a disciplina de Métodos Quantitativos para Análise Multivariada (ACH2036) da Escola de Artes, Ciências e Humanidades da Universidade de São Paulo (EACH-USP).

Este repositório armazena o notebook e os resultados da aplicação prática de **Regressão Logística** a um problema de classificação binária sobre a base pública *Ecommerce Customer Churn Analysis and Prediction*. O projeto percorre desde o download automatizado da base, limpeza estrutural, deduplicação de clones e recodificação explícita das variáveis categóricas até a transformação Box-Cox sem vazamento de dados, seleção *stepwise* bidirecional por AIC, interpretação de *Odds Ratios*, calibração de limiar a partir da Curva ROC (Índice de Youden) e avaliação comparativa fora da amostra.

---

## 📑 Sumário

* [Estrutura do Repositório](#estrutura-do-repositório)
* [Tecnologias Utilizadas](#tecnologias-utilizadas)
* [Conjunto de Dados e Problema](#conjunto-de-dados-e-problema)
* [Metodologia Aplicada](#metodologia-aplicada)
* [Principais Resultados](#principais-resultados)
* [Como Executar o Projeto](#como-executar-o-projeto)

---

## Estrutura do Repositório

```
Ecommerce-Churn-Logistic/
├── figures/
│   ├── 01_missing_and_target.png
│   ├── 02_boxcox_before_after.png
│   ├── 03_numeric_distributions_churn.png
│   ├── 04_scatter_matrix_numeric.png
│   ├── 05_churn_rate_categoricals.png
│   ├── 06_stepwise_aic_path.png
│   ├── 07_forest_plot_odds_ratios.png
│   ├── 08_roc_youden_train.png
│   ├── 09_confusion_matrices_test.png
│   └── 10_metrics_comparison_test.png
├── notebooks/
│   └── Regressao_Logistica_Churn_Ecommerce.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Tecnologias Utilizadas

A análise exploratória, o pré-processamento, a seleção de variáveis, a estimação logística e a geração das visualizações editoriais foram desenvolvidos em Python 3.13 (executável no VS Code, Jupyter Notebook ou Google Colab), utilizando as seguintes bibliotecas:

* **Pandas & OpenPyXL**: Manipulação de DataFrames e leitura direta da planilha.
* **kagglehub**: Download automatizado e gerenciamento em cache local do conjunto de dados diretamente do Kaggle.
* **NumPy & SciPy**: Operações vetorizadas e ajuste da transformação Box-Cox por máxima verossimilhança (`scipy.stats.boxcox`).
* **Statsmodels**: Estimação da Regressão Logística Binomial (`sm.Logit`), testes de Wald, intervalos de confiança, razão de verossimilhanças (LLR), Pseudo-R² de McFadden e Fator de Inflação da Variância (VIF).
* **Scikit-learn**: Particionamento estratificado treino/teste, cálculo da Curva ROC, AUC e métricas derivadas das matrizes de confusão.
* **Matplotlib & Seaborn**: Construção das visualizações editoriais sob medida em alta resolução (300 DPI).

Todas as dependências estão listadas no arquivo [`requirements.txt`](requirements.txt).

---

## Conjunto de Dados e Problema

O estudo utiliza a base pública [*Ecommerce Customer Churn Analysis and Prediction*](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) (`ankitverma2010/ecommerce-customer-churn-analysis-and-prediction`), composta originalmente por **5630 registros de clientes** e **20 colunas** (`CustomerID`, a resposta binária `Churn` e 18 preditoras comportamentais, cadastrais e logísticas).

* **Problema de Classificação Binária:** Estimar a probabilidade π(x) = P(Churn = 1 | x) de um cliente cancelar ou abandonar a plataforma de e-commerce, considerando a assimetria prática de custos entre falsos negativos, a perda definitiva de receita recorrente e custo de aquisição, e falsos positivos, custo marginal de uma ação preventiva de retenção.
* **Curadoria e Universo Amostral:** Após a remoção de `CustomerID`, a eliminação de **1856 registros com valores ausentes** e a remoção de **375 perfis exatamente clonados**, a base analítica consolidou-se em **n = 3399 clientes únicos**, mantendo a prevalência de churn praticamente inalterada.

---

## Metodologia Aplicada

O notebook é autocontido e implementa um pipeline estatístico estruturado em seis seções sob a semente única `SEED = 7391`:

* **Padronização Categórica e Rótulos Legíveis**: Fusão de categorias equivalentes, incorporação da categoria rara `Grocery` em `Others` para evitar separação quase completa, e recodificação de todas as categóricas codificadas em números para rótulos nominais explícitos (`CityTier` → `Tier 1`/`Tier 2`/`Tier 3`; `Complain` → `Não`/`Sim`; `SatisfactionScore` → `Nota 1` a `Nota 5`).
* **Análise Exploratória Pós-Limpeza**: Caracterização tabular e gráfica das distribuições numéricas por desfecho, *scatter plot matrix* adaptada com correlações de Spearman e taxas de churn por categoria.
* **Holdout Estratificado e Box-Cox sem Vazamento**: Divisão 70% treino (n = 2379) / 30% teste (n = 1020) estratificada por `churn`.
* **Diagnóstico de Colinearidade e Seleção Stepwise**: Verificação de VIF no treino (máximo igual a **2,52**, sem multicolinearidade severa) e seleção *stepwise* bidirecional por AIC avaliando cada variável categórica como um bloco íntegro de dummies, reduzindo o AIC de **2140,94** (modelo nulo) para **1257,54** e retendo **14 das 18 preditoras**.
* **Ajuste Logístico e Calibração do Limiar π(x)**: Estimação final via `statsmodels.Logit` (Pseudo-R² de McFadden = **0,4326**) e calibração do ponto de corte ótimo no treino pela maximização do **Índice de Youden**.
* **Avaliação Fora da Amostra**: Comparação no conjunto de teste entre o limiar padrão e o limiar calibrado.

---

## Principais Resultados

### Capacidade discriminativa e impacto da calibração no teste (n = 1020)

A área sob a curva ROC apresentou forte estabilidade entre treino (**AUC = 0,9084**) e teste (**AUC = 0,9051**, variação de apenas −0,0033). A calibração do ponto de corte produziu ganho expressivo na detecção de clientes em risco de cancelamento:

| Métrica (Conjunto de Teste) | Sem calibração (π = 0,500) | Calibrado via Youden (π* = 0,2808) | Diferença |
| :--- | :---: | :---: | :---: |
| **Falsos Negativos (FN)** | 70 | **38** | **−45,7%** |
| **Verdadeiros Positivos (VP)** | 99 | **131** | **+32 clientes** |
| **Acurácia** | 90,00% | 88,33% | −1,67 p.p. |
| **Sensibilidade (Recall)** | 58,58% | **77,51%** | **+18,93 p.p.** |
| **Especificidade** | 96,24% | 90,48% | −5,76 p.p. |
| **Precisão** | 75,57% | 61,79% | −13,78 p.p. |
| **F1-Score** | 0,6600 | **0,6877** | **+0,0277** |

### Fatores de maior impacto (Odds Ratios no modelo final)

* **Reclamação no último mês (`reclamacao_Sim`):** OR = 4,83 (IC 95%: [3,56; 6,56], p < 0,001) - quase quintuplica a chance de churn.
* **Tempo de casa (`tempo_casa`, Box-Cox λ* = 0,27):** β̂ = −1,11 (z = −16,29, p < 0,001) - principal fator protetor contra abandono.
* **Estado civil (`estado_civil_Solteiro` vs. `Casado`):** OR = 3,09 (IC 95%: [2,22; 4,28], p < 0,001).
* **Categoria preferida (`Fashion` e `Mobile Phone` vs. `Laptop & Accessory`):** OR = 6,53 e OR = 2,29, respectivamente (p < 0,001).
* **Porte da cidade (`Tier 3` vs. `Tier 1`):** OR = 2,17 (IC 95%: [1,54; 3,04], p < 0,001), em linha com o efeito positivo da distância até o depósito.
* **Nota de satisfação (achado contraintuitivo):** frente à `Nota 1`, a chance cresce progressivamente em `Nota 3` (OR = 1,72), `Nota 4` (OR = 2,11) e `Nota 5` (OR = 2,37), indício crítico de escala invertida ou artefato da base pública discutido na Seção 6 do notebook.

### Visualizações-chave

![Forest Plot dos Odds Ratios](figures/07_forest_plot_odds_ratios.png)

![Curva ROC e Calibração de Youden no Treino](figures/08_roc_youden_train.png)

![Comparação de Métricas no Teste](figures/10_metrics_comparison_test.png)

---

## Como Executar o Projeto

### Pré-requisitos

* Ter o **Python 3.10+** instalado na sua máquina (VS Code / Jupyter) ou utilizar o Google Colab.
* Conexão à internet na primeira execução para que o `kagglehub` baixe automaticamente a base pública do Kaggle (não é necessário download manual).

### Clonar o repositório

```bash
git clone https://github.com/beatriz7227/Ecommerce-Churn-Logistic.git
```

```bash
cd Ecommerce-Churn-Logistic
```

### Instalar as dependências

```bash
pip install -r requirements.txt
```

### Executar o notebook

```bash
jupyter notebook notebooks/Regressao_Logistica_Churn_Ecommerce.ipynb
```

* Ou abra `notebooks/Regressao_Logistica_Churn_Ecommerce.ipynb` diretamente no VS Code e execute todas as células sequencialmente (`Restart & Run All`) para reproduzir todas as tabelas, métricas e figuras em `figures/`.

---

## 👥 Desenvolvido por:

* **Arthur Brandão** - [@ArthurBrandaoM](https://github.com/ArthurBrandaoM)
* **Beatriz dos Santos** - [@beatriz7227](https://github.com/beatriz7227)

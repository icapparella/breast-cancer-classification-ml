# breast-cancer-classification-ml

# Sistema de Apoio ao Diagnóstico de Câncer de Mama

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-yellow)
![Status](https://img.shields.io/badge/status-completo-success)

Projeto de classificação binária para apoiar o diagnóstico de câncer de mama, distinguindo tumores **Malignos** de **Benignos** a partir de 30 features morfológicas extraídas de imagens de citologia. Desenvolvido como Challenge da Pós-Graduação em IA para Devs (FIAP).

> **Decisão metodológica central:** o modelo foi otimizado para **Recall** (sensibilidade), não para acurácia. Em oncologia, deixar passar um tumor maligno (falso negativo) é dramaticamente pior que enviar uma paciente para um exame extra de confirmação (falso positivo).

---

## Resultados

O modelo final, avaliado em conjunto de teste (hold-out, 20% das amostras):

| Métrica | Valor | Interpretação |
|---------|------:|---------------|
| **Recall (Maligno)** | **1.0000** | Zero falsos negativos. Todos os 42 casos malignos foram detectados |
| **Precision (Benigno)** | **1.0000** | Quando o modelo classifica como benigno, nunca erra |
| **ROC-AUC** | 0.9983 | Capacidade discriminativa praticamente perfeita |
| **Brier Score** | 0.0167 | Probabilidades muito bem calibradas |
| **F1-Score (Maligno)** | 0.8936 | Equilíbrio entre cobertura e precisão |

**Modelo final:** `StandardScaler → PCA(95%) → Logistic Regression` com threshold de decisão otimizado em **0.10** (vs. padrão de 0.50).

---

## Sobre o dataset

Wisconsin Diagnostic Breast Cancer (WDBC) — carregado diretamente do
`sklearn.datasets` via `load_breast_cancer()`, sem necessidade de download manual. Está disponível publicamente no [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data).


- **569 amostras** com 30 features numéricas
- **357 Benignos (62,7%)** e **212 Malignos (37,3%)** — desbalanceamento moderado
- Features extraídas de imagens digitalizadas de **citologia aspirativa por agulha fina (FNA)**: medidas de tamanho (raio, perímetro, área), textura, suavidade, compacidade e irregularidade da borda

A convenção de classe foi invertida (`1 = Maligno`, `0 = Benigno`) para alinhar com a convenção médica padrão de "classe positiva = doença presente".

---

## Estrutura do notebook

O projeto está organizado em 12 seções cobrindo o ciclo completo de Machine Learning supervisionado:

| Seção | Tópico |
|-------|--------|
| 1 | Configuração do ambiente |
| 2 | Carga e inspeção dos dados |
| 3 | Análise Exploratória (EDA) |
| 4 | Pré-processamento com Pipeline |
| 5 | Baseline de 8 modelos |
| 6 | Validação Cruzada Estratificada (10-fold) |
| 7 | Otimização de Hiperparâmetros |
| 8 | Curvas ROC, PR e Calibração |
| 9 | Otimização de Threshold por Recall |
| 10 | Modelo Final em Produção |
| 11 | Interpretabilidade com SHAP |
| 12 | Conclusão |

---

## Decisões metodológicas centrais

1. **Recall como métrica primária** — alinhado com a prioridade clínica de minimizar falsos negativos
2. **Pipeline scikit-learn** — previne *data leakage* automaticamente
3. **Stratify em todos os splits e folds** — preserva a proporção das classes
4. **`scoring='recall'` na otimização** — alinha a função objetivo do GridSearch/RandomSearch com o objetivo clínico
5. **Threshold ajustado** (0.10 em vez de 0.50) — atinge Recall = 1.0 mantendo F1 ≥ 0.85
6. **Reconstrução matemática dos coeficientes** — recupera interpretabilidade depois do PCA via β_orig = W · β_pca
7. **SHAP em três níveis** (global, padrão, local) — garante explicabilidade clínica do sistema

---

## Como executar

### Pré-requisitos

- Python 3.10 ou superior
- pip

### Passo a passo

```bash
# 1. Clonar o repositório
git clone https://github.com/seu-usuario/fiap-challenge-breast-cancer.git
cd fiap-challenge-breast-cancer

# 2. Criar ambiente virtual (recomendado)
python -m venv venv
venv\Scripts\activate     # Windows
#source venv/bin/activate # Linux/Mac

# 3. Instalar dependências
pip install -r requirements.txt

# 4. Abrir o notebook
jupyter notebook FIAP_Challenge_Breast_Cancer.ipynb
```

O dataset é carregado automaticamente do `sklearn.datasets`, sem necessidade de download manual.

---

## Tecnologias

- **Python 3.10+**
- **scikit-learn** — modelos, métricas, pipelines, validação cruzada
- **xgboost / lightgbm** — modelos de gradient boosting
- **shap** — interpretabilidade local e global
- **pandas / numpy** — manipulação de dados
- **matplotlib / seaborn / plotly** — visualizações

---

## Considerações éticas

Este é um **sistema de apoio à decisão clínica** e não substitui o diagnóstico médico especializado. Deve ser utilizado por profissionais qualificados como uma fonte adicional de informação. Mesmo com Recall = 1.0 no conjunto de teste, validação externa em populações diversas e auditoria contínua são pré-requisitos obrigatórios para qualquer uso clínico real.


## Tratamento de Dados de Problemas Cardíacos com ML

Projeto de Machine Learning em Python para tratamento de dataset e uso posterior no projeto [Heart Health](https://github.com/Swatanho/projdsi-ufrpe).

### Objetivo
Prever a probabilidade de um paciente ter doença cardiovascular (DCV) a partir de um questionário de saúde, usando as **20 features do contrato** do app HeartHealth (3 contínuas + 13 binárias + 4 ordinais).

Dataset utilizado: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset (BRFSS 2015, ~229 mil registros, autorrelatado).

---

### Dependências

```bash
pip install -r requirements.txt
```

---

### Pastas

- `data/raw/`: datasets originais (CSV BRFSS 2015).
- `data/tratados/`: dataset pós-tratamento (`diabetes_processed.parquet`).
- `data/outliers/`: flags e comparação de outliers (Isolation Forest × HDBSCAN).
- `data/reducao/`: saídas do PCA/UMAP (variância, projeções, comparação).
- `data/resultados_cluster/`: métricas e rotulação do clustering.
- `data/modelo/`: artefato do modelo (`dcv_modelo.pkl`), métricas e curvas.
- `src/`: código-fonte (limpeza, análises, modelo, dashboard).

---

### Pipeline de análise

Cada etapa gera seus artefatos em `data/` e pode ser executada de forma independente (na ordem abaixo, cada uma depende da base tratada):

| Ordem | Script | O que faz |
|---|---|---|
| 1 | `py src/data_prep.py` | Limpeza + Isolation Forest (flag `is_outlier`) → `data/tratados/` |
| 2 | `py src/outliers_hdbscan.py` | Outliers: Isolation Forest × HDBSCAN |
| 3 | `py src/hdbscan_analise_ruido.py` | Análise do ruído HDBSCAN + varredura de parâmetros |
| 4 | `py src/clustering_comparacao.py` | Segmentação de perfis (K-Prototypes, HDBSCAN, GMM) |
| 5 | `py src/reducao_dimensionalidade.py` | PCA + UMAP (variância e visualização) |
| 6 | `py src/train_model.py` | Treina o XGBoost (threshold + recalibração) |
| 7 | `py src/auditoria_modelo.py` | Auditoria de vazamento e balanceamento |
| 8 | `py src/otimizacao_modelo.py` | Tuning + recalibração isotônica |
| 9 | `py src/smote_smotenc.py` | SMOTE × SMOTENC |
| 10 | `py src/shap_explain_pisi3.py` | Explicabilidade SHAP |
| 11 | `py src/analise_justica.py` | Fairness por grupo |
| 12 | `py src/baseline_classificacao.py` | Comparação de modelos (artigo) |

---

### Dashboard (análises)

```bash
python app.py
```

Abre o painel Plotly Dash no navegador, com as abas:

- **Visão Geral & Epidemiologia** — distribuição do desfecho, DCV por idade, carga de saúde, projeções PCA/UMAP.
- **Outliers & Qualidade** — detecção, concordância Isolation Forest × HDBSCAN, análise do ruído.
- **Fatores Clínicos & Triagem** — auditoria, sweep de threshold, curvas ROC/PR/calibração.
- **Segmentação por Clusters** — perfis de risco (radar, composição, gradiente).
- **Simulador de Risco** — predição individual com classe de risco e fatores de risco (SHAP beeswarm/force plot).

---

### Modelo de predição de DCV (reuso no app HeartHealth)

O modelo final é um **XGBoost** com `scale_pos_weight` (base desbalanceada, ~10% de prevalência), **recalibração isotônica** e **threshold operacional 0.276** (postura seletiva: equilíbrio recall ≈ precisão).

| Métrica (teste) | Valor |
|---|---|
| ROC-AUC | 0.834 |
| PR-AUC | 0.349 (baseline 0.103 ≈ 3,4×) |
| Recall / Precisão @0.276 | 0.393 / 0.398 |
| Brier (após recalibração) | 0.077 |
| Versão | 1.2.0 |

1. Executar `py src/train_model.py` (treina e gera `data/modelo/dcv_modelo.pkl` e `data/modelo/metricas_modelo.json`).
2. Para usar no app HeartHealth, copiar `src/predictor.py` e `data/modelo/dcv_modelo.pkl`:

```python
from predictor import PredictorDCV
pred = PredictorDCV.carregar('dcv_modelo.pkl')
resultado = pred.prever(dicionario_do_paciente)  # dict com as 20 features do contrato
```

3. A aba **"🧪 Simulador de Risco (Modelo)"** do próprio dashboard (`python app.py`) usa esse modelo no navegador: predição individual com classe de risco e fatores de risco (SHAP).

"""Dashboard HeartHealth (Plotly Dash) — layout e orquestração das abas.

As figuras Plotly ficam em `src/dashboard_comps.py` (reutilizadas 1:1); este
arquivo é responsável pelo carregamento dos dados, KPIs e layout geral.
Equivalente Dash da antiga app Streamlit (`app.py`), com as mesmas cinco abas.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.io as pio
import dash_bootstrap_components as dbc
from dash import Dash, dcc, html, dash_table

# Tema escuro dos gráficos Plotly (acompanha o tema escuro do dashboard).
pio.templates.default = "plotly_dark"

from src.dashboard_comps import (
    fig_auditoria_ablacao,
    fig_auditoria_sweep,
    fig_auditoria_univariada,
    fig_box_bmi,
    fig_calibracao,
    fig_calibracao_comparacao,
    fig_cluster_boxplots,
    fig_cluster_composicao_clinica,
    fig_cluster_cotovelo,
    fig_cluster_distribuicao,
    fig_cluster_gradiente,
    fig_cluster_prevalencia,
    fig_cluster_radar,
    fig_curva_pr,
    fig_curva_roc,
    fig_dcv_por_idade,
    fig_distribuicao_dcv,
    fig_health_burden,
    fig_hdbscan_caracterizacao,
    fig_hdbscan_sweep,
    fig_outliers_discordancia,
    fig_outliers_iforest,
    fig_outliers_lift,
    fig_outliers_scatter_comparacao,
    fig_prevalencia_comorbidade,
    fig_reducao_comparacao,
    fig_reducao_projecao,
    fig_reducao_scree,
    fig_shap_beeswarm,
    fig_shap_importancia,
    fig_smote_comparacao,
    fig_smote_integridade,
)
from src.simulador import render_simulador_layout, register_simulador_callbacks

# Caminhos
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "tratados" / "diabetes_processed.parquet"
RESULTADOS_CLUSTER_PATH = BASE_DIR / "data" / "resultados_cluster"

# Ordem das features no contrato == ordem das colunas de shap_valores.npy/shap_X.npy
FEATURES_ORDEM = [
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
    'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump',
    'AnyHealthcare', 'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth',
    'DiffWalk', 'Sex', 'Age', 'Education', 'Income',
]


# ==============================================================================
# Carregamento de dados (uma única vez, no startup — substitui @st.cache_data)
# ==============================================================================

def load_data():
    if not DATA_PATH.exists():
        return None
    return pd.read_parquet(DATA_PATH)


def load_cluster_resultados():
    parquet = RESULTADOS_CLUSTER_PATH / "dados_clusterizados.parquet"
    resumo = RESULTADOS_CLUSTER_PATH / "resumo_clusters.csv"
    metricas = RESULTADOS_CLUSTER_PATH / "metricas_k.csv"
    comparacao = RESULTADOS_CLUSTER_PATH / "metricas_comparacao.csv"
    if not (parquet.exists() and resumo.exists() and metricas.exists()):
        return None
    dados = {
        "dados": pd.read_parquet(parquet),
        "resumo": pd.read_csv(resumo),
        "metricas": pd.read_csv(metricas),
    }
    dados["comparacao"] = pd.read_csv(comparacao) if comparacao.exists() else None
    return dados


def load_outlier_flags():
    flags_path = BASE_DIR / "data" / "outliers" / "flags_outliers.parquet"
    if not flags_path.exists():
        return None
    return pd.read_parquet(flags_path)


def load_hdbscan_ruido():
    base = BASE_DIR / "data" / "outliers"
    paths = {
        "carac": base / "hdbscan_caracterizacao.csv",
        "sweep": base / "hdbscan_sweep.csv",
    }
    if not all(p.exists() for p in paths.values()):
        return None
    return {chave: pd.read_csv(p) for chave, p in paths.items()}


def load_auditoria():
    base = BASE_DIR / "data" / "modelo"
    paths = {
        "univ": base / "auditoria_univariada.csv",
        "ablacao": base / "ablacao_leakage.csv",
        "sweep": base / "sweep_threshold.csv",
    }
    if not all(p.exists() for p in paths.values()):
        return None
    return {chave: pd.read_csv(p) for chave, p in paths.items()}


def load_modelo_metricas():
    """Métricas/teste do artefato (metricas_modelo.json), p/ threshold e KPIs."""
    import json

    caminho = BASE_DIR / "data" / "modelo" / "metricas_modelo.json"
    if not caminho.exists():
        return None
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def load_reducao():
    base = BASE_DIR / "data" / "reducao"
    paths = {
        "pca": base / "pca_explicada.csv",
        "comparacao": base / "comparacao_reducao.csv",
        "proj_pca": base / "pca_projecao.parquet",
        "proj_umap": base / "umap_projecao.parquet",
    }
    if not all(p.exists() for p in paths.values()):
        return None
    return {
        "pca": pd.read_csv(paths["pca"]),
        "comparacao": pd.read_csv(paths["comparacao"]),
        "proj_pca": pd.read_parquet(paths["proj_pca"]),
        "proj_umap": pd.read_parquet(paths["proj_umap"]),
    }


def load_smote():
    base = BASE_DIR / "data" / "modelo"
    paths = {
        "resultados": base / "smote_smotenc.csv",
        "integridade": base / "integridade_sinteticos.csv",
    }
    if not all(p.exists() for p in paths.values()):
        return None
    return {chave: pd.read_csv(p) for chave, p in paths.items()}


def load_shap():
    base = BASE_DIR / "data" / "modelo"
    paths = {
        "importancia": base / "shap_importancia.csv",
        "valores": base / "shap_valores.npy",
        "X": base / "shap_X.npy",
    }
    if not all(p.exists() for p in paths.values()):
        return None
    importancia = pd.read_csv(paths["importancia"])
    shap = np.load(paths["valores"])
    X = np.load(paths["X"])
    ordem = importancia["feature"].tolist()  # já em ordem decrescente de importância
    col_idx = [FEATURES_ORDEM.index(f) for f in ordem]
    return {
        "importancia": importancia,
        "shap": shap[:, col_idx],
        "X": X[:, col_idx],
        "features": ordem,
    }


def load_curvas():
    """Rótulos e probabilidades do teste (bruta + calibrada) p/ as curvas ROC/PR/cal."""
    caminho = BASE_DIR / "data" / "modelo" / "curvas_teste.npz"
    if not caminho.exists():
        return None
    dados = np.load(caminho)
    return {
        "y_test": dados["y_test"],
        "prob_raw": dados["prob_raw"],
        "prob_cal": dados["prob_cal"],
    }


# Carregamento no startup
df = load_data()
cluster = load_cluster_resultados()
outlier_flags = load_outlier_flags()
hdbscan_ruido = load_hdbscan_ruido()
auditoria = load_auditoria()
modelo_metricas = load_modelo_metricas()
reducao = load_reducao()
smote = load_smote()
shap_data = load_shap()
curvas = load_curvas()


# ==============================================================================
# Helpers de layout
# ==============================================================================

def _card(label: str, value) -> dbc.Card:
    """Cartão de métrica (equivalente a st.metric)."""
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(label, className="text-muted small"),
                html.H4(value, className="mb-0"),
            ]
        ),
        className="h-100 mb-2",
    )


def _info(msg: str) -> dbc.Alert:
    """Aviso de artefato ausente (equivalente a st.info)."""
    return dbc.Alert(msg, color="info")


def _caption(msg) -> html.P:
    """Texto auxiliar em cinza (equivalente a st.caption)."""
    return html.P(msg, className="text-muted small")


def _graph(figure, **kwargs):
    """Gráfico Plotly (equivalente a st.plotly_chart)."""
    return dcc.Graph(figure=figure, config={"displayModeBar": False}, **kwargs)


def _two_cols(left, right):
    """Linha com dois gráficos lado a lado."""
    return dbc.Row([dbc.Col(left), dbc.Col(right)], className="mb-2")


# ==============================================================================
# Aba 1: Visão Geral & Epidemiologia
# ==============================================================================

def tab_visao_geral():
    blocos = [html.H4("Panorama Geral da Base de Dados")]

    total = len(df)
    casos = int(df["HeartDiseaseorAttack"].sum())
    pct = (casos / total) * 100
    imc = df["BMI"].mean()

    blocos.append(
        dbc.Row(
            [
                dbc.Col(_card("Total de Pacientes", f"{total:,}")),
                dbc.Col(_card("Casos de Doença Cardíaca", f"{casos:,}")),
                dbc.Col(_card("Prevalência de DCV", f"{pct:.2f}%")),
                dbc.Col(_card("IMC Médio (Tratado)", f"{imc:.1f}")),
            ],
            className="mb-3",
        )
    )

    blocos.append(
        _two_cols(
            [_card_title("Distribuição do Desfecho (DCV)"), _graph(fig_distribuicao_dcv(df))],
            [_card_title("DCV por Faixa Etária"), _graph(fig_dcv_por_idade(df))],
        )
    )

    # Redução de dimensionalidade (PCA + UMAP)
    blocos.append(html.Hr())
    blocos.append(html.H5("Redução de Dimensionalidade (PCA + UMAP)"))

    if reducao is None:
        blocos.append(
            _info(
                "Resultados de redução de dimensionalidade não encontrados em "
                "`data/reducao/`. Execute o script `src/reducao_dimensionalidade.py`."
            )
        )
    else:
        pca = reducao["pca"]
        comparacao = reducao["comparacao"]
        proj_pca = reducao["proj_pca"]
        proj_umap = reducao["proj_umap"]

        k90 = int((pca["var_acumulada"] >= 0.90).idxmax()) + 1
        roc_full = comparacao.loc[comparacao["n_dims"] == 20, "roc_auc"].iloc[0]
        roc_pca = comparacao.loc[
            comparacao["config"].str.startswith("PCA"), "roc_auc"
        ].max()

        blocos.append(
            dbc.Row(
                [
                    dbc.Col(_card("Componentes p/ 90% da variância", k90)),
                    dbc.Col(_card("ROC-AUC (20 features)", f"{roc_full:.3f}")),
                    dbc.Col(_card("ROC-AUC (PCA reduzido)", f"{roc_pca:.3f}")),
                ],
                className="mb-3",
            )
        )

        blocos.append(_graph(fig_reducao_scree(pca)))

        blocos.append(
            _two_cols(
                _graph(
                    fig_reducao_projecao(
                        proj_pca, "PC1", "PC2", "HeartDiseaseorAttack",
                        "PCA 2D — colorido por DCV",
                    )
                ),
                _graph(
                    fig_reducao_projecao(
                        proj_umap, "UMAP1", "UMAP2", "HeartDiseaseorAttack",
                        "UMAP 2D — colorido por DCV",
                    )
                ),
            )
        )

        if "hdbscan_ruido" in proj_umap.columns:
            blocos.append(
                _graph(
                    fig_reducao_projecao(
                        proj_umap, "UMAP1", "UMAP2", "hdbscan_ruido",
                        "UMAP 2D — colorido por ruído do HDBSCAN",
                    )
                )
            )

        blocos.append(
            _graph(fig_reducao_comparacao(comparacao, prev_base=df["HeartDiseaseorAttack"].mean()))
        )
        blocos.append(
            _caption(
                "A redução serve para visualização e entendimento da estrutura, não "
                "para ganho preditivo: o modelo com as 20 features originais iguala "
                "ou supera os componentes principais."
            )
        )

    return blocos


def _card_title(titulo: str) -> html.H6:
    return html.H6(titulo, className="text-secondary")


# ==============================================================================
# Aba 2: Outliers & Qualidade dos Dados
# ==============================================================================

def tab_outliers():
    blocos = [html.H4("Diagnóstico do Tratamento de Dados e Outliers")]

    outlier_count = int(df["is_outlier"].sum())
    pct_outlier = outlier_count / len(df) * 100

    col_esq = [
        _card_title("Distribuição do IMC (BMI) Pós-Winsorização"),
        _graph(fig_box_bmi(df)),
    ]
    col_dir = [
        _card_title("Outliers Multivariados (Isolation Forest)"),
        html.P(
            f"**Total de registros sinalizados como anomalia:** "
            f"{outlier_count:,} ({pct_outlier:.2f}%)"
        ),
        _graph(fig_outliers_iforest(df)),
    ]
    blocos.append(_two_cols(col_esq, col_dir))

    # Comparação Isolation Forest × HDBSCAN
    blocos.append(html.Hr())
    blocos.append(html.H5("Comparação: Isolation Forest × HDBSCAN"))

    if outlier_flags is None or len(outlier_flags) != len(df):
        blocos.append(
            _info(
                "Resultados da comparação HDBSCAN não encontrados em "
                "`data/outliers/flags_outliers.parquet`. Execute o script "
                "`src/outliers_hdbscan.py` para gerar esta seção."
            )
        )
    else:
        df_comp = df.reset_index(drop=True).copy()
        df_comp["hdbscan"] = outlier_flags["hdbscan"].to_numpy()
        df_comp["hdbscan_avaliado"] = outlier_flags["hdbscan_avaliado"].to_numpy()
        subs = df_comp[df_comp["hdbscan_avaliado"]]

        prev_base = df_comp["HeartDiseaseorAttack"].mean()
        n_if = int(df_comp["is_outlier"].sum())
        n_hdb = int(subs["hdbscan"].sum())
        lift_if = (
            df_comp.loc[df_comp["is_outlier"], "HeartDiseaseorAttack"].mean() / prev_base
        )
        lift_hdb = (
            subs.loc[subs["hdbscan"], "HeartDiseaseorAttack"].mean() / prev_base
        )

        blocos.append(
            dbc.Row(
                [
                    dbc.Col(_card("Outliers (Isolation Forest)", f"{n_if:,}")),
                    dbc.Col(_card("Ruído (HDBSCAN)", f"{n_hdb:,}")),
                    dbc.Col(_card("Lift IF", f"{lift_if:.2f}x")),
                    dbc.Col(_card("Lift HDBSCAN", f"{lift_hdb:.2f}x")),
                ],
                className="mb-3",
            )
        )
        blocos.append(
            _caption(
                "O HDBSCAN foi avaliado numa subamostra estratificada de 50 mil "
                "registros (rótulo -1 = ruído); o Isolation Forest cobre a base completa."
            )
        )

        blocos.append(
            _two_cols(
                _graph(
                    fig_outliers_scatter_comparacao(
                        df_comp, "is_outlier",
                        "Isolation Forest — IMC × Dias de Saúde Física",
                    )
                ),
                _graph(
                    fig_outliers_scatter_comparacao(
                        subs, "hdbscan",
                        "HDBSCAN (ruído) — IMC × Dias de Saúde Física",
                    )
                ),
            )
        )

        blocos.append(_graph(fig_outliers_discordancia(subs)))
        blocos.append(_graph(fig_outliers_lift(df_comp)))

    # Análise do ruído do HDBSCAN (o que é marcado + ajuste de parâmetros)
    blocos.append(html.Hr())
    blocos.append(html.H5("O que o HDBSCAN identifica como ruído + ajuste de parâmetros"))

    if hdbscan_ruido is None:
        blocos.append(
            _info(
                "Resultados da análise do ruído do HDBSCAN não encontrados em "
                "`data/outliers/`. Execute o script `src/hdbscan_analise_ruido.py` "
                "para gerar esta seção."
            )
        )
    else:
        carac = hdbscan_ruido["carac"]
        sweep = hdbscan_ruido["sweep"]

        # Top features que empurram para o ruído (maior razão)
        top = carac.dropna(subset=["razao"]).sort_values("razao", ascending=False)
        n_ruido_pct = sweep.loc[
            (sweep["min_cluster_size"] == 50)
            & (sweep["min_samples"] == 5)
            & (sweep["cluster_selection_method"] == "eom"),
            "frac_ruido",
        ]
        frac_baseline = float(n_ruido_pct.iloc[0]) if len(n_ruido_pct) else float("nan")

        blocos.append(
            _caption(
                "O rótulo -1 do HDBSCAN marca pontos em regiões de **baixa densidade** "
                "no espaço das 20 features — combinações raras, não necessariamente "
                "risco clínico. Por isso o lift (~1,6x) é menor que o do Isolation "
                "Forest (2,85x)."
            )
        )
        blocos.append(
            dbc.Row(
                [
                    dbc.Col(
                        _card(
                            "Fração de ruído (config. atual)",
                            f"{frac_baseline * 100:.1f}%",
                        )
                    ),
                    dbc.Col(
                        _card(
                            "Feature que mais empurra ao ruído",
                            f"{top.iloc[0]['feature']}",
                        )
                    ),
                    dbc.Col(
                        _card(
                            "Razão dessa feature (ruído/inlier)",
                            f"{top.iloc[0]['razao']:.1f}x",
                        )
                    ),
                ],
                className="mb-3",
            )
        )
        blocos.append(_graph(fig_hdbscan_caracterizacao(carac)))
        blocos.append(_graph(fig_hdbscan_sweep(sweep)))
        blocos.append(
            _caption(
                "Ajustar `min_cluster_size` muda o **tamanho** do ruído (menor = mais "
                "clusters, menos ruído), mas o lift fica estável — o ruído continua "
                "sendo 'periferia de baixa densidade', não risco concentrado. O "
                "HDBSCAN segue como verificação complementar ao Isolation Forest."
            )
        )

    return blocos


# ==============================================================================
# Aba 3: Fatores Clínicos & Triagem
# ==============================================================================

def tab_clinicos():
    blocos = [html.H4("Análise de Fatores Clínicos de Risco")]

    blocos.append(
        _two_cols(
            [
                _card_title("Prevalência de DCV por Índice de Comorbidades"),
                _graph(fig_prevalencia_comorbidade(df)),
            ],
            [
                _card_title("Carga de Saúde Comprometida"),
                _graph(fig_health_burden(df)),
            ],
        )
    )

    # Auditoria do modelo
    blocos.append(html.Hr())
    blocos.append(html.H5("Auditoria do Modelo (vazamento, balanceamento, threshold)"))

    if auditoria is None:
        blocos.append(
            _info(
                "Resultados da auditoria não encontrados em `data/modelo/`. Execute "
                "o script `src/auditoria_modelo.py` para gerar esta seção."
            )
        )
    else:
        univ = auditoria["univ"]
        ablacao = auditoria["ablacao"]
        sweep = auditoria["sweep"]

        top_univ = univ.sort_values("auc_discriminante", ascending=False).iloc[0]
        roc_completo = ablacao.loc[
            ablacao["config"].str.startswith("completo"), "roc_auc"
        ].iloc[0]
        t_050 = sweep.loc[(sweep["threshold"] - 0.5).abs().idxmin()]

        # Ponto de operação atual (threshold de equilíbrio ~0.276), lido do
        # artefato; fallback para @0.5 se o json não estiver disponível.
        if modelo_metricas is not None:
            teste = modelo_metricas.get("xgb_teste", {})
            thr = modelo_metricas.get("threshold", 0.276)
            thr_antigo = modelo_metricas.get("threshold_antigo", 0.075)
            rec_atual = teste.get("recall", t_050["recall"])
            pre_atual = teste.get("precisao", t_050["precisao"])
            roc_atual = teste.get("roc_auc", roc_completo)
            pr_atual = teste.get("pr_auc", None)
        else:
            thr = 0.276
            thr_antigo = 0.075
            rec_atual = t_050["recall"]
            pre_atual = t_050["precisao"]
            roc_atual = roc_completo
            pr_atual = None

        blocos.append(
            dbc.Row(
                [
                    dbc.Col(_card("ROC-AUC (teste)", f"{roc_atual:.3f}")),
                    dbc.Col(_card("PR-AUC (teste)", f"{pr_atual:.3f}" if pr_atual is not None else "—")),
                    dbc.Col(_card(f"Recall @ {thr:.3f}", f"{rec_atual:.2f}")),
                    dbc.Col(_card(f"Precisão @ {thr:.3f}", f"{pre_atual:.2f}")),
                ],
                className="mb-3",
            )
        )

        blocos.append(
            _caption(
                "Nenhuma feature isolada atinge o limiar de vazamento (AUC 0.85); "
                "a ablação mostra que o modelo não depende indevidamente de uma "
                f"variável só. O threshold operacional foi movido de {thr_antigo:.3f} "
                "(triagem sensível, marcando quase metade da base) para "
                f"~{thr:.3f} (equilíbrio recall ≈ precisão: {rec_atual:.2f}/"
                f"{pre_atual:.2f}, marcando ~10%) — o modelo deixa de 'chutar' "
                "quase metade da base como risco."
            )
        )

        blocos.append(
            _two_cols(
                _graph(fig_auditoria_sweep(sweep, threshold=thr, threshold_antigo=thr_antigo)),
                _graph(fig_auditoria_univariada(univ)),
            )
        )
        blocos.append(
            _graph(fig_auditoria_ablacao(ablacao, prev_base=df["HeartDiseaseorAttack"].mean()))
        )

        # Curvas ROC / PR / calibração (artefato data/modelo/curvas_teste.npz)
        blocos.append(html.H5("Curvas do Modelo (ROC, PR e Calibração)"))
        if curvas is None:
            blocos.append(
                _info(
                    "Curvas não encontradas em `data/modelo/curvas_teste.npz`. "
                    "Execute novamente `src/train_model.py` (versão >= 1.2.0) para "
                    "persistir as probabilidades do teste e gerar esta seção."
                )
            )
        else:
            prev_base = df["HeartDiseaseorAttack"].mean()
            blocos.append(
                _two_cols(
                    _graph(fig_curva_roc(curvas["y_test"], curvas["prob_cal"])),
                    _graph(fig_curva_pr(curvas["y_test"], curvas["prob_cal"], prev_base=prev_base)),
                )
            )
            blocos.append(_graph(fig_calibracao(curvas["y_test"], curvas["prob_cal"])))
            # TODO(remover em breve): comparação antes × depois da recalibração.
            blocos.append(
                _graph(
                    fig_calibracao_comparacao(
                        curvas["y_test"], curvas["prob_raw"], curvas["prob_cal"]
                    )
                )
            )
            blocos.append(
                _caption(
                    "As curvas usam a probabilidade CALIBRADA (pós-recalibração "
                    "isotônica). O reliability diagram mostra a diagonal (calibração "
                    "perfeita) — quanto mais próximo dela, mais fiel é o '% de risco'."
                )
            )

    # SMOTE × SMOTENC
    blocos.append(html.Hr())
    blocos.append(html.H5("SMOTE × SMOTENC (estratégia de balanceamento)"))

    if smote is None:
        blocos.append(
            _info(
                "Resultados da comparação SMOTE × SMOTENC não encontrados em "
                "`data/modelo/`. Execute o script `src/smote_smotenc.py`."
            )
        )
    else:
        resultados = smote["resultados"]
        integridade = smote["integridade"]

        roc_base = resultados.loc[
            resultados["estrategia"].str.startswith("scale_pos_weight"), "roc_auc"
        ].iloc[0]
        frac_inv_smote = integridade.loc[
            integridade["metodo"] == "SMOTE", "frac_binarias_invalidas"
        ].iloc[0]
        frac_inv_smotenc = integridade.loc[
            integridade["metodo"] == "SMOTENC", "frac_binarias_invalidas"
        ].iloc[0]

        blocos.append(
            dbc.Row(
                [
                    dbc.Col(_card("ROC-AUC (scale_pos_weight)", f"{roc_base:.3f}")),
                    dbc.Col(_card("Inválidos — SMOTE", f"{frac_inv_smote * 100:.1f}%")),
                    dbc.Col(_card("Inválidos — SMOTENC", f"{frac_inv_smotenc * 100:.1f}%")),
                ],
                className="mb-3",
            )
        )
        blocos.append(
            _caption(
                "17 das 20 features são categóricas (13 binárias + 4 ordinais). O "
                "SMOTE interpola e gera valores fracionários inválidos em binárias; "
                "o SMOTENC usa a moda e mantém 0/1. Como o XGBoost já pondera a "
                "classe com `scale_pos_weight`, o oversampling não traz ganho — mas "
                "se for usado, deve ser SMOTENC."
            )
        )

        blocos.append(
            _two_cols(
                _graph(fig_smote_integridade(integridade)),
                _graph(fig_smote_comparacao(resultados, prev_base=df["HeartDiseaseorAttack"].mean())),
            )
        )

    return blocos


# ==============================================================================
# Aba 4: Segmentação por Clusters
# ==============================================================================

def tab_clusters():
    blocos = [html.H4("Segmentação de Perfis (K-Prototypes)")]

    if cluster is None:
        blocos.append(
            _info(
                "Resultados do clustering não encontrados em "
                "`data/resultados_cluster/`. Execute o script "
                "`src/clustering_comparacao.py` para gerar os dados desta aba."
            )
        )
        return blocos

    dfc = cluster["dados"]
    resumo = cluster["resumo"]
    metricas = cluster["metricas"]
    comparacao = cluster["comparacao"]

    k_final = int(resumo["Cluster"].nunique())
    sil_k = metricas.loc[metricas["k"] == k_final, "silhueta"]
    sil_k = float(sil_k.iloc[0]) if len(sil_k) else float("nan")

    blocos.append(
        dbc.Row(
            [
                dbc.Col(_card("Clusters (k)", k_final)),
                dbc.Col(_card("Registros Segmentados", f"{len(dfc):,}")),
                dbc.Col(_card("Silhueta do k Escolhido", f"{sil_k:.3f}")),
                dbc.Col(_card("Lift do Cluster de Maior Risco", f"{resumo['lift_dcv'].max():.2f}x")),
            ],
            className="mb-3",
        )
    )

    blocos.append(html.Hr())

    blocos.append(
        _two_cols(
            [
                _card_title("Tamanho dos Clusters"),
                _graph(fig_cluster_distribuicao(dfc)),
            ],
            [
                _card_title("Prevalência de DCV por Cluster"),
                _graph(fig_cluster_prevalencia(dfc)),
            ],
        )
    )

    blocos.append(_card_title("Contínuas por Cluster"))
    blocos.append(_graph(fig_cluster_boxplots(dfc)))

    blocos.append(
        _two_cols(
            [
                _card_title("Composição Clínica por Cluster"),
                _graph(fig_cluster_composicao_clinica(dfc)),
            ],
            [
                _card_title("Perfil dos Clusters (Radar)"),
                _graph(fig_cluster_radar(resumo)),
                _caption(
                    "Idade média e GenHlth no radar permitem checar se o gradiente "
                    "de risco é real ou artefato de idade/percepção de saúde."
                ),
            ],
        )
    )

    # Expander: escolha do k
    expander_conteudo = [
        _graph(fig_cluster_cotovelo(metricas, k_escolhido=k_final)),
        _caption(
            "A silhueta (calculada sobre contínuas padronizadas + one-hot das "
            "categóricas) favorece k=2, mas é ruidosa em dados mistos. O k final "
            f"(k={k_final}) foi escolhido pelo **gradiente de risco** + "
            "interpretabilidade — ver gráfico abaixo."
        ),
    ]
    if comparacao is not None:
        expander_conteudo.append(
            _graph(fig_cluster_gradiente(comparacao, k_final))
        )
        expander_conteudo.append(html.P("**Comparação de estratégias (subamostra de 20 mil):**"))
        expander_conteudo.append(
            dash_table.DataTable(
                data=comparacao.round(3).to_dict("records"),
                columns=[{"name": c, "id": c} for c in comparacao.columns],
                style_table={"overflowX": "auto"},
                style_cell={
                    "textAlign": "left",
                    "padding": "4px 8px",
                    "fontSize": "13px",
                    "backgroundColor": "#262730",
                    "color": "#fafafa",
                },
                style_header={
                    "fontWeight": "bold",
                    "backgroundColor": "#33333d",
                    "color": "#fafafa",
                },
            )
        )
        expander_conteudo.append(
            _caption(
                "O HDBSCAN produz muitos clusters pequenos + ~22-26% de ruído "
                "(não responde 'quais perfis existem?'); o GMM assume "
                "gaussianidade violada pelas binárias. O K-Prototypes segue o "
                "mais adequado para a base mista."
            )
        )

    blocos.append(
        html.Details(
            [html.Summary("Método: escolha do k (cotovelo + silhueta)"), *expander_conteudo]
        )
    )

    return blocos


# ==============================================================================
# Aba 5: Simulador + Explicabilidade global (SHAP)
# ==============================================================================

def tab_simulador():
    blocos = render_simulador_layout()

    blocos.append(html.Hr())
    blocos.append(html.H5("🔎 Explicabilidade Global (SHAP)"))

    if shap_data is None:
        blocos.append(
            _info(
                "Resultados do SHAP global não encontrados em `data/modelo/`. "
                "Execute o script `src/shap_explain_pisi3.py`."
            )
        )
    else:
        importancia = shap_data["importancia"]
        top_feature = importancia.iloc[0]

        blocos.append(
            dbc.Row(
                [
                    dbc.Col(_card("Feature mais influente", f"{top_feature['feature']}")),
                    dbc.Col(_card("Média |SHAP|", f"{top_feature['shap_media_absoluta']:.3f}")),
                    dbc.Col(_card("Registros analisados", f"{shap_data['shap'].shape[0]:,}")),
                ],
                className="mb-3",
            )
        )
        blocos.append(
            _caption(
                "Contribuições SHAP (via `pred_contribs` nativo do XGBoost) sobre uma "
                "amostra estratificada do teste. À direita do zero, a feature aumenta "
                "o risco; à esquerda, reduz."
            )
        )
        blocos.append(_graph(fig_shap_importancia(importancia)))
        blocos.append(
            _graph(
                fig_shap_beeswarm(
                    shap_data["shap"], shap_data["X"], shap_data["features"]
                )
            )
        )

    return blocos


# ==============================================================================
# App
# ==============================================================================

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="HeartHealth — Dashboard de Triagem e Análise",
    suppress_callback_exceptions=True,
)

header = dbc.Row(
    dbc.Col(
        [
            html.H1("❤️ HeartHealth — Painel de Análise Exploratória e Triagem"),
            html.P(
                "Ferramenta de análise epidemiológica e suporte à triagem de risco "
                "clínico cardiovascular.",
                className="text-muted",
            ),
        ]
    ),
    className="mt-3 mb-2",
)

if df is None:
    app.layout = dbc.Container(
        [
            header,
            dbc.Alert(
                f"Arquivo tratado não encontrado em {DATA_PATH}. Execute primeiro "
                "o script 'src/data_prep.py'.",
                color="danger",
            ),
        ],
        fluid=True,
    )
else:
    app.layout = dbc.Container(
        [
            header,
            dbc.Tabs(
                [
                    dbc.Tab(tab_visao_geral(), label="📊 Visão Geral & Epidemiologia", tab_id="tab-visao"),
                    dbc.Tab(tab_outliers(), label="🔍 Outliers & Qualidade dos Dados", tab_id="tab-outliers"),
                    dbc.Tab(tab_clinicos(), label="🩺 Fatores Clínicos & Triagem", tab_id="tab-clinicos"),
                    dbc.Tab(tab_clusters(), label="🧩 Segmentação por Clusters", tab_id="tab-clusters"),
                    dbc.Tab(tab_simulador(), label="🧪 Simulador de Risco (Modelo)", tab_id="tab-simulador"),
                ],
                id="tabs",
                active_tab="tab-visao",
                className="mt-3",
            ),
        ],
        fluid=True,
    )

register_simulador_callbacks(app)


if __name__ == "__main__":
    app.run(debug=True)

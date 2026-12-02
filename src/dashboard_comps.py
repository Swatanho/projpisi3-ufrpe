"""Componentes visuais (figuras Plotly) do dashboard HeartHealth.

Cada função recebe o DataFrame tratado e retorna uma figura Plotly,
mantendo este módulo separado do layout definido em `app.py`.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

# Paleta de sinal (desfecho/anomalia — carrega "bom/ruim")
COR_NORMAL = "#2ec4b6"   # sem DCV / inlier
COR_RISCO = "#e71d36"    # com DCV / anomalia
COR_DESTAQUE = "#ff9f1c"  # atenção/destaque

# Paleta neutra (métricas, métodos, categorias — sem carga de bom/ruim)
COR_NEUTRA_A = "#5b8def"  # azul
COR_NEUTRA_B = "#b07ce8"  # roxo
COR_NEUTRA_C = "#55b98c"  # verde


def _rotulo_dcv(df: pd.DataFrame) -> pd.DataFrame:
    """Copia o DataFrame e mapeia o desfecho 0/1 para rótulos legíveis."""
    df_out = df.copy()
    df_out["Desfecho"] = df_out["HeartDiseaseorAttack"].map(
        {0: "Sem DCV", 1: "Com DCV"}
    )
    return df_out


def fig_distribuicao_dcv(df: pd.DataFrame):
    """Rosca com a proporção do desfecho (Sem DCV vs. Com DCV)."""
    dados = _rotulo_dcv(df)
    return px.pie(
        dados,
        names="Desfecho",
        title="Proporção de Casos de Doença Cardíaca",
        color="Desfecho",
        color_discrete_map={"Sem DCV": COR_NORMAL, "Com DCV": COR_RISCO},
        hole=0.4,
    )


def fig_dcv_por_idade(df: pd.DataFrame):
    """Barras 100% empilhadas: prevalência de DCV por faixa etária.

    Usa proporção (em vez de contagem absoluta) para que a classe minoritária
    (~10%) não fique invisível diante da majoritária.
    """
    df_age = (
        df.groupby(["Age", "HeartDiseaseorAttack"]).size().reset_index(name="Contagem")
    )
    total = df_age.groupby("Age")["Contagem"].transform("sum")
    df_age["Proporção (%)"] = df_age["Contagem"] / total * 100
    df_age["Desfecho"] = df_age["HeartDiseaseorAttack"].map(
        {0: "Sem DCV", 1: "Com DCV"}
    )
    return px.bar(
        df_age,
        x="Age",
        y="Proporção (%)",
        color="Desfecho",
        barmode="stack",
        labels={"Age": "Faixa Etária (1 a 13)", "Proporção (%)": "% da Faixa Etária"},
        color_discrete_map={"Sem DCV": COR_NORMAL, "Com DCV": COR_RISCO},
    )


def fig_box_bmi(df: pd.DataFrame):
    """Boxplot do IMC após a winsorização (limites percentis aplicados)."""
    return px.box(
        df,
        y="BMI",
        points=False,
        title="Boxplot do IMC (Limites Percentis Aplicados)",
        color_discrete_sequence=[COR_DESTAQUE],
    )


def fig_outliers_iforest(df: pd.DataFrame, n_amostra: int = 5000, seed: int = 42):
    """Dispersão (IMC vs. dias de saúde física comprometida) destacando outliers do Isolation Forest."""
    amostra = df.sample(n_amostra, random_state=seed)  # amostragem para performance
    amostra = amostra.sort_values("is_outlier")  # outliers por cima
    return px.scatter(
        amostra,
        x="BMI",
        y="PhysHlth",
        color="is_outlier",
        opacity=0.6,
        title="Amostra de Detecção (IMC vs. Dias de Saúde Física Comprometida)",
        color_discrete_map={False: COR_NORMAL, True: COR_RISCO},
        labels={"is_outlier": "É Outlier?"},
    )


# ---------------------------------------------------------------------------
# Comparação Isolation Forest x HDBSCAN — saídas de src/outliers_hdbscan.py
# ---------------------------------------------------------------------------


def _amostra_scatter(df: pd.DataFrame, n_amostra: int, seed: int) -> pd.DataFrame:
    """Amostra aleatória (se necessário) para manter o scatter responsivo."""
    if len(df) > n_amostra:
        return df.sample(n_amostra, random_state=seed)
    return df


def fig_outliers_scatter_comparacao(
    df: pd.DataFrame, coluna: str, titulo: str, n_amostra: int = 5000, seed: int = 42
):
    """Scatter reutilizável (IMC × dias de saúde física) colorido pela flag de um método.

    `coluna` é booleana (`is_outlier` p/ Isolation Forest ou `hdbscan` p/ o ruído
    do HDBSCAN). Para o HDBSCAN, `df` já deve estar filtrado pela subamostra
    avaliada (`hdbscan_avaliado == True`).
    """
    amostra = _amostra_scatter(df, n_amostra, seed)
    amostra = amostra.sort_values(coluna)  # sinalizados (True) por cima
    return px.scatter(
        amostra,
        x="BMI",
        y="PhysHlth",
        color=coluna,
        opacity=0.6,
        title=titulo,
        color_discrete_map={False: COR_NORMAL, True: COR_RISCO},
        labels={"PhysHlth": "Dias de Saúde Física Comprometida", coluna: "É Outlier?"},
    )


def fig_outliers_discordancia(df_subs: pd.DataFrame, n_amostra: int = 5000, seed: int = 42):
    """Dispersão da concordância/discordância IF × HDBSCAN (subamostra avaliada).

    Categoriza cada registro em: ambos marcaram como outlier, só o Isolation
    Forest, só o HDBSCAN, ou nenhum — evidenciando onde os métodos divergem.
    """
    amostra = _amostra_scatter(df_subs, n_amostra, seed).copy()
    iso = amostra["is_outlier"].astype(bool)
    hdb = amostra["hdbscan"].astype(bool)
    amostra["Categoria"] = np.select(
        [iso & hdb, iso & ~hdb, ~iso & hdb],
        ["Ambos outlier", "Só Isolation Forest", "Só HDBSCAN"],
        default="Nenhum",
    )
    cores = {
        "Ambos outlier": COR_RISCO,
        "Só Isolation Forest": COR_DESTAQUE,
        "Só HDBSCAN": COR_NEUTRA_A,
        "Nenhum": COR_NORMAL,
    }
    ordem = ["Nenhum", "Só HDBSCAN", "Só Isolation Forest", "Ambos outlier"]
    return px.scatter(
        amostra,
        x="BMI",
        y="PhysHlth",
        color="Categoria",
        opacity=0.6,
        title="Concordância/Discordância entre Isolation Forest e HDBSCAN",
        color_discrete_map=cores,
        category_orders={"Categoria": ordem},
        labels={"PhysHlth": "Dias de Saúde Física Comprometida"},
    )


def fig_outliers_lift(df: pd.DataFrame):
    """Barras do lift de DCV (prevalência nos outliers ÷ base) por método.

    O Isolation Forest é medido na base completa; o HDBSCAN apenas na
    subamostra avaliada (coluna `hdbscan_avaliado`).
    """
    prev_base = df["HeartDiseaseorAttack"].mean()
    subs = df[df["hdbscan_avaliado"]]
    lift_if = df.loc[df["is_outlier"], "HeartDiseaseorAttack"].mean() / prev_base
    lift_hdb = subs.loc[subs["hdbscan"], "HeartDiseaseorAttack"].mean() / prev_base
    dados = pd.DataFrame(
        [
            {"Método": "Isolation Forest", "Lift": lift_if},
            {"Método": "HDBSCAN (subamostra)", "Lift": lift_hdb},
        ]
    )
    fig = px.bar(
        dados,
        x="Método",
        y="Lift",
        text="Lift",
        title="Lift de DCV nos Outliers (prevalência nos outliers ÷ base)",
        color="Método",
        color_discrete_map={
            "Isolation Forest": COR_NEUTRA_A,
            "HDBSCAN (subamostra)": COR_NEUTRA_B,
        },
    )
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color="#333333",
        annotation_text="Lift = 1 (sem sinal)",
    )
    fig.update_traces(texttemplate="%{text:.2f}x", textposition="outside")
    fig.update_layout(showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Análise do ruído do HDBSCAN — saídas de src/hdbscan_analise_ruido.py
# ---------------------------------------------------------------------------


def fig_hdbscan_caracterizacao(carac: pd.DataFrame):
    """Razão (ruído/inlier) de cada feature — o que "empurra" um ponto ao ruído.

    `carac` vem de `hdbscan_caracterizacao.csv` (colunas feature, tipo, razao).
    Razão >1 = o ruído concentra o fator; <1 = dilui. As features contínuas
    (MentHlth/PhysHlth) e clínicas (DiffWalk/Stroke) dominam a razão porque o
    ruído é a "periferia" de baixa densidade: combinações raras de saúde ruim.
    """
    dados = carac.dropna(subset=["razao"]).sort_values("razao", ascending=True)
    # Neutro (não é "bom/ruim"): >1 concentra o fator no ruído, <1 dilui.
    cores = [COR_NEUTRA_B if r > 1 else COR_NEUTRA_A for r in dados["razao"]]
    fig = go.Figure(
        go.Bar(
            x=dados["razao"], y=dados["feature"], orientation="h",
            marker_color=cores, text=dados["razao"].round(2), textposition="outside",
        )
    )
    fig.add_vline(
        x=1.0, line_dash="dash", line_color="#666666",
        annotation_text="razão = 1 (sem diferença)",
    )
    fig.update_layout(
        title="O que o HDBSCAN marca como ruído (razão ruído/inlier por feature)",
        xaxis_title="Razão média (ruído ÷ inlier) — >1 concentra o fator",
        yaxis_title="Feature",
        height=560,
    )
    return fig


def fig_hdbscan_sweep(sweep: pd.DataFrame):
    """Fração de ruído e lift por configuração de parâmetros do HDBSCAN.

    `sweep` vem de `hdbscan_sweep.csv`. Mostra que `min_cluster_size` controla a
    fração de ruído (menor = mais clusters, menos ruído), enquanto o lift do
    ruído fica estável (~1.5-1.7x) — ou seja, ajustar parâmetros muda o
    *tamanho* do ruído, não a sua associação clínica.
    """
    dados = sweep.copy()
    dados["config"] = dados.apply(
        lambda r: f"mcs={r['min_cluster_size']}, ms={r['min_samples']}, "
                  f"{r['cluster_selection_method']}", axis=1
    )
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=dados["config"], y=dados["frac_ruido"], name="Fração de ruído",
            marker_color=COR_DESTAQUE, text=(dados["frac_ruido"] * 100).round(1),
            texttemplate="%{text}%",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dados["config"], y=dados["lift"], name="Lift de DCV no ruído",
            mode="lines+markers", line={"color": COR_RISCO},
        ),
        secondary_y=True,
    )
    fig.add_hline(
        y=1.0, line_dash="dash", line_color="#666666",
        annotation_text="lift = 1", secondary_y=True,
    )
    fig.update_xaxes(title_text="Configuração", tickangle=-20)
    fig.update_yaxes(title_text="Fração de ruído", secondary_y=False, range=[0, 1])
    fig.update_yaxes(title_text="Lift de DCV", secondary_y=True)
    fig.update_layout(
        title="HDBSCAN — fração de ruído e lift por configuração (subamostra 50k)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def fig_prevalencia_comorbidade(df: pd.DataFrame):
    """Barras com a taxa de DCV (%) por número de comorbidades acumuladas."""
    df_com = (
        df.groupby("Comorbidity_Index")["HeartDiseaseorAttack"].mean().reset_index()
    )
    df_com["Taxa_DCV_%"] = df_com["HeartDiseaseorAttack"] * 100
    return px.bar(
        df_com,
        x="Comorbidity_Index",
        y="Taxa_DCV_%",
        text_auto=".1f",
        title="Taxa de DCV (%) vs. Nº de Comorbidades Acumuladas",
        labels={"Comorbidity_Index": "Índice de Comorbidades (0 a 4)"},
        color_discrete_sequence=[COR_RISCO],
    )


def fig_health_burden(df: pd.DataFrame):
    """Histograma do índice de carga de saúde (física + mental) por desfecho.

    `histnorm="percent"` normaliza cada classe para 100%, permitindo comparar as
    distribuições apesar do desbalanceamento (~10% de casos).
    """
    dados = _rotulo_dcv(df)
    fig = px.histogram(
        dados,
        x="Health_Burden_Index",
        color="Desfecho",
        barmode="overlay",
        histnorm="percent",
        title="Distribuição do Comprometimento Físico + Mental (Dias no Mês)",
        color_discrete_map={"Sem DCV": COR_NORMAL, "Com DCV": COR_RISCO},
    )
    fig.update_traces(opacity=0.6)
    fig.update_yaxes(title_text="% (normalizado por classe)")
    return fig


# ---------------------------------------------------------------------------
# Segmentação por clusters (K-Prototypes) — saídas de src/clustering_comparacao.py
# ---------------------------------------------------------------------------


def fig_cluster_distribuicao(dfc: pd.DataFrame):
    """Barras com o tamanho de cada cluster (registros e % da base)."""
    contagens = dfc["Cluster"].value_counts().sort_index().reset_index()
    contagens.columns = ["Cluster", "Registros"]
    contagens["% da Base"] = contagens["Registros"] / len(dfc) * 100
    contagens["Rotulo"] = contagens.apply(
        lambda r: f"{r['Registros']:,} ({r['% da Base']:.1f}%)", axis=1
    )
    return px.bar(
        contagens,
        x="Cluster",
        y="Registros",
        text="Rotulo",
        title="Tamanho dos Clusters (Registros e % da Base)",
        labels={"Registros": "Nº de Registros"},
        color_discrete_sequence=[COR_DESTAQUE],
    )


def fig_cluster_prevalencia(dfc: pd.DataFrame):
    """Prevalência de DCV por cluster, com linha da base e lift anotado."""
    prev_base = dfc["HeartDiseaseorAttack"].mean() * 100
    prev = dfc.groupby("Cluster")["HeartDiseaseorAttack"].mean().reset_index(name="taxa")
    prev["Prevalência (%)"] = prev["taxa"] * 100
    prev["Lift"] = prev["Prevalência (%)"] / prev_base
    prev["Rotulo"] = prev.apply(
        lambda r: f"{r['Prevalência (%)']:.1f}% ({r['Lift']:.2f}x)", axis=1
    )
    fig = px.bar(
        prev,
        x="Cluster",
        y="Prevalência (%)",
        text="Rotulo",
        title="Prevalência de DCV por Cluster (% e lift vs. base)",
        color_discrete_sequence=[COR_RISCO],
    )
    fig.add_hline(
        y=prev_base,
        line_dash="dash",
        line_color="#333333",
        annotation_text=f"Base: {prev_base:.1f}%",
        annotation_position="top left",
    )
    return fig


def fig_cluster_boxplots(dfc: pd.DataFrame):
    """Boxplots das contínuas (IMC e dias de saúde física/mental) por cluster."""
    df_melt = dfc.melt(
        id_vars="Cluster",
        value_vars=["BMI", "MentHlth", "PhysHlth"],
        var_name="Variável",
        value_name="Valor",
    )
    return px.box(
        df_melt,
        x="Cluster",
        y="Valor",
        facet_col="Variável",
        points=False,
        title="Contínuas por Cluster (IMC e Dias de Saúde Comprometida)",
    )


def fig_cluster_composicao_clinica(dfc: pd.DataFrame):
    """% de fatores clínicos de risco por cluster (barras agrupadas)."""
    fatores = ["HighBP", "HighChol", "Smoker", "Stroke", "DiffWalk"]
    comp = dfc.groupby("Cluster")[fatores].mean().mul(100).reset_index()
    df_melt = comp.melt(id_vars="Cluster", var_name="Fator", value_name="%")
    rotulos = {
        "HighBP": "Hipertensão",
        "HighChol": "Colesterol Alto",
        "Smoker": "Fumante",
        "Stroke": "AVC",
        "DiffWalk": "Dificuldade p/ Andar",
    }
    df_melt["Fator"] = df_melt["Fator"].map(rotulos)
    return px.bar(
        df_melt,
        x="Fator",
        y="%",
        color="Cluster",
        barmode="group",
        title="Composição Clínica por Cluster (% com o fator)",
    )


def fig_cluster_radar(resumo: pd.DataFrame):
    """Radar com o perfil dos clusters (eixos escalados 0-1 entre clusters).

    Idade média e GenHlth entram de propósito: permitem checar se o
    gradiente de risco não é artefato de confundidores (ex.: clusters
    apenas mais velhos).
    """
    eixos = {
        "IMC": "bmi_medio",
        "GenHlth": "genhlth_medio",
        "Dias Saúde Física": "physhlth_medio",
        "Dias Saúde Mental": "menthlth_medio",
        "Idade Média": "idade_media",
        "% Hipertensos": "pct_highbp",
        "% Fumantes": "pct_smoker",
    }
    labels = list(eixos)
    perfis = resumo[list(eixos.values())].copy()
    perfis.columns = labels
    amplitude = (perfis.max() - perfis.min()).replace(0, 1)
    norm = (perfis - perfis.min()) / amplitude

    fig = go.Figure()
    for i, (_, linha) in enumerate(norm.iterrows()):
        reais = perfis.iloc[i].tolist()  # valores reais p/ exibir no hover
        fig.add_trace(
            go.Scatterpolar(
                r=list(linha) + [linha[labels[0]]],  # fecha o polígono
                theta=labels + [labels[0]],
                fill="toself",
                name=f"Cluster {int(resumo['Cluster'].iloc[i])}",
                customdata=reais + [reais[0]],
                hovertemplate="%{theta}: %{customdata:.2f} (valor real)<extra></extra>",
            )
        )
    fig.update_layout(
        title="Perfil dos Clusters (polígono escalado 0-1; valor real no hover)",
        polar={"radialaxis": {"range": [0, 1]}},
    )
    return fig


def fig_cluster_cotovelo(metricas: pd.DataFrame, k_escolhido=None):
    """Custo (cotovelo) e silhueta por k, destacando o k escolhido."""
    if k_escolhido is None:
        k_escolhido = int(metricas.loc[metricas["silhueta"].idxmax(), "k"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=metricas["k"],
            y=metricas["custo"],
            name="Custo (cotovelo)",
            mode="lines+markers",
            line={"color": COR_DESTAQUE},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=metricas["k"],
            y=metricas["silhueta"],
            name="Silhueta",
            mode="lines+markers",
            line={"color": COR_NORMAL},
        ),
        secondary_y=True,
    )
    fig.add_vline(
        x=k_escolhido,
        line_dash="dash",
        annotation_text=f"k escolhido = {k_escolhido}",
    )
    fig.update_xaxes(title_text="k", dtick=1)
    fig.update_yaxes(title_text="Custo (K-Prototypes)", secondary_y=False)
    fig.update_yaxes(title_text="Silhueta", secondary_y=True)
    fig.update_layout(title="Escolha do k: Cotovelo (custo) e Silhueta")
    return fig


def fig_cluster_gradiente(comparacao: pd.DataFrame, k_final: int):
    """Spread de risco e lift máximo por k (K-Prototypes), com o k escolhido.

    Mostra que o gradiente de risco cresce de k=2 até ~k=4 e então estabiliza,
    justificando k>2 mesmo com a silhueta favorecendo k=2.
    """
    kp = comparacao[comparacao["estrategia"] == "K-Prototypes"].copy()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=kp["k"], y=kp["spread"], name="Spread de risco",
            mode="lines+markers", line={"color": COR_RISCO},
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=kp["k"], y=kp["lift_max"], name="Lift máximo",
            mode="lines+markers", line={"color": COR_DESTAQUE},
        ),
        secondary_y=True,
    )
    fig.add_vline(
        x=k_final, line_dash="dash",
        annotation_text=f"k escolhido = {k_final}",
    )
    fig.update_xaxes(title_text="k", dtick=1)
    fig.update_yaxes(title_text="Spread de risco (max−min prev.)", secondary_y=False)
    fig.update_yaxes(title_text="Lift máximo (x prevalência geral)", secondary_y=True)
    fig.update_layout(title="Gradiente de risco por k (K-Prototypes)")
    return fig


def fig_fatores_risco(fatores: list):
    """Barras horizontais com as principais contribuições SHAP de um paciente.

    `fatores` é a lista retornada por `PredictorDCV.prever()['fatores_principais']`
    (contribuições SHAP em escala de logito; vermelho aumenta o risco,
    verde-água reduz).
    """
    dados = [
        {"rotulo": f"{f['feature']} = {f['valor']:g}", "contribuicao": f["contribuicao"]}
        for f in fatores
    ][::-1]  # maior |contribuição| no topo do gráfico
    fig = go.Figure(
        go.Bar(
            x=[d["contribuicao"] for d in dados],
            y=[d["rotulo"] for d in dados],
            orientation="h",
            marker_color=[
                COR_RISCO if d["contribuicao"] > 0 else COR_NORMAL for d in dados
            ],
            text=[f"{d['contribuicao']:+.2f}" for d in dados],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#999999")
    fig.update_layout(
        title="Fatores que mais influenciaram esta predição (SHAP, escala de logito)",
        xaxis_title="Contribuição para o risco (positivo = aumenta)",
        margin=dict(l=10, r=40, t=50, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Auditoria do modelo (vazamento, balanceamento, threshold) — src/auditoria_modelo.py
# ---------------------------------------------------------------------------


def fig_auditoria_sweep(sweep: pd.DataFrame, threshold=None, threshold_antigo=None):
    """Recall, precisão e F1 ao longo do threshold, com marcos de triagem e 0.5.

    Evidencia que o gap recall × precisão é um trade-off de threshold sobre
    uma base desbalanceada, não um defeito do modelo.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep["threshold"], y=sweep["recall"], name="Recall",
            mode="lines+markers", line={"color": COR_NEUTRA_A},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep["threshold"], y=sweep["precisao"], name="Precisão",
            mode="lines+markers", line={"color": COR_NEUTRA_B},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep["threshold"], y=sweep["f1"], name="F1",
            mode="lines+markers", line={"color": COR_NEUTRA_C, "dash": "dot"},
        )
    )
    if threshold_antigo is not None:
        fig.add_vline(x=threshold_antigo, line_dash="dash", line_color="#666666",
                      annotation_text=f"triagem antiga ({threshold_antigo:.3f})")
    if threshold is not None:
        fig.add_vline(x=threshold, line_dash="dash", line_color=COR_DESTAQUE,
                      annotation_text=f"equilíbrio ({threshold:.3f})")
    fig.add_vline(x=0.5, line_dash="dot", line_color="#999999",
                  annotation_text="0.5")
    fig.update_layout(
        title="Recall × Precisão por threshold (modelo completo)",
        xaxis_title="Threshold de decisão",
        yaxis_title="Métrica",
        yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def _fig_auc_barras(dados: pd.DataFrame, coluna_x: str, titulo: str,
                    prev_base=None, xlabel: str = "Configuração") -> go.Figure:
    """Barras agrupadas ROC-AUC (eixo esq.) e PR-AUC (eixo dir.) em eixos próprios.

    O PR-AUC tem baseline = prevalência (~0.10) e o ROC-AUC baseline = 0.5;
    plotá-los no MESMO eixo faz o PR parecer "pequeno" e esconde diferenças.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=dados[coluna_x], y=dados["roc_auc"], name="ROC-AUC",
            marker_color=COR_NEUTRA_A, text=dados["roc_auc"].round(3),
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=dados[coluna_x], y=dados["pr_auc"], name="PR-AUC",
            marker_color=COR_NEUTRA_B, text=dados["pr_auc"].round(3),
            textposition="outside",
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#666666", secondary_y=False)
    if prev_base is not None:
        fig.add_hline(y=prev_base, line_dash="dot", line_color="#666666",
                      secondary_y=True)
    fig.update_yaxes(title_text="ROC-AUC", secondary_y=False)
    fig.update_yaxes(title_text="PR-AUC", secondary_y=True)
    fig.update_layout(
        title=titulo,
        barmode="group",
        xaxis_title=xlabel,
        xaxis_tickangle=-15,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def fig_auditoria_ablacao(ablacao: pd.DataFrame, prev_base=None):
    """ROC-AUC e PR-AUC por configuração (modelo completo vs. ablações)."""
    dados = ablacao.copy().sort_values("roc_auc", ascending=False)
    return _fig_auc_barras(
        dados, "config", "Ablação: modelo completo vs. sem features suspeitas",
        prev_base=prev_base,
    )


def fig_auditoria_univariada(univ: pd.DataFrame, top: int = 12):
    """AUC discriminante de cada feature isolada, com o limiar de vazamento."""
    dados = univ.head(top).sort_values("auc_discriminante", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=dados["auc_discriminante"], y=dados["feature"], orientation="h",
            marker_color=COR_RISCO,
            text=dados["auc_discriminante"].round(3), textposition="outside",
        )
    )
    fig.add_vline(
        x=0.85, line_dash="dash", line_color="#333333",
        annotation_text="limiar de vazamento (0.85)",
    )
    fig.update_layout(
        title="Poder discriminante isolado por feature (AUC, no teste)",
        xaxis_title="AUC (quanto mais perto de 1, mais 'espelha' o desfecho)",
        yaxis_title="Feature",
        xaxis=dict(range=[0.45, 0.9]),
    )
    return fig


# ---------------------------------------------------------------------------
# Redução de dimensionalidade (PCA + UMAP) — src/reducao_dimensionalidade.py
# ---------------------------------------------------------------------------


def fig_reducao_scree(pca_explicada: pd.DataFrame):
    """Variância explicada (barras) e acumulada (linha) por componente do PCA."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pca_explicada["componente"], y=pca_explicada["var_explicada"],
            name="Variância explicada", marker_color=COR_NORMAL,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pca_explicada["componente"], y=pca_explicada["var_acumulada"],
            name="Acumulada", mode="lines+markers", line={"color": COR_RISCO},
        )
    )
    for pct in (0.80, 0.90, 0.95):
        fig.add_hline(
            y=pct, line_dash="dot", line_color="#999999",
            annotation_text=f"{int(pct * 100)}%",
        )
    fig.update_layout(
        title="PCA — variância explicada por componente",
        xaxis_title="Componente",
        yaxis_title="Variância explicada",
        yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def fig_reducao_projecao(proj: pd.DataFrame, x: str, y: str, color: str, titulo: str):
    """Scatter 2D de uma projeção (PCA ou UMAP) colorida por uma coluna."""
    if color == "HeartDiseaseorAttack":
        mapa = {0: COR_NORMAL, 1: COR_RISCO}
        rotulo = "DCV"
    else:
        mapa = {False: COR_NORMAL, True: COR_RISCO}
        rotulo = "Ruído HDBSCAN"
    return px.scatter(
        proj, x=x, y=y, color=color, title=titulo,
        color_discrete_map=mapa, labels={color: rotulo}, opacity=0.5,
    )


def fig_reducao_comparacao(comparacao: pd.DataFrame, prev_base=None):
    """ROC-AUC e PR-AUC do modelo completo vs. componentes principais."""
    return _fig_auc_barras(
        comparacao, "config",
        "Impacto da redução no modelo (20 features vs. PCA)",
        prev_base=prev_base,
    )


# ---------------------------------------------------------------------------
# SMOTE × SMOTENC — src/smote_smotenc.py
# ---------------------------------------------------------------------------


def fig_smote_integridade(integridade: pd.DataFrame):
    """% de células de features binárias que viraram valor fracionário inválido."""
    dados = integridade.copy()
    dados["pct_invalidas"] = dados["frac_binarias_invalidas"] * 100
    cores = [COR_NEUTRA_B if m == "SMOTE" else COR_NEUTRA_A for m in dados["metodo"]]
    fig = go.Figure(
        go.Bar(
            x=dados["metodo"], y=dados["pct_invalidas"],
            marker_color=cores, text=dados["pct_invalidas"].round(1),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Integridade dos sintéticos (% de células binárias inválidas)",
        xaxis_title="Método",
        yaxis_title="% de valores fracionários (fora de 0/1)",
        yaxis=dict(range=[0, max(dados["pct_invalidas"]) * 1.25]),
    )
    return fig


def fig_smote_comparacao(resultados: pd.DataFrame, prev_base=None):
    """ROC-AUC e PR-AUC por estratégia de balanceamento (no teste)."""
    dados = resultados.copy()
    dados["rotulo"] = dados["estrategia"].replace(
        {"scale_pos_weight (sem oversampling)": "scale_pos_weight"}
    )
    return _fig_auc_barras(
        dados, "rotulo",
        "Métricas por estratégia de balanceamento (teste)",
        prev_base=prev_base,
        xlabel="Estratégia",
    )


# ---------------------------------------------------------------------------
# Explicabilidade global (SHAP) — src/shap_explain_pisi3.py
# ---------------------------------------------------------------------------


def fig_shap_importancia(importancia: pd.DataFrame):
    """Barra horizontal da importância global (média do |valor SHAP|)."""
    dados = importancia.sort_values("shap_media_absoluta", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=dados["shap_media_absoluta"], y=dados["feature"], orientation="h",
            marker_color=COR_RISCO,
            text=dados["shap_media_absoluta"].round(3), textposition="outside",
        )
    )
    fig.update_layout(
        title="Importância global (SHAP — média do |valor SHAP|)",
        xaxis_title="Média |SHAP| (impacto no logito)",
        yaxis_title="Feature",
        height=600,
    )
    return fig


def fig_shap_beeswarm(shap_values, X, features, n_amostra: int = 800, seed: int = 42):
    """Beeswarm SHAP: um ponto por paciente, cor = valor da feature.

    `shap_values` (n×m) e `X` (n×m) já devem estar na ordem de importância
    (`features`), do mais ao menos importante.
    """
    rs = np.random.RandomState(seed)
    shap_values = np.asarray(shap_values, dtype=float)
    X = np.asarray(X, dtype=float)
    if shap_values.shape[0] > n_amostra:
        idx = rs.choice(shap_values.shape[0], n_amostra, replace=False)
        shap_values = shap_values[idx]
        X = X[idx]

    n, m = shap_values.shape
    xs, ys, colors, texts = [], [], [], []
    n_bins = 40
    max_jitter = 0.36

    for j in range(m):
        sv_j = shap_values[:, j]
        x_j = X[:, j]

        p5, p95 = np.percentile(x_j, [5, 95])
        if p95 > p5:
            x_norm = np.clip((x_j - p5) / (p95 - p5), 0.0, 1.0)
        else:
            xmin, xmax = x_j.min(), x_j.max()
            x_norm = (x_j - xmin) / (xmax - xmin + 1e-9)

        counts, edges = np.histogram(sv_j, bins=n_bins)
        bin_idx = np.clip(np.digitize(sv_j, edges[:-1]) - 1, 0, n_bins - 1)
        max_count = max(counts.max(), 1)
        local_spread = (counts[bin_idx] / max_count) * max_jitter
        yj = j + rs.uniform(-1.0, 1.0, size=n) * local_spread

        xs.append(sv_j)
        ys.append(yj)
        colors.append(x_norm)
        texts.extend(
            f"<b>{features[j]}</b><br>"
            f"Valor da feature: {x_j[i]:.2g}<br>"
            f"SHAP: {sv_j[i]:+.4f}"
            for i in range(n)
        )

    fig = go.Figure(
        go.Scattergl(
            x=np.concatenate(xs),
            y=np.concatenate(ys),
            mode="markers",
            marker=dict(
                size=5,
                opacity=0.72,
                color=np.concatenate(colors),
                colorscale="RdBu_r",
                cmin=0.0,
                cmax=1.0,
                colorbar=dict(
                    title="Valor da<br>feature",
                    tickvals=[0, 1],
                    ticktext=["Baixo", "Alto"],
                ),
            ),
            text=texts,
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#666666", line_dash="dash")
    fig.update_layout(
        title="Beeswarm SHAP (cada ponto = um paciente; cor = valor da feature)",
        xaxis_title="Valor SHAP (impacto no logito)",
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(m)),
            ticktext=list(features),
            autorange="reversed",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.06)",
        ),
        height=max(550, m * 30),
        margin=dict(l=140, r=40, t=60, b=50),
    )
    return fig


def fig_shap_force(
    base_value: float,
    fatores: list[dict],
    probabilidade: float | None = None,
    max_rotulos: int = 6,
):
    """Force plot SHAP individual em escala de logito."""
    soma_shap = sum(f["contribuicao"] for f in fatores)
    fx = base_value + soma_shap

    pos = sorted(
        [f for f in fatores if f["contribuicao"] > 0],
        key=lambda f: f["contribuicao"],
        reverse=True,
    )
    neg = sorted(
        [f for f in fatores if f["contribuicao"] < 0],
        key=lambda f: abs(f["contribuicao"]),
        reverse=True,
    )

    fig = go.Figure()
    cursor_esq = fx
    for i, f in enumerate(pos):
        val = f["contribuicao"]
        inicio = cursor_esq - val
        rotulo = f"{f['feature']}={f['valor']:g}" if i < max_rotulos // 2 else ""
        fig.add_trace(go.Bar(
            y=["Predição"], x=[val], base=[inicio], orientation="h",
            marker=dict(color="#E74C3C", line=dict(color="white", width=1)),
            text=[rotulo], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white", size=11),
            hovertemplate=f"<b>{f['feature']} = {f['valor']:g}</b><br>Impacto SHAP: {val:+.4f} (aumenta risco)<extra></extra>",
            showlegend=False,
        ))
        cursor_esq = inicio

    cursor_dir = fx
    for i, f in enumerate(neg):
        val = abs(f["contribuicao"])
        rotulo = f"{f['feature']}={f['valor']:g}" if i < max_rotulos // 2 else ""
        fig.add_trace(go.Bar(
            y=["Predição"], x=[val], base=[cursor_dir], orientation="h",
            marker=dict(color="#2E86C1", line=dict(color="white", width=1)),
            text=[rotulo], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white", size=11),
            hovertemplate=f"<b>{f['feature']} = {f['valor']:g}</b><br>Impacto SHAP: {-val:+.4f} (reduz risco)<extra></extra>",
            showlegend=False,
        ))
        cursor_dir += val

    fig.add_vline(
        x=base_value, line_width=1.5, line_dash="dot", line_color="#7F8C8D",
        annotation_text=f"base value = {base_value:.2f}",
        annotation_position="bottom",
        annotation_font=dict(color="#555555", size=11),
    )
    texto_fx = (
        f"f(x) = {fx:.2f} (prob: {probabilidade:.1%})"
        if probabilidade is not None else f"f(x) = {fx:.2f}"
    )
    fig.add_vline(
        x=fx, line_width=2.5, line_color="#1B2631",
        annotation_text=texto_fx, annotation_position="top",
        annotation_font=dict(color="#1B2631", size=12),
    )
    fig.update_layout(
        title="Force Plot SHAP — Decomposição da Predição Individual (logito)",
        xaxis_title="Valor em logito (vermelho = empurra risco ↑ | azul = empurra risco ↓)",
        yaxis=dict(visible=False), barmode="overlay", height=230,
        margin=dict(l=30, r=30, t=70, b=60), plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Curvas do modelo (ROC / PR / calibração) — saídas de src/train_model.py
# (artefato data/modelo/curvas_teste.npz: y_test, prob_raw, prob_cal)
# ---------------------------------------------------------------------------


def fig_curva_roc(y_true, prob):
    """Curva ROC do modelo no teste, com AUC e linha de referência aleatória."""
    fpr, tpr, _ = roc_curve(y_true, prob)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"ROC (AUC = {roc_auc:.3f})", line={"color": COR_RISCO},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Aleatório (AUC = 0.5)", line={"dash": "dash", "color": "#666666"},
        )
    )
    fig.update_layout(
        title="Curva ROC (teste)",
        xaxis_title="Taxa de falsos positivos (FPR)",
        yaxis_title="Taxa de verdadeiros positivos (Recall)",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def fig_curva_pr(y_true, prob, prev_base=None):
    """Curva Precisão-Recall, com AP e linha de baseline (prevalência)."""
    precision, recall, _ = precision_recall_curve(y_true, prob)
    ap = average_precision_score(y_true, prob)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall, y=precision, mode="lines",
            name=f"PR (AP = {ap:.3f})", line={"color": COR_RISCO},
        )
    )
    if prev_base is not None:
        fig.add_hline(
            y=prev_base, line_dash="dash", line_color="#666666",
            annotation_text=f"baseline (prevalência = {prev_base:.3f})",
        )
    fig.update_layout(
        title="Curva Precisão-Recall (teste)",
        xaxis_title="Recall",
        yaxis_title="Precisão",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def _reliability(y_true, prob, n_bins=10):
    """Agrega em bins de probabilidade: (previsto médio, observado, contagem)."""
    y = np.asarray(y_true).astype(float)
    p = np.asarray(prob, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, edges, right=True), 1, n_bins)
    prev_media, obs_media, contagens = [], [], []
    for b in range(1, n_bins + 1):
        mask = ids == b
        if mask.sum() == 0:
            continue
        prev_media.append(float(p[mask].mean()))
        obs_media.append(float(y[mask].mean()))
        contagens.append(int(mask.sum()))
    return prev_media, obs_media, contagens


def fig_calibracao(y_true, prob, n_bins: int = 10):
    """Reliability diagram: probabilidade média prevista × fração observada.

    Confirma visualmente o efeito da recalibração isotônica (a diagonal é a
    calibração perfeita).
    """
    prev_media, obs_media, contagens = _reliability(y_true, prob, n_bins)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=prev_media, y=obs_media, mode="lines+markers",
            name="Observado", line={"color": COR_RISCO},
            customdata=contagens,
            hovertemplate="previsto %{x:.3f} | observado %{y:.3f} (n=%{customdata})<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Calibração perfeita", line={"dash": "dash", "color": "#666666"},
        )
    )
    fig.update_layout(
        title="Calibração (reliability diagram, teste)",
        xaxis_title="Probabilidade média prevista",
        yaxis_title="Fração observada de casos",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# TODO(remover em breve): gráfico comparativo "antes × depois" da recalibração.
def fig_calibracao_comparacao(y_true, prob_raw, prob_cal, n_bins: int = 10):
    """Reliability diagram: probabilidade bruta vs. recalibrada, sobrepostas.

    A linha "antes" (inflada pelo scale_pos_weight) desvia da diagonal; a
    "depois" se aproxima dela — evidência visual da recalibração isotônica.
    """
    fig = go.Figure()
    for nome, prob, cor in (
        ("Antes (scale_pos_weight)", prob_raw, COR_NEUTRA_A),
        ("Após recalibração", prob_cal, COR_RISCO),
    ):
        prev_media, obs_media, contagens = _reliability(y_true, prob, n_bins)
        fig.add_trace(
            go.Scatter(
                x=prev_media, y=obs_media, mode="lines+markers",
                name=nome, line={"color": cor}, customdata=contagens,
                hovertemplate="previsto %{x:.3f} | observado %{y:.3f} (n=%{customdata})<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Calibração perfeita", line={"dash": "dash", "color": "#666666"},
        )
    )
    fig.update_layout(
        title="Calibração — antes × depois da recalibração isotônica",
        xaxis_title="Probabilidade média prevista",
        yaxis_title="Fração observada de casos",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig

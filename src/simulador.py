"""Aba Simulador de Risco do dashboard (Plotly Dash): predição individual de DCV.

Concentra o formulário interativo e os callbacks que acionam o modelo
supervisionado (artefato `data/modelo/dcv_modelo.pkl`, produzido por
`src/train_model.py` e consumido por `src/predictor.py`), mantendo o
`app.py` responsável apenas pelo layout geral.

A interface replica a aba Streamlit original: um dropdown de perfil que
predefine o formulário, toggles binários e sliders, e um botão que roda o
modelo em tempo real sobre o perfil montado.
"""

import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, State

from src.dashboard_comps import fig_fatores_risco, fig_shap_force
from src.predictor import PacienteInvalido, PredictorDCV

# Perfis de exemplo (mesmos valores usados nos smoke tests do modelo)
PERFIS = {
    "Perfil neutro": {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 27.0,
        "Smoker": 0, "Stroke": 0, "PhysActivity": 1, "Fruits": 1,
        "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
        "NoDocbcCost": 0, "GenHlth": 3, "MentHlth": 0, "PhysHlth": 0,
        "DiffWalk": 0, "Sex": 1, "Age": 7, "Education": 4, "Income": 6,
    },
    "Perfil de alto risco": {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 32.0,
        "Smoker": 1, "Stroke": 1, "PhysActivity": 0, "Fruits": 0,
        "Veggies": 0, "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
        "NoDocbcCost": 0, "GenHlth": 5, "MentHlth": 5, "PhysHlth": 15,
        "DiffWalk": 1, "Sex": 1, "Age": 11, "Education": 3, "Income": 2,
    },
    "Perfil de baixo risco": {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 23.0,
        "Smoker": 0, "Stroke": 0, "PhysActivity": 1, "Fruits": 1,
        "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
        "NoDocbcCost": 0, "GenHlth": 1, "MentHlth": 0, "PhysHlth": 0,
        "DiffWalk": 0, "Sex": 1, "Age": 3, "Education": 6, "Income": 8,
    },
}

# Mapeamento controlador -> feature do contrato (toggles binários).
_SWITCHES = [
    ("highbp", "HighBP"),
    ("highchol", "HighChol"),
    ("cholcheck", "CholCheck"),
    ("stroke", "Stroke"),
    ("diffwalk", "DiffWalk"),
    ("smoker", "Smoker"),
    ("hvyalcohol", "HvyAlcoholConsump"),
    ("physactivity", "PhysActivity"),
    ("fruits", "Fruits"),
    ("veggies", "Veggies"),
    ("anyhealthcare", "AnyHealthcare"),
    ("nodocbccost", "NoDocbcCost"),
    ("sexo", "Sex"),
]

# Mapeamento controlador -> feature do contrato (sliders).
_SLIDERS = [
    ("bmi", "BMI"),
    ("genhlth", "GenHlth"),
    ("physhlth", "PhysHlth"),
    ("menthlth", "MentHlth"),
    ("idade", "Age"),
    ("educacao", "Education"),
    ("renda", "Income"),
]


def _sid(nome: str) -> str:
    """ID canônico de um controlador do formulário."""
    return f"sim-{nome}"


_SWITCH_IDS = [_sid(n) for n, _ in _SWITCHES]
_SWITCH_FEAT = [f for _, f in _SWITCHES]
_SLIDER_IDS = [_sid(n) for n, _ in _SLIDERS]
_SLIDER_FEAT = [f for _, f in _SLIDERS]

# (id, label, valor_inicial do perfil padrão)
_TOGGLES = {
    "highbp": ("Pressão alta diagnosticada", False),
    "highchol": ("Colesterol alto diagnosticado", False),
    "cholcheck": ("Colesterol checado (últimos 5 anos)", True),
    "stroke": ("Já teve AVC/derrame", False),
    "diffwalk": ("Dificuldade para caminhar/subir degraus", False),
    "smoker": ("Fumou 100+ cigarros na vida", False),
    "hvyalcohol": ("Consumo pesado de álcool", False),
    "physactivity": ("Atividade física nos últimos 30 dias", True),
    "fruits": ("Consome frutas todos os dias", True),
    "veggies": ("Consome vegetais todos os dias", True),
    "anyhealthcare": ("Possui plano/acesso à saúde", True),
    "nodocbccost": ("Deixou de consultar por custo (12 meses)", False),
    "sexo": ("Sexo masculino", False),
}

_PRED = None


def _carregar_predictor():
    global _PRED
    if _PRED is None:
        try:
            _PRED = PredictorDCV.carregar()
        except FileNotFoundError:
            _PRED = None
    return _PRED


def _switch(nome: str) -> dbc.Switch:
    label, inicial = _TOGGLES[nome]
    return dbc.Switch(
        id=_sid(nome),
        label=label,
        value=inicial,
        className="mb-2",
    )


def _slider(nome: str, minimo, maximo, passo, valor, marca_especial=None):
    marcas = {i: str(i) for i in range(minimo, maximo + 1)} if marca_especial else None
    return html.Div(
        [
            dbc.Label(_TOGGLES_SLIDER_LABEL.get(nome, nome)),
            dcc.Slider(
                id=_sid(nome),
                min=minimo,
                max=maximo,
                step=passo,
                value=valor,
                marks=marcas,
                tooltip={"placement": "bottom"},
            ),
        ],
        className="mb-2",
    )


_TOGGLES_SLIDER_LABEL = {
    "bmi": "IMC",
    "genhlth": "Saúde geral percebida (1=excelente a 5=péssima)",
    "physhlth": "Dias com saúde física ruim (últimos 30)",
    "menthlth": "Dias com saúde mental ruim (últimos 30)",
    "idade": "Faixa de idade (1=18-24 a 13=80+)",
    "educacao": "Escolaridade (1=sem estudo a 6=superior+)",
    "renda": "Renda (1=menor a 8=maior, escala BRFSS)",
}


def render_simulador_layout():
    """Retorna a lista de componentes da aba Simulador (sem callbacks)."""
    pred = _carregar_predictor()
    if pred is None:
        return [
            dbc.Alert(
                "Modelo não encontrado em `data/modelo/dcv_modelo.pkl`. "
                "Execute primeiro o script `src/train_model.py` para gerar o "
                "artefato desta aba.",
                color="info",
            )
        ]

    dropdown = dbc.Row(
        [
            dbc.Col(
                dcc.Dropdown(
                    id="sim-perfil",
                    options=[{"label": k, "value": k} for k in PERFIS],
                    value="Perfil neutro",
                    clearable=False,
                ),
                width=6,
            )
        ],
        className="mb-3",
    )

    col_clinicos = dbc.Col(
        [
            html.H6("Condições clínicas"),
            _switch("highbp"),
            _switch("highchol"),
            _switch("cholcheck"),
            _switch("stroke"),
            _switch("diffwalk"),
            _slider("bmi", 12, 60, 0.1, 27.0),
            _slider("genhlth", 1, 5, 1, 3),
            _slider("physhlth", 0, 30, 1, 0),
            _slider("menthlth", 0, 30, 1, 0),
        ]
    )

    col_habitos = dbc.Col(
        [
            html.H6("Hábitos e acesso à saúde"),
            _switch("smoker"),
            _switch("hvyalcohol"),
            _switch("physactivity"),
            _switch("fruits"),
            _switch("veggies"),
            _switch("anyhealthcare"),
            _switch("nodocbccost"),
        ]
    )

    col_socio = dbc.Col(
        [
            html.H6("Perfil sociodemográfico"),
            _switch("sexo"),
            _slider("idade", 1, 13, 1, 7),
            _slider("educacao", 1, 6, 1, 4),
            _slider("renda", 1, 8, 1, 6),
        ]
    )

    form = dbc.Row([col_clinicos, col_habitos, col_socio], className="mb-3")

    botao = dbc.Button(
        "Predizer risco",
        id="sim-predizer",
        color="primary",
        n_clicks=0,
        className="mb-3",
    )

    resultado = html.Div(
        dbc.Alert(
            "Ajuste os campos e clique em **Predizer risco** para rodar o "
            "modelo neste perfil.",
            color="info",
        ),
        id="sim-resultado",
    )

    met = pred.metricas_teste
    disclaimer = dbc.Alert(
        [
            html.Strong("⚠️ Ferramenta de triagem educacional, não um diagnóstico."),
            " O modelo foi treinado no BRFSS 2015 (inquérito transversal e "
            "autorrelatado) e estima a probabilidade de o perfil corresponder a "
            "alguém com doença cardiovascular. Como a base é desbalanceada "
            "(~10% de casos) e o modelo usa peso de classe, o valor bruto serve "
            "mais para ordenar perfis do que como frequência real. Referência de "
            "qualidade (hold-out de 20%): recall "
            f"{met['recall']:.1%} | precisão {met['precisao']:.1%} | "
            f"PR-AUC {met['pr_auc']:.3f}.",
        ],
        color="secondary",
    )

    return [
        html.H4("Simulador de Risco — Predição Individual de DCV"),
        dropdown,
        html.P(
            "Ajuste os campos do paciente e clique em **Predizer risco** para "
            "executar o modelo XGBoost em tempo real sobre este perfil.",
            className="text-muted",
        ),
        form,
        botao,
        resultado,
        disclaimer,
    ]


def register_simulador_callbacks(app):
    """Registra os callbacks do simulador no objeto Dash `app`."""

    @app.callback(
        [Output(sid, "value") for sid in _SWITCH_IDS + _SLIDER_IDS],
        Input("sim-perfil", "value"),
    )
    def _preencher_perfil(perfil):
        p = PERFIS[perfil]
        valores = [bool(p[f]) for f in _SWITCH_FEAT]
        valores += [p[f] for f in _SLIDER_FEAT]
        return valores

    @app.callback(
        Output("sim-resultado", "children"),
        Input("sim-predizer", "n_clicks"),
        [State(sid, "value") for sid in _SWITCH_IDS + _SLIDER_IDS],
        prevent_initial_call=True,
    )
    def _predizer(n_clicks, *vals):
        switches = vals[: len(_SWITCH_IDS)]
        sliders = vals[len(_SWITCH_IDS):]

        paciente = {f: int(v) for f, v in zip(_SWITCH_FEAT, switches)}
        for f, v in zip(_SLIDER_FEAT, sliders):
            paciente[f] = float(v) if f == "BMI" else int(v)

        pred = _carregar_predictor()
        if pred is None:
            return dbc.Alert(
                "Modelo não encontrado em `data/modelo/dcv_modelo.pkl`.",
                color="danger",
            )

        try:
            resultado = pred.prever(paciente)
        except PacienteInvalido as erro:
            return dbc.Alert(f"Erro de contrato: {erro}", color="danger")

        prob = resultado["probabilidade"]
        classe = resultado["classificacao"]
        emoji = {"alto": "🔴", "moderado": "🟠", "baixo": "🟢"}[classe]

        card_metricas = dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Probabilidade estimada", className="text-muted"),
                                html.H3(f"{prob:.1%}"),
                            ]
                        ),
                        className="mb-2",
                    ),
                    width=4,
                ),
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Classificação", className="text-muted"),
                                html.H3(f"{emoji} Risco {classe}"),
                            ]
                        ),
                        className="mb-2",
                    ),
                    width=8,
                ),
            ],
            className="mb-3",
        )

        barra = dbc.Progress(
            value=min(prob * 100, 100.0),
            label=f"{prob:.1%}",
            color={"alto": "danger", "moderado": "warning", "baixo": "success"}[classe],
        )

        caption = html.P(
            f"Threshold de triagem: {pred.threshold:.2f} "
            f"(risco 'alto' a partir de {pred.threshold:.0%}; 'moderado' entre "
            f"{pred.threshold / 2:.0%} e {pred.threshold:.0%}).",
            className="text-muted",
        )

        figura_force = dcc.Graph(
            figure=fig_shap_force(
                base_value=resultado["base_value"],
                fatores=resultado["fatores_todos"],
                probabilidade=prob,
            ),
            config={"displayModeBar": False},
        )

        figura = dcc.Graph(
            figure=fig_fatores_risco(resultado["fatores_principais"]),
            config={"displayModeBar": False},
        )

        return [card_metricas, barra, caption, html.Hr(), figura_force, figura]


def register(app):
    """Atalho de registro usado por app.py."""
    register_simulador_callbacks(app)

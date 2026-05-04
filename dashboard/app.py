"""
Dashboard em tempo real para monitoramento de detecção de fraudes.

Execute com: streamlit run dashboard/app.py
"""

import sys
import os
import json
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timedelta

# Adicionar raiz do projeto ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import simular_transacao_tempo_real, carregar_ou_gerar_dados
from src.feature_engineering import preparar_features_modelo
from src.model import carregar_modelo


# ============================================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================================
st.set_page_config(
    page_title="🛡️ Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .fraud-alert {
        background-color: #ff4444;
        color: white;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }
    .normal-transaction {
        background-color: #00C851;
        color: white;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

@st.cache_resource
def carregar_modelo_cache():
    """Carrega o modelo uma vez e mantém em cache."""
    try:
        modelo, label_encoders, scaler, feature_names, metricas = carregar_modelo("models/")
        return modelo, label_encoders, scaler, feature_names, metricas
    except FileNotFoundError:
        return None, None, None, None, None


@st.cache_data
def carregar_dados_historicos():
    """Carrega dados históricos de transações."""
    try:
        df = pd.read_csv("data/transacoes.csv", parse_dates=["timestamp"])
        return df
    except FileNotFoundError:
        return None


def classificar_transacao(transacao: dict, modelo, label_encoders, scaler) -> dict:
    """Classifica uma transação usando o modelo."""
    df = pd.DataFrame([transacao])

    X, _, _, _, _ = preparar_features_modelo(
        df, label_encoders=label_encoders, scaler=scaler, fit=False
    )

    prob = modelo.predict_proba(X)[0][1]
    pred = int(prob >= 0.5)

    if prob < 0.2:
        nivel = "🟢 Baixo"
    elif prob < 0.5:
        nivel = "🟡 Médio"
    elif prob < 0.8:
        nivel = "🟠 Alto"
    else:
        nivel = "🔴 Crítico"

    return {
        "fraude": pred,
        "probabilidade": prob,
        "nivel_risco": nivel
    }


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🛡️ Fraud Detection")
st.sidebar.markdown("---")

pagina = st.sidebar.radio(
    "Navegação",
    ["📊 Visão Geral", "🔍 Monitor Tempo Real", "📈 Performance do Modelo", "🔬 Análise Exploratória"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Modelo:** XGBoost + Feature Engineering")
st.sidebar.markdown("**Dataset:** 50k transações sintéticas")
st.sidebar.markdown("**Taxa fraude:** ~2%")


# ============================================================
# CARREGAR RECURSOS
# ============================================================
modelo, label_encoders, scaler, feature_names, metricas = carregar_modelo_cache()
df_historico = carregar_dados_historicos()

if modelo is None:
    st.error("⚠️ Modelo não encontrado! Execute `python train.py` primeiro.")
    st.stop()


# ============================================================
# PÁGINA: VISÃO GERAL
# ============================================================
if pagina == "📊 Visão Geral":
    st.title("📊 Visão Geral - Detecção de Fraudes")
    st.markdown("---")

    # KPIs principais
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Total Transações",
            f"{metricas.get('total_amostras', 0):,}",
            help="Total de transações no conjunto de teste"
        )
    with col2:
        st.metric(
            "Fraudes Detectadas",
            f"{metricas.get('total_fraudes_detectadas', 0):,}",
            help="Transações classificadas como fraude"
        )
    with col3:
        st.metric(
            "AUC-ROC",
            f"{metricas.get('auc_roc', 0):.4f}",
            help="Área sob a curva ROC"
        )
    with col4:
        st.metric(
            "Precision",
            f"{metricas.get('precision_fraude', 0):.2%}",
            help="% de alertas que são fraudes reais"
        )
    with col5:
        st.metric(
            "Recall",
            f"{metricas.get('recall_fraude', 0):.2%}",
            help="% de fraudes reais detectadas"
        )

    st.markdown("---")

    # Gráficos da visão geral
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Matriz de Confusão")
        cm = metricas.get("confusion_matrix", {})
        if cm:
            fig_cm = go.Figure(data=go.Heatmap(
                z=[[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                x=["Predito Normal", "Predito Fraude"],
                y=["Real Normal", "Real Fraude"],
                text=[[f"TN\n{cm['tn']:,}", f"FP\n{cm['fp']:,}"],
                       [f"FN\n{cm['fn']:,}", f"TP\n{cm['tp']:,}"]],
                texttemplate="%{text}",
                colorscale="RdYlGn_r",
                showscale=False
            ))
            fig_cm.update_layout(height=350, margin=dict(t=30, b=30))
            st.plotly_chart(fig_cm, use_container_width=True)

    with col_right:
        st.subheader("Comparação de Modelos")
        if "comparacao_modelos" in metricas:
            comp = metricas["comparacao_modelos"]
            df_comp = pd.DataFrame(comp).T
            df_comp.index.name = "Modelo"

            fig_comp = go.Figure()
            for metrica in ["auc_roc", "f1_fraude", "precision_fraude", "recall_fraude"]:
                fig_comp.add_trace(go.Bar(
                    name=metrica.replace("_", " ").title(),
                    x=list(df_comp.index),
                    y=df_comp[metrica].values
                ))
            fig_comp.update_layout(
                barmode="group", height=350,
                margin=dict(t=30, b=30),
                legend=dict(orientation="h", y=-0.2)
            )
            st.plotly_chart(fig_comp, use_container_width=True)

    # Feature Importance
    if "feature_importance" in metricas:
        st.subheader("🎯 Top 15 Features Mais Importantes")
        fi = metricas["feature_importance"]
        fi_sorted = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]

        fig_fi = go.Figure(go.Bar(
            x=[v for _, v in fi_sorted],
            y=[k for k, _ in fi_sorted],
            orientation="h",
            marker_color="steelblue"
        ))
        fig_fi.update_layout(height=450, margin=dict(l=200, t=30, b=30), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fi, use_container_width=True)

    # Indicadores de negócio
    st.markdown("---")
    st.subheader("💰 Impacto Financeiro Estimado")

    col_a, col_b, col_c = st.columns(3)
    if df_historico is not None:
        valor_medio_fraude = df_historico[df_historico["fraude"] == 1]["valor"].mean()
        total_fraudes_real = df_historico["fraude"].sum()
        recall = metricas.get("recall_fraude", 0)
        precision = metricas.get("precision_fraude", 0)

        with col_a:
            valor_salvo = valor_medio_fraude * total_fraudes_real * recall
            st.metric("Valor Protegido (estimado)", f"R$ {valor_salvo:,.0f}")
        with col_b:
            custo_fp = metricas.get("confusion_matrix", {}).get("fp", 0) * 50  # Custo de revisão manual
            st.metric("Custo Falsos Positivos", f"R$ {custo_fp:,.0f}", help="Custo estimado de revisão manual por FP")
        with col_c:
            custo_fn = metricas.get("confusion_matrix", {}).get("fn", 0) * valor_medio_fraude
            st.metric("Perda por Fraudes Não Detectadas", f"R$ {custo_fn:,.0f}", delta=f"-{metricas.get('taxa_falso_negativo', 0):.1%}")


# ============================================================
# PÁGINA: MONITOR TEMPO REAL
# ============================================================
elif pagina == "🔍 Monitor Tempo Real":
    st.title("🔍 Monitor de Transações em Tempo Real")
    st.markdown("---")

    # Controles
    col_ctrl1, col_ctrl2 = st.columns([1, 3])
    with col_ctrl1:
        velocidade = st.slider("Velocidade (segundos)", 1, 5, 2)
        n_transacoes = st.number_input("Transações por lote", 1, 20, 5)

    # Estado da sessão
    if "transacoes_monitoradas" not in st.session_state:
        st.session_state.transacoes_monitoradas = []
        st.session_state.alertas = []
        st.session_state.total_processadas = 0
        st.session_state.total_fraudes = 0

    # Botão para simular
    if st.button("🚀 Simular Lote de Transações", type="primary"):
        for _ in range(n_transacoes):
            transacao = simular_transacao_tempo_real()
            resultado = classificar_transacao(transacao, modelo, label_encoders, scaler)

            transacao["probabilidade_fraude"] = resultado["probabilidade"]
            transacao["nivel_risco"] = resultado["nivel_risco"]
            transacao["fraude_detectada"] = resultado["fraude"]

            st.session_state.transacoes_monitoradas.append(transacao)
            st.session_state.total_processadas += 1

            if resultado["fraude"]:
                st.session_state.total_fraudes += 1
                st.session_state.alertas.append(transacao)

    # Dashboard em tempo real
    st.markdown("---")
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)

    with col_m1:
        st.metric("Processadas", st.session_state.total_processadas)
    with col_m2:
        st.metric("Alertas de Fraude", st.session_state.total_fraudes)
    with col_m3:
        taxa = st.session_state.total_fraudes / max(st.session_state.total_processadas, 1)
        st.metric("Taxa de Fraude", f"{taxa:.2%}")
    with col_m4:
        if st.session_state.transacoes_monitoradas:
            valor_total = sum(t["valor"] for t in st.session_state.transacoes_monitoradas)
            st.metric("Volume Total", f"R$ {valor_total:,.0f}")

    # Últimas transações
    if st.session_state.transacoes_monitoradas:
        st.subheader("📋 Últimas Transações")

        ultimas = st.session_state.transacoes_monitoradas[-20:][::-1]
        df_ultimas = pd.DataFrame(ultimas)

        # Colorir por risco
        def color_risco(val):
            if "Crítico" in str(val):
                return "background-color: #ff4444; color: white"
            elif "Alto" in str(val):
                return "background-color: #ff8800; color: white"
            elif "Médio" in str(val):
                return "background-color: #ffbb33; color: black"
            return "background-color: #00C851; color: white"

        colunas_exibir = ["transaction_id", "timestamp", "valor", "categoria",
                          "cidade", "nivel_risco", "probabilidade_fraude"]
        colunas_disponiveis = [c for c in colunas_exibir if c in df_ultimas.columns]

        st.dataframe(
            df_ultimas[colunas_disponiveis].style.applymap(
                color_risco, subset=["nivel_risco"] if "nivel_risco" in colunas_disponiveis else []
            ),
            use_container_width=True,
            height=400
        )

    # Alertas
    if st.session_state.alertas:
        st.subheader("🚨 Alertas de Fraude")
        for alerta in st.session_state.alertas[-5:][::-1]:
            st.markdown(f"""
            <div class="fraud-alert">
                <strong>⚠️ FRAUDE DETECTADA</strong> | ID: {alerta['transaction_id']} |
                Valor: R$ {alerta['valor']:.2f} | Categoria: {alerta['categoria']} |
                Risco: {alerta['nivel_risco']} | Prob: {alerta['probabilidade_fraude']:.1%}
            </div>
            """, unsafe_allow_html=True)

    # Distribuição de risco em tempo real
    if st.session_state.transacoes_monitoradas:
        st.subheader("📊 Distribuição de Probabilidade de Fraude")
        probs = [t["probabilidade_fraude"] for t in st.session_state.transacoes_monitoradas]

        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(x=probs, nbinsx=50, marker_color="steelblue"))
        fig_dist.add_vline(x=0.5, line_dash="dash", line_color="red",
                          annotation_text="Threshold (0.5)")
        fig_dist.update_layout(
            xaxis_title="Probabilidade de Fraude",
            yaxis_title="Contagem",
            height=300
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    # Botão reset
    if st.button("🔄 Limpar Monitor"):
        st.session_state.transacoes_monitoradas = []
        st.session_state.alertas = []
        st.session_state.total_processadas = 0
        st.session_state.total_fraudes = 0
        st.rerun()


# ============================================================
# PÁGINA: PERFORMANCE DO MODELO
# ============================================================
elif pagina == "📈 Performance do Modelo":
    st.title("📈 Performance do Modelo")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Métricas Detalhadas")
        metricas_display = {
            "AUC-ROC": f"{metricas.get('auc_roc', 0):.4f}",
            "PR-AUC": f"{metricas.get('pr_auc', 0):.4f}",
            "F1-Score (Fraude)": f"{metricas.get('f1_fraude', 0):.4f}",
            "Precision (Fraude)": f"{metricas.get('precision_fraude', 0):.4f}",
            "Recall (Fraude)": f"{metricas.get('recall_fraude', 0):.4f}",
            "Average Precision": f"{metricas.get('average_precision', 0):.4f}",
            "Taxa Falso Positivo": f"{metricas.get('taxa_falso_positivo', 0):.4f}",
            "Taxa Falso Negativo": f"{metricas.get('taxa_falso_negativo', 0):.4f}",
        }
        st.table(pd.DataFrame(metricas_display.items(), columns=["Métrica", "Valor"]))

    with col2:
        st.subheader("Análise de Trade-offs")

        # Gráfico de trade-off Precision vs Recall
        precisions = []
        recalls = []
        thresholds_list = np.arange(0.1, 1.0, 0.05)

        if df_historico is not None:
            X_all, y_all, _, _, _ = preparar_features_modelo(
                df_historico, label_encoders=label_encoders, scaler=scaler, fit=False
            )
            y_prob_all = modelo.predict_proba(X_all)[:, 1]

            for t in thresholds_list:
                y_pred_t = (y_prob_all >= t).astype(int)
                if y_pred_t.sum() > 0:
                    from sklearn.metrics import precision_score, recall_score
                    precisions.append(precision_score(y_all, y_pred_t, zero_division=0))
                    recalls.append(recall_score(y_all, y_pred_t, zero_division=0))
                else:
                    precisions.append(0)
                    recalls.append(0)

            fig_tradeoff = go.Figure()
            fig_tradeoff.add_trace(go.Scatter(
                x=thresholds_list, y=precisions, name="Precision", mode="lines+markers"
            ))
            fig_tradeoff.add_trace(go.Scatter(
                x=thresholds_list, y=recalls, name="Recall", mode="lines+markers"
            ))
            fig_tradeoff.add_vline(x=0.5, line_dash="dash", line_color="gray")
            fig_tradeoff.update_layout(
                xaxis_title="Threshold",
                yaxis_title="Score",
                height=350,
                legend=dict(orientation="h", y=-0.2)
            )
            st.plotly_chart(fig_tradeoff, use_container_width=True)

    # Comparação detalhada de modelos
    st.markdown("---")
    st.subheader("Comparação Detalhada de Modelos")

    if "comparacao_modelos" in metricas:
        df_comp = pd.DataFrame(metricas["comparacao_modelos"]).T
        df_comp.columns = ["AUC-ROC", "F1-Score", "Precision", "Recall"]
        df_comp = df_comp.round(4)

        # Highlight melhor valor por coluna
        st.dataframe(
            df_comp.style.highlight_max(axis=0, color="lightgreen"),
            use_container_width=True
        )

        # Radar chart
        st.subheader("Radar de Performance")
        fig_radar = go.Figure()

        for nome_modelo in df_comp.index:
            fig_radar.add_trace(go.Scatterpolar(
                r=df_comp.loc[nome_modelo].values.tolist() + [df_comp.loc[nome_modelo].values[0]],
                theta=list(df_comp.columns) + [df_comp.columns[0]],
                fill="toself",
                name=nome_modelo
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            height=450
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # Informações do modelo
    st.markdown("---")
    st.subheader("ℹ️ Informações do Modelo")
    col_info1, col_info2 = st.columns(2)

    with col_info1:
        st.markdown(f"""
        - **Modelo:** {metricas.get('nome_modelo', 'N/A')}
        - **Data de Treinamento:** {metricas.get('data_treinamento', 'N/A')}
        - **Features:** {len(feature_names)} variáveis
        """)

    with col_info2:
        st.markdown(f"""
        - **Amostras de Teste:** {metricas.get('total_amostras', 0):,}
        - **Fraudes Reais (teste):** {metricas.get('total_fraudes_reais', 0):,}
        - **Threshold:** 0.50
        """)


# ============================================================
# PÁGINA: ANÁLISE EXPLORATÓRIA
# ============================================================
elif pagina == "🔬 Análise Exploratória":
    st.title("🔬 Análise Exploratória dos Dados")
    st.markdown("---")

    if df_historico is None:
        st.error("Dados não encontrados. Execute `python train.py` primeiro.")
        st.stop()

    # Distribuição de classes
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribuição de Classes")
        contagem = df_historico["fraude"].value_counts()
        fig_classes = px.pie(
            values=contagem.values,
            names=["Normal", "Fraude"],
            color_discrete_sequence=["#00C851", "#ff4444"],
            hole=0.4
        )
        fig_classes.update_layout(height=300)
        st.plotly_chart(fig_classes, use_container_width=True)

    with col2:
        st.subheader("Distribuição de Valores")
        fig_valor = go.Figure()
        fig_valor.add_trace(go.Histogram(
            x=df_historico[df_historico["fraude"] == 0]["valor"],
            name="Normal", opacity=0.7, marker_color="#00C851"
        ))
        fig_valor.add_trace(go.Histogram(
            x=df_historico[df_historico["fraude"] == 1]["valor"],
            name="Fraude", opacity=0.7, marker_color="#ff4444"
        ))
        fig_valor.update_layout(
            barmode="overlay", height=300,
            xaxis_title="Valor (R$)", yaxis_title="Contagem"
        )
        st.plotly_chart(fig_valor, use_container_width=True)

    st.markdown("---")

    # Análise por hora
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Fraudes por Hora do Dia")
        fraudes_hora = df_historico[df_historico["fraude"] == 1].groupby("hora").size().reset_index(name="contagem")
        fig_hora = px.bar(fraudes_hora, x="hora", y="contagem",
                         color_discrete_sequence=["#ff4444"])
        fig_hora.update_layout(height=300, xaxis_title="Hora", yaxis_title="Nº Fraudes")
        st.plotly_chart(fig_hora, use_container_width=True)

    with col4:
        st.subheader("Fraudes por Categoria")
        fraudes_cat = df_historico[df_historico["fraude"] == 1]["categoria"].value_counts().head(10)
        fig_cat = px.bar(x=fraudes_cat.values, y=fraudes_cat.index, orientation="h",
                        color_discrete_sequence=["#ff8800"])
        fig_cat.update_layout(height=300, xaxis_title="Nº Fraudes", yaxis_title="Categoria")
        st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("---")

    # Análise de distância
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Distância da Última Transação")
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Box(
            y=df_historico[df_historico["fraude"] == 0]["distancia_ultima_transacao_km"],
            name="Normal", marker_color="#00C851"
        ))
        fig_dist.add_trace(go.Box(
            y=df_historico[df_historico["fraude"] == 1]["distancia_ultima_transacao_km"],
            name="Fraude", marker_color="#ff4444"
        ))
        fig_dist.update_layout(height=300, yaxis_title="Distância (km)")
        st.plotly_chart(fig_dist, use_container_width=True)

    with col6:
        st.subheader("Transações na Última Hora")
        fig_freq = go.Figure()
        fig_freq.add_trace(go.Histogram(
            x=df_historico[df_historico["fraude"] == 0]["num_transacoes_ultima_hora"],
            name="Normal", opacity=0.7, marker_color="#00C851"
        ))
        fig_freq.add_trace(go.Histogram(
            x=df_historico[df_historico["fraude"] == 1]["num_transacoes_ultima_hora"],
            name="Fraude", opacity=0.7, marker_color="#ff4444"
        ))
        fig_freq.update_layout(
            barmode="overlay", height=300,
            xaxis_title="Nº Transações/Hora", yaxis_title="Contagem"
        )
        st.plotly_chart(fig_freq, use_container_width=True)

    # Correlações
    st.markdown("---")
    st.subheader("🔗 Correlação entre Features e Fraude")

    features_corr = ["valor", "hora", "num_transacoes_ultima_hora",
                     "num_transacoes_ultimo_dia", "distancia_ultima_transacao_km",
                     "is_internacional", "tentativas_senha_errada", "dispositivo_conhecido"]
    corr_fraude = df_historico[features_corr + ["fraude"]].corr()["fraude"].drop("fraude").sort_values()

    fig_corr = go.Figure(go.Bar(
        x=corr_fraude.values,
        y=corr_fraude.index,
        orientation="h",
        marker_color=["#ff4444" if v > 0 else "#00C851" for v in corr_fraude.values]
    ))
    fig_corr.update_layout(height=350, xaxis_title="Correlação com Fraude", margin=dict(l=200))
    st.plotly_chart(fig_corr, use_container_width=True)

    # Estatísticas descritivas
    st.markdown("---")
    st.subheader("📊 Estatísticas Descritivas")

    tab1, tab2 = st.tabs(["Transações Normais", "Transações Fraudulentas"])

    with tab1:
        st.dataframe(
            df_historico[df_historico["fraude"] == 0][features_corr].describe().round(2),
            use_container_width=True
        )
    with tab2:
        st.dataframe(
            df_historico[df_historico["fraude"] == 1][features_corr].describe().round(2),
            use_container_width=True
        )

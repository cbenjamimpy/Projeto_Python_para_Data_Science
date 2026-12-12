# Criação de Dashboard com Streamlit
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="S&M Business Analytics",
    page_icon="📊",
    layout="wide"
)

# =====================================
# PERSONALIZAÇÃO CSS
# =====================================

st.markdown("""
<style>

    /* Título principal */
    h1 {
        color: #00BFFF !important;
    }

    /* Fundo dos indicadores */
    [data-testid="stMetric"] {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 12px;
    }

    /* Valores dos indicadores */
    [data-testid="stMetricValue"] {
        color: #38BDF8 !important;
        font-size: 32px;
        font-weight: bold;
    }

    /* Títulos dos indicadores */
    [data-testid="stMetricLabel"] {
        color: #FFFFFF !important;
    }

</style>
""", unsafe_allow_html=True)

# =====================================
# PALETA DE CORES DOS GRÁFICOS
# =====================================

cores = [
    "#0068C9",
    "#FF4B4B",
    "#29B09D",
    "#FACA2B",
    "#803DF5",
    "#FF8700"
]

# =====================================
# BARRA LATERAL
# =====================================

st.sidebar.title("UNISENAI")

st.sidebar.subheader("Pós-graduação")

st.sidebar.write("Data Science e Big Data na Indústria")

st.sidebar.divider()

st.sidebar.subheader("Disciplina")

st.sidebar.write("Python para Data Science")

st.sidebar.write("Professor: Daniel Vieira")

st.sidebar.write("Aluno: Celso Benjamim")

st.sidebar.write("Projeto Final da Disciplina")

st.sidebar.write("Data: 12/12/2026")

st.sidebar.divider()

st.sidebar.subheader("Tecnologias utilizadas")

st.sidebar.markdown("""
- Git e GitHub
- Python
- Pandas
- Plotly
- Streamlit
- Scikit-learn
""")

# =====================================
# ÁREA PRINCIPAL
# =====================================

st.title("S&M Business Analytics")

st.subheader("Dashboard de Análise Defeito de Maquinas")

st.markdown("""
Esta aplicação tem como objetivo realizar a análise de dados operacionais
de máquinas industriais, utilizando técnicas de visualização de dados e
aprendizado de máquina com o algoritmo K-Means.
""")

# =====================================
# CARREGAMENTO DA BASE DE DADOS
# =====================================

st.sidebar.divider()

st.sidebar.subheader("Configurações da análise")

arquivo = st.sidebar.file_uploader(
    "Selecione a base de máquinas (CSV)",
    type=["csv"]
)

if arquivo is not None:

    # =====================================
    # LEITURA DO ARQUIVO
    # =====================================

    try:

        if arquivo.name.lower().endswith(".csv"):
        
            df = pd.read_csv(arquivo)
        
        elif arquivo.name.lower().endswith(".json"):
        
            df = pd.read_json(arquivo)

    except Exception as erro:

        st.error(f"Erro ao carregar o arquivo: {erro}")

        st.stop()

    # =====================================
    # VALIDAÇÃO DA BASE DE DADOS
    # =====================================

    colunas_necessarias = [
        "maquina",
        "turno",
        "status",
        "producao_unidades",
        "vibracao_mm_s",
        "corrente_a",
        "temperatura_c"
    ]

    if not set(colunas_necessarias).issubset(df.columns):

        st.error("A base não possui as colunas necessárias.")

        st.write("Colunas esperadas:", colunas_necessarias)

        st.stop()

    if df.empty:

        st.error("A base de dados está vazia.")

        st.stop()

    # Converter colunas para valores numéricos

    colunas_numericas = [
        "producao_unidades",
        "vibracao_mm_s",
        "corrente_a",
        "temperatura_c"
    ]

    for coluna in colunas_numericas:

        df[coluna] = pd.to_numeric(
            df[coluna],
            errors="coerce"
        )

    # Verificar valores ausentes

    if df[colunas_necessarias].isnull().any().any():

        st.error("A base possui valores ausentes ou inválidos.")

        st.stop()

    df["maquina"] = df["maquina"].astype(str).str.strip()

    df["turno"] = df["turno"].astype(str).str.strip()

    df["status"] = df["status"].astype(str).str.strip()

    status_lower = df["status"].str.lower()

    sem_defeito = (
        status_lower.isin({
            "nao defeituosa", "não defeituosa", "nao defeituoso", "não defeituoso",
            "sem defeito", "sem falha", "ok", "normal", "operacional", "0", "false"
        })
        | status_lower.str.contains("sem defeit|sem falh|nao defeit|não defeit", regex=True, na=False)
    )

    com_defeito = (
        status_lower.isin({
            "defeituosa", "defeituoso", "defeito", "falha",
            "com defeito", "inoperante", "nok", "1", "true"
        })
        | status_lower.str.contains("defeit|falh", regex=True, na=False)
    )

    df["eh_defeituosa"] = com_defeito & (~sem_defeito)

    df["condicao_status"] = df["eh_defeituosa"].map({
        True: "Defeituosa",
        False: "Não defeituosa"
    })

    # Preservar a base original

    df_original = df.drop(columns=["eh_defeituosa", "condicao_status"]).copy()

    # =====================================
    # INFORMAÇÕES DO ARQUIVO
    # =====================================

    st.sidebar.success("Base carregada com sucesso!")

    st.sidebar.write(f"Arquivo: {arquivo.name}")

    st.sidebar.write(f"Registros: {len(df)}")

    st.sidebar.write(f"Colunas: {len(df_original.columns)}")

    st.sidebar.divider()

    # =====================================
    # FILTROS NA BARRA LATERAL
    # =====================================

    turno = st.sidebar.selectbox(
        "Selecione o turno",
        ["Todos"] + sorted(df["turno"].unique())
    )

    # Limitar a quantidade de clusters

    variaveis_kmeans = [
        "producao_unidades",
        "vibracao_mm_s",
        "corrente_a",
        "temperatura_c"
    ]

    X = df[variaveis_kmeans]

    quantidade_distinta = len(X.drop_duplicates())

    max_clusters = min(6, quantidade_distinta)

    if max_clusters < 2:

        st.error("Não existem dados distintos suficientes para o K-Means.")

        st.stop()

    k = st.sidebar.slider(
        "Número de clusters",
        min_value=2,
        max_value=max_clusters,
        value=min(3, max_clusters)
    )

    df_turno = df if turno == "Todos" else df[df["turno"] == turno]

    # =====================================
    # INDICADORES NA PARTE SUPERIOR
    # =====================================

    total_maquinas = len(df_turno)

    qtd_defeituosas = int(df_turno["eh_defeituosa"].sum())

    pct_defeituosas = (qtd_defeituosas / total_maquinas * 100) if total_maquinas > 0 else 0.0

    temp_media = df_turno["temperatura_c"].mean()

    corrente_media = df_turno["corrente_a"].mean()

    vibracao_media = df_turno["vibracao_mm_s"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Quantidade total de máquinas",
        total_maquinas
    )

    col2.metric(
        "Quantidade de máquinas defeituosas",
        qtd_defeituosas
    )

    col3.metric(
        "Percentual de máquinas defeituosas",
        f"{pct_defeituosas:.1f}%"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Temperatura média",
        f"{temp_media:.2f} °C"
    )

    col5.metric(
        "Corrente elétrica média",
        f"{corrente_media:.2f} A"
    )

    col6.metric(
        "Vibração média",
        f"{vibracao_media:.2f} mm/s"
    )

    st.divider()

    # =====================================
    # ANÁLISE EXPLORATÓRIA
    # =====================================

    st.subheader(f"Análise exploratória - Turno: {turno}")

    # Pizza - Distribuição por status

    df_status = (
        df_turno.groupby("status", as_index=False)
        .size()
        .rename(columns={"size": "quantidade"})
    )

    fig_pizza = px.pie(
        df_status,
        names="status",
        values="quantidade",
        color="status",
        color_discrete_sequence=cores,
        template="plotly_white",
        title="Distribuição das máquinas por status"
    )

    fig_pizza.update_traces(
        textinfo="label+percent+value"
    )

    fig_pizza.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    # Barras - Produção total por turno

    df_prod_turno = df.groupby(
        "turno",
        as_index=False
    )["producao_unidades"].sum()

    fig_barras = px.bar(
        df_prod_turno,
        x="turno",
        y="producao_unidades",
        color="turno",
        text_auto=True,
        color_discrete_sequence=cores,
        template="plotly_white",
        title="Produção total por turno",
        labels={
            "turno": "Turno",
            "producao_unidades": "Produção total (unidades)"
        }
    )

    fig_barras.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    col1, col2 = st.columns(2)

    col1.plotly_chart(
        fig_pizza,
        theme=None,
        use_container_width=True
    )

    col2.plotly_chart(
        fig_barras,
        theme=None,
        use_container_width=True
    )

    # Barras agrupadas - Quantidade de máquinas por turno e status

    df_turno_status = (
        df.groupby(["turno", "status"], as_index=False)
        .size()
        .rename(columns={"size": "quantidade"})
    )

    fig_turno_status = px.bar(
        df_turno_status,
        x="turno",
        y="quantidade",
        color="status",
        barmode="group",
        text_auto=True,
        color_discrete_sequence=cores,
        template="plotly_white",
        title="Quantidade de máquinas por turno e status",
        labels={
            "turno": "Turno",
            "quantidade": "Quantidade de máquinas",
            "status": "Status"
        }
    )

    fig_turno_status.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    # Dispersão - Relação entre vibração e temperatura pelo status

    fig_disp_status = px.scatter(
        df_turno,
        x="vibracao_mm_s",
        y="temperatura_c",
        color="status",
        hover_data=["maquina", "turno", "producao_unidades", "corrente_a"],
        color_discrete_sequence=cores,
        template="plotly_white",
        title="Relação entre vibração e temperatura por status",
        labels={
            "vibracao_mm_s": "Vibração (mm/s)",
            "temperatura_c": "Temperatura (°C)",
            "status": "Status"
        }
    )

    fig_disp_status.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    col3, col4 = st.columns(2)

    col3.plotly_chart(
        fig_turno_status,
        theme=None,
        use_container_width=True
    )

    col4.plotly_chart(
        fig_disp_status,
        theme=None,
        use_container_width=True
    )

    # =====================================
    # MACHINE LEARNING - K-MEANS
    # =====================================

    st.divider()

    st.subheader(f"Agrupamento com K-Means (K = {k})")

    st.caption(
        "O agrupamento considera todos os registros da base de dados carregada "
        "com as variáveis: produção de unidades, vibração, corrente elétrica "
        "e temperatura (padronizadas com StandardScaler)."
    )

    # Normalizar os dados para o K-Means

    scaler = StandardScaler()

    X_normalizado = scaler.fit_transform(X)

    # =====================================
    # TREINAR O MODELO K-MEANS
    # =====================================

    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Identificar os clusters

    df["cluster"] = modelo.fit_predict(X_normalizado)

    df["cluster"] = df["cluster"].astype(str)

    # =====================================
    # GRÁFICOS DO K-MEANS
    # =====================================

    # Dispersão - Relação entre vibração e temperatura por cluster

    fig = px.scatter(
        df,
        x="vibracao_mm_s",
        y="temperatura_c",
        color="cluster",
        hover_data=["maquina", "turno", "status", "producao_unidades", "corrente_a"],
        color_discrete_sequence=cores,
        template="plotly_white",
        title=f"Relação entre vibração e temperatura por cluster - K = {k}",
        labels={
            "vibracao_mm_s": "Vibração (mm/s)",
            "temperatura_c": "Temperatura (°C)",
            "cluster": "Cluster"
        }
    )

    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    # 6. Barras agrupadas: Defeituosas e não defeituosas por cluster

    df_cluster_status = (
        df.groupby(["cluster", "condicao_status"], as_index=False)
        .size()
        .rename(columns={"size": "quantidade"})
    )

    fig_cluster_status = px.bar(
        df_cluster_status,
        x="cluster",
        y="quantidade",
        color="condicao_status",
        barmode="group",
        text_auto=True,
        color_discrete_sequence=["#FF4B4B", "#0068C9"],
        template="plotly_white",
        title=f"Máquinas defeituosas e não defeituosas por cluster - K = {k}",
        labels={
            "cluster": "Cluster",
            "quantidade": "Quantidade de máquinas",
            "condicao_status": "Condição"
        }
    )

    fig_cluster_status.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    col3, col4 = st.columns(2)

    col3.plotly_chart(
        fig,
        theme=None,
        use_container_width=True
    )

    col4.plotly_chart(
        fig_cluster_status,
        theme=None,
        use_container_width=True
    )

  # Médias por cluster

    st.subheader("Características operacionais médias por cluster")

    medias_cluster = (
        df.groupby("cluster", as_index=False)[
            ["producao_unidades", "vibracao_mm_s", "corrente_a", "temperatura_c"]
        ]
        .mean()
        .sort_values("cluster")
    )

    st.dataframe(medias_cluster, use_container_width=True)


    # =====================================
    # EXIBIR BASE DE DADOS
    # =====================================

    st.divider()

    with st.expander("Visualizar base de dados original"):

        st.dataframe(df_original, use_container_width=True)

    df_resultado = df.drop(columns=["eh_defeituosa", "condicao_status"])

    with st.expander("Visualizar resultados do agrupamento"):

        st.dataframe(df_resultado, use_container_width=True)

    # =====================================
    # EXPORTAR RESULTADOS DO K-MEANS
    # =====================================

    st.download_button(
        label="Baixar resultados do agrupamento",
        data=df_resultado.to_csv(index=False).encode("utf-8"),
        file_name="maquinas_agrupadas.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Selecione uma base de máquinas CSV "
        "na barra lateral para iniciar a análise."
    )

# =====================================
# RODAPÉ
# =====================================

st.divider()

st.caption(
    "Python para Data Science | UNISENAI | 2026"
)
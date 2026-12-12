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

st.subheader("Dashboard de análise de vendas industriais")

st.markdown("""
Esta aplicação tem como objetivo realizar a análise de dados
de vendas industriais, utilizando técnicas de visualização
de dados e aprendizado de máquina com o algoritmo K-Means.
""")

# =====================================
# CARREGAMENTO DA BASE DE DADOS
# =====================================

st.sidebar.divider()

st.sidebar.subheader("Configurações da análise")

arquivo = st.sidebar.file_uploader(
    "Selecione a base de vendas",
    type=["csv", "json"]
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
        "mes",
        "produto",
        "unidades_vendidas",
        "preco_unitario_rs",
        "faturamento_rs"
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
        "unidades_vendidas",
        "preco_unitario_rs",
        "faturamento_rs"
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

    # Preservar a base original

    df_original = df.copy()

    # =====================================
    # INFORMAÇÕES DO ARQUIVO
    # =====================================

    st.sidebar.success("Base carregada com sucesso!")

    st.sidebar.write(f"Arquivo: {arquivo.name}")

    st.sidebar.write(f"Registros: {len(df)}")

    st.sidebar.write(f"Colunas: {len(df.columns)}")

    st.sidebar.divider()

    # =====================================
    # FILTROS NA BARRA LATERAL
    # =====================================

    mes = st.sidebar.selectbox(
        "Selecione o mês",
        sorted(df["mes"].unique())
    )

    # Limitar a quantidade de clusters

    X = df[["unidades_vendidas", "faturamento_rs"]]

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

    df_mes = df[df["mes"] == mes]

    # =====================================
    # INDICADORES NA PARTE SUPERIOR
    # =====================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Faturamento mensal",
        f"R$ {df_mes['faturamento_rs'].sum():.2f}"
    )

    col2.metric(
        "Unidades vendidas",
        df_mes["unidades_vendidas"].sum()
    )

    col3.metric(
        "Produtos diferentes",
        df_mes["produto"].nunique()
    )

    st.divider()

    # =====================================
    # ANÁLISE DE VENDAS
    # =====================================

    st.subheader(f"Análise de vendas - {mes}")

    vendas = df_mes.groupby(
        "produto",
        as_index=False
    )["unidades_vendidas"].sum()

    fig_barras = px.bar(
        vendas,
        x="produto",
        y="unidades_vendidas",
        color="produto",
        text_auto=True,
        color_discrete_sequence=cores,
        template="plotly_white",
        title=f"Quantidade vendida por produto - {mes}"
    )

    fig_barras.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    # =====================================
    # GRÁFICO DE SETORES
    # =====================================

    faturamento = df_mes.groupby(
        "produto",
        as_index=False
    )["faturamento_rs"].sum()

    fig_setor = px.pie(
        faturamento,
        names="produto",
        values="faturamento_rs",
        color="produto",
        color_discrete_sequence=cores,
        template="plotly_white",
        title=f"Participação no faturamento - {mes}"
    )

    fig_setor.update_traces(
        textinfo="label+percent"
    )

    fig_setor.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    # Exibir gráficos lado a lado

    col1, col2 = st.columns(2)

    col1.plotly_chart(
        fig_barras,
        theme=None
    )

    col2.plotly_chart(
        fig_setor,
        theme=None
    )

    # =====================================
    # MACHINE LEARNING - K-MEANS
    # =====================================

    st.divider()

    st.subheader("Agrupamento com K-Means")

    st.caption(
        "O agrupamento considera todos os registros "
        "da base de dados carregada."
    )

    # Selecionar atributos

    X = df[["unidades_vendidas", "faturamento_rs"]]

    # Normalizar os dados

    scaler = StandardScaler()

    X_normalizado = scaler.fit_transform(X)

    # =====================================
    # MÉTODO DO COTOVELO
    # =====================================

    inercias = []

    limite_cotovelo = min(10, quantidade_distinta)

    for i in range(1, limite_cotovelo + 1):

        modelo_cotovelo = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        modelo_cotovelo.fit(X_normalizado)

        inercias.append(modelo_cotovelo.inertia_)

    # Criar DataFrame do método do cotovelo

    df_cotovelo = pd.DataFrame({
        "clusters": range(1, limite_cotovelo + 1),
        "inercia": inercias
    })

    # Gerar gráfico do cotovelo

    fig_cotovelo = px.line(
        df_cotovelo,
        x="clusters",
        y="inercia",
        markers=True,
        color_discrete_sequence=cores,
        template="plotly_white",
        title="Método do cotovelo",
        labels={
            "clusters": "Número de clusters",
            "inercia": "Inércia"
        }
    )

    # Destacar o número de clusters selecionado

    fig_cotovelo.add_vline(
        x=k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"K = {k}"
    )

    fig_cotovelo.update_xaxes(dtick=1)

    fig_cotovelo.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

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
    # GRÁFICO DE DISPERSÃO
    # =====================================

    fig = px.scatter(
        df,
        x="unidades_vendidas",
        y="faturamento_rs",
        color="cluster",
        hover_data=["produto", "mes"],
        color_discrete_sequence=cores,
        template="plotly_white",
        title=f"Agrupamento de vendas - K = {k}"
    )

    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#31333F"
    )

    # Exibir gráficos lado a lado

    col3, col4 = st.columns(2)

    col3.plotly_chart(
        fig_cotovelo,
        theme=None
    )

    col4.plotly_chart(
        fig,
        theme=None
    )

    # =====================================
    # EXIBIR BASE DE DADOS
    # =====================================

    st.divider()

    with st.expander("Visualizar base de dados original"):

        st.dataframe(df_original)

    with st.expander("Visualizar resultados do agrupamento"):

        st.dataframe(df)

    # =====================================
    # EXPORTAR RESULTADOS DO K-MEANS
    # =====================================

    st.download_button(
        label="Baixar resultados do agrupamento",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="vendas_agrupadas.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Selecione uma base de vendas CSV ou JSON "
        "na barra lateral para iniciar a análise."
    )

# =====================================
# RODAPÉ
# =====================================

st.divider()

st.caption(
    "Python para Data Science | UNISENAI | 2026"
)
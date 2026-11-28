import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Configuración de página y tema oscuro (fondo negro, tipografía blanca)
st.set_page_config(page_title="Simulación Montecarlo - Básico", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }
    [data-testid="stSidebar"] {
        background-color: #111111;
        color: #FFFFFF;
    }
    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }
    h1, h2, h3, p, label, span, div {
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Modelo Montecarlo Básico para Proyectar una Variable")

# --- INPUTS (Tablero de controles lateral) ---
st.sidebar.header("Controles (Inputs)")

archivo = st.sidebar.file_uploader(
    "Cargar base de datos (Excel o CSV)",
    type=["xlsx", "xls", "csv"],
)

promedio_default = 100.0
desviacion_default = 15.0

if archivo is not None:
    if archivo.name.lower().endswith(".csv"):
        df = pd.read_csv(archivo)
    else:
        df = pd.read_excel(archivo)

    columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    if columnas_numericas:
        columna_sel = st.sidebar.selectbox("Columna numérica de referencia", columnas_numericas)
        serie = df[columna_sel].dropna()
        if len(serie) > 0:
            promedio_default = float(serie.mean())
            std_calc = float(serie.std())
            desviacion_default = std_calc if std_calc > 0 else 1.0

distribucion = st.sidebar.selectbox(
    "Función de probabilidad",
    ["normal", "lognormal", "exponencial", "triangular", "uniforme"],
)

promedio = st.sidebar.number_input("Promedio", value=promedio_default, step=1.0)

variacion = st.sidebar.number_input(
    "Variación (desviación estándar)",
    min_value=1e-6,
    value=desviacion_default,
    step=1.0,
)

intervalo_confianza = st.sidebar.slider(
    "Intervalo de confianza (%)",
    min_value=1.0,
    max_value=99.9,
    value=95.0,
    step=0.1,
)

iteraciones = int(
    st.sidebar.slider(
        "Número de iteraciones",
        min_value=500,
        max_value=50000,
        value=10000,
        step=500,
    )
)


def simular_variable(dist: str, mu: float, sigma: float, n: int) -> np.ndarray:
    """Genera n simulaciones según la distribución seleccionada usando promedio y desviación estándar."""
    if dist == "normal":
        return np.random.normal(loc=mu, scale=sigma, size=n)

    elif dist == "lognormal":
        # Parametrización lognormal a partir de media (mu > 0) y desviación estándar (sigma > 0)
        mu_pos = max(mu, 1e-6)
        var = sigma ** 2
        sigma_ln = np.sqrt(np.log(1.0 + var / (mu_pos ** 2)))
        mu_ln = np.log(mu_pos) - 0.5 * (sigma_ln ** 2)
        return np.random.lognormal(mean=mu_ln, sigma=sigma_ln, size=n)

    elif dist == "exponencial":
        # En una distribución exponencial, media = escala = sigma
        escala = max(sigma, 1e-6)
        return np.random.exponential(scale=escala, size=n)

    elif dist == "triangular":
        # Para distribución triangular simétrica con moda = mu: desviación estándar = ancho / sqrt(6)
        ancho = sigma * np.sqrt(6.0)
        low = mu - ancho
        high = mu + ancho
        mode = mu
        return np.random.triangular(left=low, mode=mode, right=high, size=n)

    elif dist == "uniforme":
        # Para distribución uniforme [a, b]: desviación estándar = (b - a) / sqrt(12)
        semi_ancho = sigma * np.sqrt(3.0)
        low = mu - semi_ancho
        high = mu + semi_ancho
        return np.random.uniform(low=low, high=high, size=n)

    return np.random.normal(loc=mu, scale=sigma, size=n)


simulaciones = simular_variable(distribucion, promedio, variacion, iteraciones)

# --- OUTPUTS ---
valor_esperado = float(np.mean(simulaciones))
desviacion_estandar_out = float(np.std(simulaciones, ddof=1))
var_equivalente = float(np.percentile(simulaciones, intervalo_confianza))

col1, col2, col3 = st.columns(3)
col1.metric("Valor esperado", f"{valor_esperado:,.4f}")
col2.metric("Desviación estándar", f"{desviacion_estandar_out:,.4f}")
col3.metric(
    f"Máximo valor en función de intervalo de confianza ({intervalo_confianza:.1f}%)",
    f"{var_equivalente:,.4f}",
)

# Histograma en tema oscuro
plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor("#000000")
ax.set_facecolor("#000000")

ax.hist(simulaciones, bins=50, color="#4A90E2", edgecolor="#FFFFFF", alpha=0.85)
ax.axvline(var_equivalente, color="#FF5252", linestyle="--", linewidth=2)
ax.set_title("Histograma de Simulaciones Montecarlo", color="#FFFFFF")
ax.set_xlabel("Valor simulado", color="#FFFFFF")
ax.set_ylabel("Frecuencia", color="#FFFFFF")
ax.tick_params(colors="#FFFFFF")

st.pyplot(fig)
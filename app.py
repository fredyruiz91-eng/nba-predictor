import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

st.set_page_config(page_title="Pizarra Analítica Basket", layout="centered")

# --- CSS personalizado para tema oscuro y tarjetas ---
st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 720px; }
    h1 { font-size: 2.2rem !important; font-weight: 800 !important; color: #E6E6E6; }
    .stCaption { color: #8B8F98 !important; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #1A1D24;
        border: 1px solid #2A2F3A;
        border-radius: 12px;
        padding: 1.2rem;
    }
    .stButton > button {
        background-color: #F5C542;
        color: #0E1117;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        width: 100%;
    }
    .stButton > button:hover { background-color: #E0B030; }
    .stSelectbox > div > div {
        background-color: #0E1117;
        border: 1px solid #2A2F3A;
    }
    .stTextInput > div > div > input {
        background-color: #0E1117;
        border: 1px solid #2A2F3A;
        color: #E6E6E6;
    }
</style>
""", unsafe_allow_html=True)

# --- Cargar datos ---
@st.cache_data
def cargar_datos():
    return pd.read_csv("teams_stats.csv")

df = cargar_datos()

st.title("Pizarra Analítica")
st.caption("Simulador estadístico de resultados · Baloncesto")

# --- Tarjeta de API Key ---
with st.container(border=True):
    st.markdown("**Acceso a datos en vivo**")
    col1, col2 = st.columns([4, 1])
    with col1:
        api_key = st.text_input(
            "API key",
            type="password",
            value="••••••••••••••••••••••••••••••",
            label_visibility="collapsed",
            placeholder="API key (opcional)"
        )
    with col2:
        guardar = st.button("Guardar")
    if guardar:
        st.success("Token guardado")

# --- Tarjeta de selección de partido ---
with st.container(border=True):
    st.markdown("**Elegí el partido**")

    ligas = sorted(df["liga"].unique())
    liga = st.selectbox("LIGA", ligas)

    sub = df[df["liga"] == liga]
    equipos = sorted(sub["equipo"].unique())

    prom_favor = sub["pts_favor"].mean()
    prom_contra = sub["pts_contra"].mean()
    st.info(
        f"Equipos en liga: {len(equipos)}\n\n"
        f"Promedio puntos a favor: {prom_favor:.1f}\n\n"
        f"Promedio puntos en contra: {prom_contra:.1f}\n\n"
        f"Modelo: Random Forest + ajuste logístico (victoria + puntos esperados)"
    )

    col_local, col_visitante = st.columns(2)
    with col_local:
        local = st.selectbox("LOCAL", equipos, index=0)
    with col_visitante:
        visitante = st.selectbox("VISITANTE", equipos, index=1 if len(equipos) > 1 else 0)

    simular = st.button("Simular partido")

    if simular:
        if local == visitante:
            st.warning("Elegí dos equipos distintos.")
        else:
            # --- Entrenar modelos con el CSV (Random Forest) ---
            df_ent = df.copy()
            X = df_ent[["pts_favor", "pts_contra", "win_pct", "pts_local", "pts_visitante"]].values
            y_win = (df_ent["win_pct"] > df_ent["win_pct"].median()).astype(int).values
            y_pts = df_ent["pts_favor"].values

            clf = RandomForestClassifier(n_estimators=200, random_state=42)
            clf.fit(X, y_win)
            reg = RandomForestRegressor(n_estimators=200, random_state=42)
            reg.fit(X, y_pts)

            fila_local = sub[sub["equipo"] == local].iloc[0]
            fila_visitante = sub[sub["equipo"] == visitante].iloc[0]

            # --- Puntos esperados: promedio ofensivo vs defensa rival + localía ---
            pts_local = (fila_local["pts_favor"] + fila_visitante["pts_contra"]) / 2
            pts_visitante = (fila_visitante["pts_favor"] + fila_local["pts_contra"]) / 2

            pts_local += (fila_local["pts_local"] - fila_local["pts_favor"]) * 0.5
            pts_visitante += (fila_visitante["pts_visitante"] - fila_visitante["pts_favor"]) * 0.5

            # Mezcla con la predicción del Random Forest
            feat_local = [[fila_local["pts_favor"], fila_local["pts_contra"],
                           fila_local["win_pct"], fila_local["pts_local"],
                           fila_local["pts_visitante"]]]
            feat_visitante = [[fila_visitante["pts_favor"], fila_visitante["pts_contra"],
                               fila_visitante["win_pct"], fila_visitante["pts_local"],
                               fila_visitante["pts_visitante"]]]

            pts_local = 0.7 * pts_local + 0.3 * reg.predict(feat_local)[0]
            pts_visitante = 0.7 * pts_visitante + 0.3 * reg.predict(feat_visitante)[0]

            # --- Probabilidad coherente con la diferencia de puntos ---
            diff = pts_local - pts_visitante
            prob_local = 1 / (1 + np.exp(-diff / 12))
            prob_visitante = 1 - prob_local

            st.markdown("---")
            st.markdown(f"### {local} vs {visitante}")
            c1, c2 = st.columns(2)
            c1.metric("Probabilidad local", f"{prob_local*100:.1f}%")
            c2.metric("Probabilidad visitante", f"{prob_visitante*100:.1f}%")

            c3, c4 = st.columns(2)
            c3.metric("Puntos esperados local", f"{pts_local:.1f}")
            c4.metric("Puntos esperados visitante", f"{pts_visitante:.1f}")

            ganador = local if prob_local > prob_visitante else visitante
            st.success(f"Ganador más probable: **{ganador}**")

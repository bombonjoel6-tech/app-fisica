# ====================== fisicaMas.py — PARTE 1 =========================
# Simulaciones de Oscilaciones — Parte 1/4
# Contenido: imports, utilidades (RK4), modelos físicos, helpers de plot y animación.
# Archivo (ya generado en la sesión): /mnt/data/fisicaMas.py
# ======================================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from math import sin, cos

st.set_page_config(page_title="Simulaciones de Oscilaciones (Parte 1)", layout="wide")

# ---------------------------
# UTIL: sample indices para animaciones (reducir frames)
# ---------------------------
def sample_indices(n_total, n_frames=300):
    """Selecciona índices espaciados para animación (evita demasiados frames)."""
    if n_total <= n_frames:
        return np.arange(n_total)
    else:
        return np.unique(np.linspace(0, n_total-1, n_frames, dtype=int))

# ---------------------------
# RK4 para EDO de segundo orden (x'' = f(t,x,v))
# ---------------------------
def rk4_second_order(f_acc, t, x0, v0):
    """
    Integra x'' = f_acc(t,x,v) mediante RK4 convertido a sistema 1º orden.
    - f_acc(t,x,v) -> aceleración
    - t: array de tiempos
    - x0, v0: condiciones iniciales
    Retorna: x, v (arrays)
    """
    n = len(t)
    x = np.zeros(n)
    v = np.zeros(n)
    x[0] = x0
    v[0] = v0

    for i in range(n-1):
        dt = t[i+1] - t[i]

        a1 = f_acc(t[i], x[i], v[i])
        k1x = v[i]; k1v = a1

        a2 = f_acc(t[i] + dt/2, x[i] + k1x*dt/2, v[i] + k1v*dt/2)
        k2x = v[i] + k1v*dt/2; k2v = a2

        a3 = f_acc(t[i] + dt/2, x[i] + k2x*dt/2, v[i] + k2v*dt/2)
        k3x = v[i] + k2v*dt/2; k3v = a3

        a4 = f_acc(t[i] + dt, x[i] + k3x*dt, v[i] + k3v*dt)
        k4x = v[i] + k3v*dt; k4v = a4

        x[i+1] = x[i] + (dt/6)*(k1x + 2*k2x + 2*k3x + k4x)
        v[i+1] = v[i] + (dt/6)*(k1v + 2*k2v + 2*k3v + k4v)

    return x, v

# ---------------------------
# MODELOS ANALÍTICOS / NUMÉRICOS
# ---------------------------

def masares_analitica(t, m, k, A, v0=0.0):
    """
    MAS ideal (sin amortiguamiento): x(t) = C1 cos(wt) + C2 sin(wt)
    w = sqrt(k/m)
    """
    w = np.sqrt(k/m)
    C1 = A
    C2 = v0 / w if w != 0 else 0.0
    x = C1 * np.cos(w*t) + C2 * np.sin(w*t)
    v = -C1*w*np.sin(w*t) + C2*w*np.cos(w*t)
    a = -w**2 * x
    return x, v, a, w

def masares_amortiguado_numeric(t, m, k, b, A, v0=0.0):
    """
    MAS amortiguado (numérico) m x'' + b x' + k x = 0
    usando RK4.
    """
    def acc(tt, xx, vv):
        return -(k/m)*xx - (b/m)*vv
    x, v = rk4_second_order(acc, t, A, v0)
    a = np.array([acc(tt, xx, vv) for tt, xx, vv in zip(t, x, v)])
    return x, v, a

def masares_forzado_numeric(t, m, k, b, F0, omega_drive, A0=0.0, v0=0.0):
    """
    MAS forzado: m x'' + b x' + k x = F0 cos(omega_drive t)
    """
    def acc(tt, xx, vv):
        return (F0*np.cos(omega_drive*tt) - b*vv - k*xx)/m
    x, v = rk4_second_order(acc, t, A0, v0)
    a = np.array([acc(tt, xx, vv) for tt, xx, vv in zip(t, x, v)])
    return x, v, a

def pendulo_numeric(t, L, g, theta0, omega0=0.0, nonlinear=False):
    """
    Péndulo simple:
    - no lineal: theta'' = -(g/L) sin(theta)
    - lineal:  theta'' = -(g/L) theta
    """
    if nonlinear:
        def acc(tt, th, w):
            return -(g/L)*np.sin(th)
    else:
        def acc(tt, th, w):
            return -(g/L)*th

    theta, omega = rk4_second_order(acc, t, theta0, omega0)
    alpha = np.array([acc(tt, thh, ww) for tt, thh, ww in zip(t, theta, omega)])
    return theta, omega, alpha

def superposition(t, components):
    """
    Suma de componentes. components: lista de dicts con claves:
    - type: 'sin' o 'damped'
    - A, w, phi, offset  (si sin)
    - A, gamma, wd, phi, offset (si damped)
    """
    y = np.zeros_like(t)
    for c in components:
        if c.get("type","sin") == "sin":
            y += c.get("A",0.0) * np.cos(c.get("w",1.0)*t + c.get("phi",0.0)) + c.get("offset",0.0)
        else:
            y += c.get("A",0.0) * np.exp(-c.get("gamma",0.1)*t) * np.cos(c.get("wd",1.0)*t + c.get("phi",0.0)) + c.get("offset",0.0)
    return y

# ---------------------------
# PLOT HELPERS (Plotly)
# ---------------------------

def plot_multitrace(t, traces, title="Gráfica", ytitle=""):
    """
    traces: lista de dicts {"y": array, "name": str}
    """
    fig = go.Figure()
    for tr in traces:
        fig.add_trace(go.Scatter(x=t, y=tr["y"], name=tr["name"], mode=tr.get("mode","lines")))
    fig.update_layout(title=title, xaxis_title="Tiempo (s)", yaxis_title=ytitle)
    st.plotly_chart(fig, use_container_width=True)

def plot_energy(t, x, v, m, k, title="Energías"):
    KE = 0.5 * m * v**2
    PE = 0.5 * k * x**2
    ET = KE + PE
    traces = [
        {"y":KE, "name":"Energía Cinética (J)"},
        {"y":PE, "name":"Energía Potencial (J)"},
        {"y":ET, "name":"Energía Total (J)"}
    ]
    plot_multitrace(t, traces, title=title, ytitle="E (J)")

# ---------------------------
# ANIMACIONES (Plotly Frames) - función genérica A1 (trayectoria + marcador)
# ---------------------------

def animate_trajectory_with_marker(t, y, y_label="y(t)", title="Animación"):
    """
    Crea una figura con:
    - curva completa (azul)
    - marcador rojo que recorre la curva (frames)
    """
    # reducir frames para no exceder el navegador si t es muy grande
    idx = sample_indices(len(t), n_frames=300)
    t_anim = t[idx]
    y_anim = y[idx]

    frames = []
    for ti, yi in zip(t_anim, y_anim):
        frames.append(go.Frame(data=[
            go.Scatter(x=t, y=y, mode='lines', line=dict(color='lightgray'), showlegend=False),
            go.Scatter(x=[ti], y=[yi], mode='markers', marker=dict(size=12, color='red'), name='marker')
        ]))

    fig = go.Figure(
        data=[
            go.Scatter(x=t, y=y, mode='lines', line=dict(color='blue'), name=y_label),
            go.Scatter(x=[t_anim[0]], y=[y_anim[0]], mode='markers', marker=dict(size=12, color='red'), name='marker')
        ],
        frames=frames
    )

    fig.update_layout(
        title=title,
        xaxis_title="Tiempo (s)",
        yaxis_title=y_label,
        updatemenus=[dict(type='buttons',
                          buttons=[dict(label='Play', method='animate', args=[None, {"frame":{"duration":40,"redraw":True},"fromcurrent":True}]),
                                   dict(label='Pause', method='animate', args=[[None], {"frame":{"duration":0,"redraw":False}}])],
                          x=1.02, y=1.15)]
    )

    st.plotly_chart(fig, use_container_width=True)

# ====================== FIN PARTE 1/4 =================================
# ====================== PARTE 2 — OPCIÓN 1: MASA–RESORTE ======================

st.title("Simulaciones de Oscilaciones — Masa–Resorte y Péndulo (Completo)")
st.sidebar.title("Menú principal")

option = st.sidebar.selectbox("Elige simulación:", [
    "Masa–Resorte (Horizontal y Vertical)",
    "Péndulo Simple (lineal vs no lineal)",
    "Efecto de k y m en el período",
    "CASOS EXTENDIDOS (Amortiguado / Forzado / Superposición)"
])

run_button = st.sidebar.button("Iniciar / Actualizar")

# ---------------------------------------------------------------------------
# OPCIÓN 1 — MASA–RESORTE (HORIZONTAL Y VERTICAL)
# ---------------------------------------------------------------------------
if option == "Masa–Resorte (Horizontal y Vertical)":

    st.header("Masa–Resorte — Horizontal y Vertical")

    st.sidebar.subheader("Parámetros Generales")
    mode = st.sidebar.radio("Orientación", ["Horizontal (sin gravedad)", "Vertical (con gravedad)"])
    m = st.sidebar.number_input("Masa m (kg)", min_value=0.001, value=1.0)
    k = st.sidebar.number_input("Constante k (N/m)", min_value=0.001, value=20.0)
    A = st.sidebar.number_input("Amplitud inicial A (m)", value=0.20)
    v0 = st.sidebar.number_input("Velocidad inicial v0 (m/s)", value=0.00)
    tiempo = st.sidebar.slider("Tiempo total (s)", 1, 60, 15)
    npoints = st.sidebar.select_slider("Resolución (n puntos)", options=[300, 500, 1000, 2000, 3000], value=2000)

    st.markdown("""
### Explicación Física  
El MAS cumple la ecuación:

\[
m x'' + k x = 0
\]

Su solución es:

\[
x(t) = A \cos(\omega t) + \frac{v_0}{\omega}\sin(\omega t)
\]

donde:

\[
\omega = \sqrt{\frac{k}{m}}
\]

En el caso *vertical*, la gravedad desplaza el equilibrio:

\[
x_{eq} = \frac{mg}{k}
\]

Pero la frecuencia *no cambia*.
""")

    if run_button:

        # ===== GENERAR TIEMPO =====
        t = np.linspace(0, tiempo, npoints)

        # ===== MODO HORIZONTAL =====
        if mode.startswith("Horizontal"):
            x, v, a, w = masares_analitica(t, m, k, A, v0)
            x_rel = x.copy()
            title_suffix = "Horizontal"

        # ===== MODO VERTICAL =====
        else:
            g = 9.81
            x_eq = m * g / k
            x_rel, v, a, w = masares_analitica(t, m, k, A, v0)
            x = x_eq + x_rel
            title_suffix = "Vertical (equilibrio desplazado)"

        # ===============================================================
        # PLOT — x(t), v(t), a(t)
        # ===============================================================
        plot_multitrace(t, [
            {"y": x, "name": "x(t) — posición"},
            {"y": v, "name": "v(t) — velocidad"},
            {"y": a, "name": "a(t) — aceleración"}
        ], title=f"Masa–Resorte ({title_suffix}) — x, v, a", ytitle="Magnitud")

        # ===============================================================
        # PLOT — ENERGÍA
        # ===============================================================
        if mode.startswith("Horizontal"):
            plot_energy(t, x, v, m, k, title="Energías (Sistema Horizontal)")
        else:
            plot_energy(t, x_rel, v, m, k, title="Energías (Respecto al equilibrio vertical)")

        # ===============================================================
        # ANIMACIÓN — MASA–RESORTE
        # ===============================================================
        st.subheader("Animación del Movimiento\n")
        animate_trajectory_with_marker(t, x, y_label="x(t)", title="Animación — Masa–Resorte")

        # ===============================================================
        # FÓRMULAS UTILIZADAS (SECCIÓN SOLICITADA)
        # ===============================================================
        st.markdown("""
# 📘 *Fórmulas Usadas en el Sistema Masa–Resorte*

### *1) Ecuación diferencial general*
\[
m x'' + k x = 0
\]

---

### *2) Frecuencia angular*
\[
\omega = \sqrt{\frac{k}{m}}
\]

---

### *3) Solución general del MAS*
\[
x(t) = A\cos(\omega t) + \frac{v_0}{\omega}\sin(\omega t)
\]

---

### *4) Energías*
Energía cinética:
\[
E_c = \frac{1}{2} m v^2
\]

Energía potencial:
\[
E_p = \frac{1}{2} k x^2
\]

Energía total:
\[
E_T = E_c + E_p
\]

---

### *5) Caso vertical (nuevo equilibrio)*
\[
x_{eq} = \frac{mg}{k}
\]
""")

        # ===============================================================
        # RECOMENDACIONES — (SECCIÓN SOLICITADA)
        # ===============================================================
        st.markdown("""
# ⭐ *Recomendaciones para el Estudio del Sistema Masa–Resorte*

✔ Usa amplitudes pequeñas para comparar mejor con la solución teórica.  
✔ Aumenta la resolución (npoints) si observas curvas no suaves.  
✔ En el caso vertical, recuerda que la gravedad NO afecta la frecuencia, solo el equilibrio.  
✔ Un resorte muy rígido (k grande) produce oscilaciones rápidas.  
✔ Una masa grande (m grande) produce oscilaciones lentas.  

> “Si el sistema es lineal y conservativo, la energía total debe mantenerse constante.”
""")

        # ===============================================================
        # RESULTADOS NUMÉRICOS
        # ===============================================================
        st.subheader("Resultados Numéricos")
        st.write(f"Frecuencia angular ω = *{w:.6f} rad/s*")
        st.write(f"Período T = *{2*np.pi/w:.6f} s*")
        st.write(f"Energía total inicial = *{0.5*k*A*A:.6f} J*")
        st.write(f"Máxima velocidad observada = *{np.max(np.abs(v)):.6f} m/s*")


# ====================== FIN PARTE 2/4 ==========================================
# ====================== PARTE 3 — PÉNDULO + EFECTO K-M ======================

# ---------------------------------------------------------------------------
# OPCIÓN 2 — PÉNDULO SIMPLE (LINEAL VS NO LINEAL)
# ---------------------------------------------------------------------------
elif option == "Péndulo Simple (lineal vs no lineal)":

    st.header("Péndulo Simple — Comparación entre Modelo Lineal y No Lineal")

    st.sidebar.subheader("Parámetros del Péndulo")
    L = st.sidebar.number_input("Longitud L (m)", min_value=0.05, value=1.0, format="%.4f")
    theta0 = st.sidebar.number_input("Ángulo inicial θ0 (rad)", min_value=0.0, max_value=3.14, value=0.40)
    omega0 = st.sidebar.number_input("Velocidad angular inicial (rad/s)", value=0.0)
    tiempo = st.sidebar.slider("Tiempo total (s)", 2, 60, 15)
    npoints = st.sidebar.select_slider("Resolución (n puntos)", [300, 500, 1000, 2000], value=2000)

    st.markdown("""
### Explicación física  

Ecuaciones del péndulo:

#### Modelo Lineal (válido si θ ≪ 1 rad)
\[
\theta'' + \frac{g}{L}\theta = 0
\]

Solución:
\[
\theta(t) = \theta_0 \cos(\omega t)
\quad \text{donde} \quad 
\omega = \sqrt{\frac{g}{L}}
\]

#### Modelo No Lineal (general)
\[
\theta'' + \frac{g}{L}\sin(\theta) = 0
\]

El periodo aumenta con la amplitud.  
""")

    if run_button:

        t = np.linspace(0, tiempo, npoints)
        g = 9.81

        # cálculo numérico
        theta_lin, omega_lin, alpha_lin = pendulo_numeric(t, L, g, theta0, omega0, nonlinear=False)
        theta_nonlin, omega_nonlin, alpha_nonlin = pendulo_numeric(t, L, g, theta0, omega0, nonlinear=True)

        # ===============================================================
        # PLOT — ÁNGULOS
        # ===============================================================
        plot_multitrace(t, [
            {"y": theta_lin, "name": "θ(t) — Lineal"},
            {"y": theta_nonlin, "name": "θ(t) — No Lineal"}
        ], title="Comparación modelo lineal vs no lineal", ytitle="Ángulo (rad)")

        # ===============================================================
        # ANIMACIÓN — PÉNDULO
        # ===============================================================
        st.subheader("Animación del Péndulo")

        animate_trajectory_with_marker(
            t,
            theta_nonlin,
            y_label="Ángulo θ(t)",
            title="Animación — Péndulo No Lineal"
        )

        # ===============================================================
        # FÓRMULAS UTILIZADAS
        # ===============================================================
        st.markdown("""
# 📘 Fórmulas del Péndulo Simple

### **1) Modelo Lineal**
\[
\theta'' + \frac{g}{L}\theta = 0
\]

Período:
\[
T = 2\pi \sqrt{\frac{L}{g}}
\]

### **2) Modelo No Lineal**
\[
\theta'' + \frac{g}{L}\sin(\theta) = 0
\]

No tiene solución elemental → se usa integración numérica.

### **3) Energía del péndulo**
\[
E = m g L (1 - \cos\theta) + \frac{1}{2} m (L^2)\omega^2
\]
""")

        # ===============================================================
        # RECOMENDACIONES
        # ===============================================================
        st.markdown("""
# ⭐ Recomendaciones para el estudio del Péndulo

✔ Para ángulos pequeños (< 0.2 rad), usa el modelo lineal.  
✔ Para ángulos grandes, el periodo crece: **el modelo lineal ya no es válido**.  
✔ Entre más grande sea L, más lento será el movimiento.  
✔ Un péndulo no pierde energía (sin fricción) → el ángulo máximo se mantiene.  
""")

        # ===============================================================
        # RESULTADOS NUMÉRICOS
        # ===============================================================
        st.subheader("Resultados Numéricos")

        omega_lin_th = np.sqrt(g / L)

        st.write(f"Frecuencia lineal: ω = {omega_lin_th:.6f} rad/s")
        st.write(f"Período lineal: T = {2*np.pi/omega_lin_th:.6f} s")
        st.write(f"Ángulo máximo (lineal): {np.max(np.abs(theta_lin)):.4f} rad")
        st.write(f"Ángulo máximo (no lineal): {np.max(np.abs(theta_nonlin)):.4f} rad")


# ---------------------------------------------------------------------------
# OPCIÓN 3 — EFECTO DE k Y m EN EL PERÍODO
# ---------------------------------------------------------------------------
elif option == "Efecto de k y m en el período":

    st.header("Efecto de la Constante k y la Masa m en el Período del MAS")

    st.sidebar.subheader("Parámetros")
    m_val = st.sidebar.number_input("Masa m (kg)", min_value=0.01, value=1.0)
    k_val = st.sidebar.number_input("Constante k (N/m)", min_value=0.1, value=20.0)
    m_range = st.sidebar.slider("Rango de masa (kg)", 0.1, 20.0, (0.5, 10.0))
    k_range = st.sidebar.slider("Rango de k (N/m)", 1.0, 200.0, (10.0, 100.0))

    st.markdown("""
### Explicación Física

El período del MAS depende únicamente de m y k:

\[
T = 2\pi\sqrt{\frac{m}{k}}
\]

- Si **m aumenta**, T aumenta (movimiento más lento).  
- Si **k aumenta**, T disminuye (resorte más rígido → oscilaciones rápidas).  
""")

    if run_button:

        # período puntual
        T_val = 2 * np.pi * np.sqrt(m_val / k_val)
        w_val = np.sqrt(k_val / m_val)

        st.write(f"Período actual: **T = {T_val:.6f} s**")
        st.write(f"Frecuencia angular: **ω = {w_val:.6f} rad/s**")

        # ===============================================================
        # GRÁFICA T vs m (k fijo)
        # ===============================================================
        ms = np.linspace(m_range[0], m_range[1], 300)
        Ts_m = 2 * np.pi * np.sqrt(ms / k_val)

        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=ms, y=Ts_m, mode="lines"))
        fig1.update_layout(title="T vs m (k fijo)", xaxis_title="m (kg)", yaxis_title="T (s)")
        st.plotly_chart(fig1, use_container_width=True)

        # ===============================================================
        # GRÁFICA T vs k (m fijo)
        # ===============================================================
        ks = np.linspace(k_range[0], k_range[1], 300)
        Ts_k = 2 * np.pi * np.sqrt(m_val / ks)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=ks, y=Ts_k, mode="lines"))
        fig2.update_layout(title="T vs k (m fijo)", xaxis_title="k (N/m)", yaxis_title="T (s)")
        st.plotly_chart(fig2, use_container_width=True)

        # ===============================================================
        # FÓRMULAS UTILIZADAS
        # ===============================================================
        st.markdown("""
# 📘 Fórmulas utilizadas

\[
T = 2\pi\sqrt{\frac{m}{k}}
\quad\quad
\omega = \sqrt{\frac{k}{m}}
\]

- T crece como √m  
- T decrece como 1/√k  
""")

        # ===============================================================
        # RECOMENDACIONES
        # ===============================================================
        st.markdown("""
# ⭐ Recomendaciones

✔ Cambia m y observa cómo se estira el período.  
✔ Aumenta k para ver cómo el sistema se vuelve más rápido.  
✔ Esta fórmula es válida solo para MAS *ideal*, sin rozamiento.  
✔ Perfecto para estudiar resonancia en el caso forzado.  
""")

# ====================== FIN PARTE 3/4 ==========================================

# ====================== PARTE 4 — CASOS EXTENDIDOS ======================

# ---------------------------------------------------------------------------
# OPCIÓN 4 — CASOS EXTENDIDOS: AMORTIGUADO / FORZADO / SUPERPOSICIÓN
# ---------------------------------------------------------------------------

elif option == "CASOS EXTENDIDOS (Amortiguado / Forzado / Superposición)":

    st.header("Casos Extendidos — MAS Amortiguado, Forzado y Superposición")

    st.sidebar.subheader("Tipo de Sistema Extendido")
    ext_case = st.sidebar.selectbox("Selecciona caso:", [
        "MAS Amortiguado",
        "MAS Forzado",
        "Superposición de Oscilaciones"
    ])

    # ================================================================
    # MAS AMORTIGUADO
    # ================================================================
    if ext_case == "MAS Amortiguado":

        st.subheader("Oscilador Amortiguado")
        st.markdown("""
### Ecuación general

\[
m x'' + b x' + k x = 0
\]

El movimiento depende de:

\[
\gamma = \frac{b}{2m}, \quad \omega_0 = \sqrt{\frac{k}{m}}
\]

- Si γ < ω₀ → *subamortiguado* (oscila)  
- Si γ = ω₀ → *amortiguamiento crítico*  
- Si γ > ω₀ → *sobreamortiguado* (no oscila)  
""")

        # CONTROLES
        m = st.sidebar.number_input("Masa m (kg)", min_value=0.01, value=1.0)
        k = st.sidebar.number_input("Constante k (N/m)", min_value=0.1, value=20.0)
        b = st.sidebar.number_input("Amortiguamiento b (kg/s)", min_value=0.0, value=0.5)
        A = st.sidebar.number_input("Amplitud inicial A (m)", value=0.2)
        v0 = st.sidebar.number_input("Velocidad inicial v0 (m/s)", value=0.0)
        tiempo = st.sidebar.slider("Tiempo total (s)", 1, 100, 20)
        npoints = st.sidebar.select_slider("Resolución", [500, 1000, 2000, 4000], value=2000)

        if run_button:
            t = np.linspace(0, tiempo, npoints)
            x, v, a = masares_amortiguado_numeric(t, m, k, b, A, v0)

            # PLOT
            plot_multitrace(t, [
                {"y": x, "name": "x(t)"},
                {"y": v, "name": "v(t)"}
            ], title="MAS Amortiguado — Respuesta Temporal")

            # ENERGÍA
            plot_energy(t, x, v, m, k, "Energías — Amortiguado")

            # ANIMACIÓN
            st.subheader("Animación del Sistema Amortiguado")
            animate_trajectory_with_marker(t, x, "x(t)", "Animación — Oscilador Amortiguado")

            # FORMULAS
            st.markdown("""
# 📘 Fórmulas del MAS Amortiguado

Frecuencia natural sin amortiguamiento:
\[
\omega_0 = \sqrt{\frac{k}{m}}
\]

Coeficiente de amortiguamiento:
\[
\gamma = \frac{b}{2m}
\]

Frecuencia amortiguada (subamortiguado):
\[
\omega_d = \sqrt{\omega_0^2 - \gamma^2}
\]

Solución en ese caso:
\[
x(t) = A e^{-\gamma t}\cos(\omega_d t)
\]
""")

            # RECOMENDACIONES
            st.markdown("""
# ⭐ Recomendaciones

✔ b pequeño → movimiento oscilatorio.  
✔ b grande → el sistema deja de oscilar.  
✔ Observa cómo la energía decae con el tiempo.  
✔ Excelente caso para estudiar pérdidas por fricción.  
""")

            # RESULTADOS
            w0 = np.sqrt(k/m)
            gamma = b/(2*m)
            st.subheader("Resultados")

            if gamma < w0:
                wd = np.sqrt(w0*2 - gamma*2)
                st.write(f"Régimen: *Subamortiguado* — ωd = {wd:.4f} rad/s")
            elif np.isclose(gamma, w0):
                st.write("Régimen: *Amortiguamiento Crítico*")
            else:
                st.write("Régimen: *Sobreamortiguado*")


    # ================================================================
    # MAS FORZADO
    # ================================================================
    elif ext_case == "MAS Forzado":

        st.subheader("Oscilador Forzado")
        st.markdown("""
Ecuación:

\[
m x'' + b x' + k x = F_0 \cos(\omega_f t)
\]

Fenómenos importantes:

- *Resonancia:* máximo de amplitud cuando ωf ≈ ω0.  
- La energía puede crecer si el amortiguamiento es bajo.  
""")

        # CONTROLES
        m = st.sidebar.number_input("m (kg)", 0.01, 10.0, 1.0)
        k = st.sidebar.number_input("k (N/m)", 0.1, 200.0, 20.0)
        b = st.sidebar.number_input("b (kg/s)", 0.0, 5.0, 0.2)
        F0 = st.sidebar.number_input("Fuerza F0 (N)", 0.0, 20.0, 1.0)
        wf = st.sidebar.number_input("Frecuencia forzante ωf (rad/s)", 0.1, 20.0, 2.0)
        A0 = st.sidebar.number_input("Posición inicial (m)", value=0.0)
        v0 = st.sidebar.number_input("Velocidad inicial (m/s)", value=0.0)
        tiempo = st.sidebar.slider("Tiempo total (s)", 2, 200, 40)
        npoints = st.sidebar.select_slider("Resolución", [500, 1000, 2000, 4000], value=2000)

        if run_button:

            t = np.linspace(0, tiempo, npoints)
            x, v, a = masares_forzado_numeric(t, m, k, b, F0, wf, A0, v0)

            # PLOT
            plot_multitrace(t, [
                {"y": x, "name": "x(t)"},
                {"y": v, "name": "v(t)"}
            ], "MAS Forzado — Respuesta Temporal")

            # ENERGÍA
            plot_energy(t, x, v, m, k, "Energías — Sistema Forzado")

            # ANIMACIÓN
            st.subheader("Animación del Sistema Forzado")
            animate_trajectory_with_marker(t, x, "x(t)", "Animación — Oscilador Forzado")

            # FÓRMULAS
            st.markdown("""
# 📘 Fórmulas del MAS Forzado

\[
m x'' + b x' + k x = F_0 \cos(\omega_f t)
\]

Frecuencia natural:
\[
\omega_0 = \sqrt{\frac{k}{m}}
\]

Amplitud en régimen permanente:
\[
A(\omega_f) = \frac{F_0}{\sqrt{(k - m\omega_f^2)^2 + (b\omega_f)^2}}
\]

*Resonancia* ocurre cuando:
\[
\omega_f \approx \sqrt{\omega_0^2 - \gamma^2}
\]
""")

            # RECOMENDACIONES
            st.markdown("""
# ⭐ Recomendaciones

✔ Aumenta ωf para observar la resonancia.  
✔ Con b pequeño, la amplitud se dispara cerca de la resonancia.  
✔ Si b es alto, la resonancia se suaviza.  
✔ Compara energía con y sin forzamiento.  
""")

            # RESULTADOS
            w0 = np.sqrt(k/m)
            st.subheader("Resultados")
            st.write(f"Frecuencia natural ω0 = {w0:.4f} rad/s")


    # ================================================================
    # SUPERPOSICIÓN
    # ================================================================
    else:  # SUPERPOSICIÓN

        st.subheader("Superposición de Oscilaciones")
        st.markdown("""
Cualquier oscilación lineal puede construirse sumando ondas:

\[
y(t) = \sum A_i \cos(\omega_i t + \phi_i)
\]

Permite estudiar:

- Batidos  
- Interferencias  
- Señales complejas  
""")

        # CONTROLES DE 3 COMPONENTES
        components = []
        for i in range(1, 4):

            st.sidebar.markdown(f"### Componente {i}")

            ctype = st.sidebar.selectbox(f"Tipo {i}", ["Sinusoidal", "Amortiguada"], key=f"type{i}")
            A = st.sidebar.number_input(f"Amplitud A{i}", 0.0, 10.0, 1.0, key=f"A{i}")
            f = st.sidebar.number_input(f"Frecuencia f{i} (Hz)", 0.0, 10.0, 1.0, key=f"f{i}")
            phi = st.sidebar.number_input(f"Fase φ{i} (rad)", 0.0, 6.28, 0.0, key=f"phi{i}")
            offset = st.sidebar.number_input(f"Offset {i}", -10.0, 10.0, 0.0, key=f"off{i}")

            if ctype == "Sinusoidal":
                components.append({
                    "type": "sin",
                    "A": A,
                    "w": 2*np.pi*f,
                    "phi": phi,
                    "offset": offset
                })
            else:
                gamma = st.sidebar.number_input(f"gamma{i} (1/s)", 0.0, 5.0, 0.1, key=f"gam{i}")
                components.append({
                    "type": "damped",
                    "A": A,
                    "gamma": gamma,
                    "wd": 2*np.pi*f,
                    "phi": phi,
                    "offset": offset
                })

        tiempo = st.sidebar.slider("Tiempo total (s)", 1, 60, 15)
        npoints = st.sidebar.select_slider("Resolución", [300, 500, 1000, 2000], 1000)

        if run_button:
            t = np.linspace(0, tiempo, npoints)
            y = superposition(t, components)

            # PLOT
            plot_multitrace(t, [{"y": y, "name": "Señal resultante"}], "Superposición de Oscilaciones")

            # ANIMACIÓN
            st.subheader("Animación de la Superposición")
            animate_trajectory_with_marker(t, y, "y(t)", "Animación — Señal Resultante")

            # FÓRMULAS
            st.markdown("""
# 📘 Fórmulas de Superposición

\[
y(t) = \sum_i A_i \cos(\omega_i t + \phi_i)
\]

Caso amortiguado:
\[
y_i(t) = A_i e^{-\gamma_i t} \cos(\omega_i t + \phi_i)
\]
""")

            # RECOMENDACIONES
            st.markdown("""
# ⭐ Recomendaciones

✔ Prueba frecuencias muy cercanas → *batidos*.  
✔ Mezcla componentes amortiguados y no amortiguados.  
✔ Usa offsets para modelos de señales eléctricas.  
✔ Muy útil para estudiar Fourier.  
""")

# ====================== FIN PARTE 4/4 ==========================================
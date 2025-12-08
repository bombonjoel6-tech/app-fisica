# app.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="Simulador Térmico — Resultados y Fórmulas", layout="wide")
st.title("🌡️ Simulador Interactivo de Fenómenos Térmicos — Resultados numéricos y fórmulas")

# -----------------------------
# Sidebar - global options
# -----------------------------
plotly_theme_dark = st.sidebar.checkbox("Tema oscuro para gráficas (Plotly)", value=False)
anim_speed = st.sidebar.slider("Velocidad global (ms por frame)", 10, 1000, 120, step=10)
st.sidebar.markdown("---")
st.sidebar.write("Cada simulación muestra resultados numéricos y las fórmulas utilizadas.")

def plotly_layout(title="", xaxis_title="", yaxis_title=""):
    template = "plotly_dark" if plotly_theme_dark else "plotly"
    return dict(title=title, xaxis_title=xaxis_title, yaxis_title=yaxis_title, template=template)

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "⚖️ Equilibrio térmico",
    "📏 Conducción 1D",
    "🔁 Conversión de escalas",
    "🧪 Casos extendidos"
])

# =========================
# TAB 1: Equilibrio térmico
# =========================
with tab1:
    st.header("⚖️ Equilibrio térmico entre varios cuerpos")

    n = st.number_input("Número de cuerpos", min_value=2, max_value=8, value=2, step=1)
    cols = st.columns(3)
    masas, cs, temps = [], [], []
    for i in range(n):
        with cols[0]:
            masas.append(st.number_input(f"Masa m{i+1} (kg)", 0.001, 100.0, 1.0, key=f"m_{i}"))
        with cols[1]:
            cs.append(st.number_input(f"Calor específico c{i+1} (J/kg·°C)", 1.0, 10000.0, 4180.0, key=f"c_{i}"))
        with cols[2]:
            temps.append(st.number_input(f"T inicial T{i+1} (°C)", -200.0, 2000.0, 20.0 + i*5, key=f"T_{i}"))

    if st.button("Calcular temperatura final y mostrar resultados"):
        # compute Tf
        Q_total = sum(m * c * T for m, c, T in zip(masas, cs, temps))
        C_total = sum(m * c for m, c in zip(masas, cs))
        Tf = Q_total / C_total

        # Energies exchanged per body (positive = gain)
        Q_gain = [m * c * (Tf - T0) for m, c, T0 in zip(masas, cs, temps)]

        # table + csv
        df_eq = pd.DataFrame({
            "Cuerpo": [f"C{i+1}" for i in range(n)],
            "m (kg)": masas,
            "c (J/kg°C)": cs,
            "T0 (°C)": temps,
            "Q (J) ganancia": Q_gain
        })
        st.dataframe(df_eq)
        st.download_button("📥 Descargar tabla de equilibrio (CSV)", data=df_eq.to_csv(index=False).encode('utf-8'),
                           file_name="equilibrio.csv", mime="text/csv")

        # static plot
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df_eq["Cuerpo"], y=df_eq["T0 (°C)"], name="T inicial"))
        fig.add_trace(go.Scatter(x=df_eq["Cuerpo"], y=[Tf]*n, mode="lines", name="Tf"))
        fig.update_layout(**plotly_layout(title="Temperaturas: iniciales vs final"))
        st.plotly_chart(fig, use_container_width=True)

        # Results box (numeric)
        with st.container():
            st.subheader("📈 Resultados numéricos")
            st.write(f"- Temperatura final de equilibrio: **Tf = {Tf:.6f} °C**")
            st.write(f"- Calor total (sumatoria entradas) usado: **Σ m c (Tf - T0) = {sum(Q_gain):.6f} J** (debe ser ≈ 0 si signado)")
            for i, q in enumerate(Q_gain):
                st.write(f"  - Q_{i+1} (C{i+1}) = {q:.6f} J")
            st.write(f"- Capacidad térmica total C_total = Σ m c = {C_total:.6f} J/°C")

        # Formulas box
        with st.expander("📘 Fórmulas utilizadas (Equilibrio térmico)"):
            st.markdown(r"""
            - Conservación de energía (en un sistema aislado):
              \[
              \sum_i m_i c_i (T_f - T_{i,0}) = 0
              \]
            - Resolviendo para \(T_f\):
              \[
              T_f = \frac{\sum_i m_i c_i T_{i,0}}{\sum_i m_i c_i}
              \]
            - Calor ganado/cedido por cada cuerpo:
              \[
              Q_i = m_i c_i (T_f - T_{i,0})
              \]
            """)

        # Recommendations in real time (already computed)
        capcal = np.array([m*c for m,c in zip(masas, cs)])
        dominante = np.argmax(capcal) + 1
        if Tf > max(temps) + 1e-8:
            rec = "La temperatura final supera todas las iniciales — revisa entradas (posible error de datos)."
        elif Tf < min(temps) - 1e-8:
            rec = "La temperatura final es menor que todas las iniciales — revisa entradas (posible error de datos)."
        else:
            rec = (f"La temperatura final ({Tf:.2f} °C) está dominada por el cuerpo C{dominante} "
                   "con mayor capacidad calorífica (m·c). Ese cuerpo arrastra el equilibrio hacia su valor.")
        st.info(f"📌 Recomendación física (en tiempo real):\n{rec}\n\n"
                "Consejo: si quieres que otro cuerpo influya más, aumenta su masa o su calor específico.")

    # animation (plotly frames)
    if st.button("▶ Generar animación de relajación hacia Tf"):
        # if there is no valid input yet, we still attempt using the current lists
        Q_total = sum(m * c * T for m, c, T in zip(masas, cs, temps))
        C_total = sum(m * c for m, c, T in zip(masas, cs, temps)) if False else sum(m * c for m, c in zip(masas, cs))
        Tf = Q_total / C_total if C_total != 0 else np.nan
        steps = 60
        temps_arr = np.array(temps, dtype=float)
        frames = []
        for k in range(steps):
            temps_arr = temps_arr + 0.15 * (Tf - temps_arr)
            frames.append(go.Frame(data=[go.Bar(x=[f"C{i+1}" for i in range(n)], y=temps_arr.copy())]))

        fig = go.Figure(data=[go.Bar(x=[f"C{i+1}" for i in range(n)], y=temps)], frames=frames)
        fig.update_layout(**plotly_layout(title="Animación: evolución hacia equilibrio"))
        fig.update_layout(updatemenus=[{
            "type": "buttons",
            "buttons": [
                {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": anim_speed, "redraw": True}, "fromcurrent": True}]},
                {"label": "Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]}
            ],
            "x": 1.02, "y": 1.15
        }])
        st.plotly_chart(fig, use_container_width=True)

# =========================
# TAB 2: Conducción 1D
# =========================
with tab2:
    st.header("📏 Conducción de Calor en una Barra (1D)")

    L = st.number_input("Longitud de la barra (m)", min_value=0.01, max_value=10.0, value=1.0, key="L_1d")
    alpha = st.number_input("Difusividad térmica α (m²/s)", min_value=1e-7, max_value=1e-3, value=1e-5, format="%.1e", key="alpha_1d")
    N = st.slider("Nodos (N)", min_value=10, max_value=300, value=80, key="N_1d")
    T_left = st.number_input("Temperatura izquierda (°C)", value=100.0, key="Tleft_1d")
    T_right = st.number_input("Temperatura derecha (°C)", value=0.0, key="Tright_1d")
    steps = st.slider("Frames (pasos temporales)", min_value=10, max_value=500, value=120, key="steps_1d")

    st.markdown("Esquema explícito (∂T/∂t = α ∂²T/∂x²). Se elige dt seguro automáticamente.")

    if st.button("▶ Generar animación Conducción 1D"):
        dx = L / (N - 1)
        # choose dt according to stability guideline (explicit scheme)
        dt = min(0.4 * dx**2 / alpha, 0.01)
        x = np.linspace(0, L, N)
        T = np.linspace(T_left, T_right, N)  # initial linear profile
        frames = []
        for tstep in range(steps):
            Tn = T.copy()
            T[1:-1] = Tn[1:-1] + alpha * dt / dx**2 * (Tn[2:] - 2*Tn[1:-1] + Tn[:-2])
            frames.append(go.Frame(data=[go.Scatter(x=x, y=T.copy(), mode="lines")]))

        fig = go.Figure(data=[go.Scatter(x=x, y=frames[0].data[0].y if frames else T, mode="lines")], frames=frames)
        fig.update_layout(**plotly_layout(title="Conducción 1D — Evolución temporal", xaxis_title="x (m)", yaxis_title="T (°C)"))
        fig.update_layout(updatemenus=[{
            "type": "buttons",
            "buttons": [
                {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": anim_speed, "redraw": True}, "fromcurrent": True}]},
                {"label": "Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]}
            ],
            "x": 1.02, "y": 1.15
        }])
        st.plotly_chart(fig, use_container_width=True)

        # final profile and CSV
        final_profile = pd.DataFrame({"x (m)": x, "T (°C)": T})
        st.write("Perfil final (último frame):")
        st.dataframe(final_profile)
        st.download_button("📥 Descargar perfil 1D (CSV)", data=final_profile.to_csv(index=False).encode('utf-8'),
                           file_name="perfil_1d.csv", mime="text/csv")

        # Results numeric box
        with st.container():
            st.subheader("📈 Resultados numéricos")
            st.write(f"- Nodos: {N}, dx = {dx:.6f} m, dt usado ≈ {dt:.6e} s")
            st.write(f"- Temp. min (último frame): {float(final_profile['T (°C)'].min()):.6f} °C")
            st.write(f"- Temp. max (último frame): {float(final_profile['T (°C)'].max()):.6f} °C")
            st.write(f"- Gradiente inicial |T_left - T_right| = {abs(T_left - T_right):.6f} °C")
            st.write(f"- Gradiente final aproximado |T(0) - T(L)| = {abs(final_profile['T (°C)'].iloc[0] - final_profile['T (°C)'].iloc[-1]):.6f} °C")

        # Formulas used
        with st.expander("📘 Fórmulas utilizadas (Conducción 1D)"):
            st.markdown(r"""
            - Ecuación de calor (1D):
              \[
              \frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}
              \]
            - Esquema explícito finito (discretizado):
              \[
              T_i^{n+1} = T_i^{n} + \frac{\alpha \Delta t}{\Delta x^2} \left(T_{i+1}^n - 2T_i^n + T_{i-1}^n\right)
              \]
            - Criterio heurístico de estabilidad (para esquemas explícitos):
              \[
              \Delta t \lesssim \frac{\Delta x^2}{2\alpha}
              \]
            """)

        # Real-time recommendation based on gradients and alpha
        grad_initial = abs(T_left - T_right)
        grad_final = abs(final_profile["T (°C)"].iloc[0] - final_profile["T (°C)"].iloc[-1])
        if grad_final < grad_initial:
            rec = "El gradiente térmico se está suavizando: la difusión funciona correctamente; la barra tiende al estado estacionario."
        else:
            rec = "El perfil no se está suavizando: revisa dt o N (posible inestabilidad numérica)."
        if alpha > 5e-5:
            rec += " Alta difusividad → comportamiento similar a metales (conducción rápida)."
        else:
            rec += " Baja difusividad → comportamiento aislante (conducción lenta)."
        st.info(f"📌 Recomendación física (en tiempo real):\n{rec}")

# =========================
# TAB 3: Conversión de escalas
# =========================
with tab3:
    st.header("🔁 Conversión dinámica entre escalas de temperatura")
    escala = st.selectbox("Escala de entrada", ["°C", "K", "°F", "°R"])
    valor = st.number_input("Valor", -300.0, 2000.0, 25.0)

    def convertir(valor, escala):
        if escala == "°C":
            C = valor
        elif escala == "K":
            C = valor - 273.15
        elif escala == "°F":
            C = (valor - 32) * 5/9
        else:  # Rankine
            C = (valor - 491.67) * 5/9
        return {"°C": C, "K": C + 273.15, "°F": C * 9/5 + 32, "°R": (C + 273.15) * 9/5}

    if st.button("Convertir"):
        res = convertir(valor, escala)
        st.json(res)

        # Results numeric box
        with st.container():
            st.subheader("📈 Resultados numéricos")
            st.write(f"- Entrada: {valor} {escala}")
            st.write(f"- Equivalencias: °C = {res['°C']:.6f}, K = {res['K']:.6f}, °F = {res['°F']:.6f}, °R = {res['°R']:.6f}")

        with st.expander("📘 Fórmulas utilizadas (Conversión)"):
            st.markdown(r"""
            - Celsius a Kelvin: \(K = C + 273.15\)  
            - Celsius a Fahrenheit: \(F = \frac{9}{5}C + 32\)  
            - Kelvin a Rankine: \(R = \frac{9}{5}K\)  
            - Para convertir desde otra escala, primero pase a Celsius y luego use las fórmulas anteriores.
            """)

        # real-time recommendation
        if escala == "K":
            rec = "Estás trabajando en Kelvin: ideal para análisis termodinámico (escala absoluta)."
        elif escala == "°F":
            rec = "Fahrenheit: útil en aplicaciones prácticas (EE. UU.), menos común en cálculos científicos."
        elif escala == "°R":
            rec = "Rankine: escala absoluta en unidades imperiales; equivalente a Kelvin pero con factor 9/5."
        else:
            rec = "Celsius: práctica para mediciones cotidianas; para energía use Kelvin."
        st.info(f"📌 Recomendación física (en tiempo real):\n{rec}")

# =========================
# TAB 4: Casos extendidos
# =========================
with tab4:
    st.header("🧪 Casos extendidos — 2D y cambios de fase")
    choice = st.selectbox("Selecciona caso extendido:", [
        "Mezcla con cambio de fase (fusión)",
        "Calor total en procesos por etapas (calentamiento–fusión–ebullición)",
        "Conducción 2D simplificada (placa con bordes)"
    ])

    # ---------- Cambio de fase ----------
    if choice == "Mezcla con cambio de fase (fusión)":
        st.subheader("Mezcla / Fusión — Curva Temperatura vs Energía")
        mat_mass = st.number_input("Masa (kg)", 0.1, 10.0, 1.0)
        c_mat = st.number_input("c (J/kg·°C)", 100.0, 5000.0, 4180.0)
        Lf = st.number_input("Calor latente Lf (J/kg)", 1e3, 3e6, 334000.0)
        T_init = st.number_input("Temperatura inicial (°C)", -50.0, 200.0, -10.0)
        T_fuse = st.number_input("Punto de fusión (°C)", -20.0, 200.0, 0.0)
        T_final = st.number_input("Temperatura final (°C)", -50.0, 300.0, 50.0)

        if st.button("▶ Generar animación cambio de fase"):
            temps = []
            Qs = []
            # heating to fusion
            pre = np.linspace(T_init, T_fuse, 40)
            for tval in pre:
                temps.append(tval)
                Qs.append(mat_mass * c_mat * (tval - T_init))
            # meseta (latent)
            for i in range(30):
                temps.append(T_fuse)
                Qs.append(Qs[-1] + mat_mass * Lf * (i+1)/30.0)
            # post-fusion heating
            post = np.linspace(T_fuse, T_final, 40)
            for tval in post:
                temps.append(tval)
                Qs.append(Qs[-1] + mat_mass * c_mat * (tval - T_fuse))

            frames = [go.Frame(data=[go.Scatter(x=Qs[:i+1], y=temps[:i+1], mode="lines+markers")]) for i in range(len(temps))]
            fig = go.Figure(data=[go.Scatter(x=[0], y=[T_init])], frames=frames)
            fig.update_layout(**plotly_layout(title="Cambio de fase — Temperatura vs Energía"))
            fig.update_layout(updatemenus=[{
                "type": "buttons",
                "buttons": [
                    {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": anim_speed, "redraw": True}, "fromcurrent": True}]},
                    {"label": "Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]}
                ],
                "x": 1.02, "y": 1.15
            }])
            st.plotly_chart(fig, use_container_width=True)

            Q1 = mat_mass * c_mat * max(0.0, (T_fuse - T_init))
            Q2 = mat_mass * Lf
            Q3 = mat_mass * c_mat * max(0.0, (T_final - T_fuse))
            Qtot = Q1 + Q2 + Q3
            st.write(f"Calor total aproximado Q = {Qtot:.2f} J")
            df_q = pd.DataFrame({"Etapa": ["Calentamiento","Fusión","Calentamiento final"], "Q (J)": [Q1, Q2, Q3]})
            st.download_button("📥 Descargar desglose Q (CSV)", data=df_q.to_csv(index=False).encode('utf-8'),
                               file_name="cambio_fase_desglose.csv", mime="text/csv")

            # numeric results box
            with st.container():
                st.subheader("📈 Resultados numéricos")
                st.write(f"- Q (calentamiento inicial) = {Q1:.6f} J")
                st.write(f"- Q (calor latente) = {Q2:.6f} J")
                st.write(f"- Q (calentamiento final) = {Q3:.6f} J")
                st.write(f"- Q total aproximado = {Qtot:.6f} J")

            # formulas used
            with st.expander("📘 Fórmulas utilizadas (Cambio de fase)"):
                st.markdown(r"""
                - Calor sensible (antes/ después de la fase):
                  \[
                  Q = m c \Delta T
                  \]
                - Calor latente (fase):
                  \[
                  Q_{lat} = m L_f
                  \]
                - Energía total (etapas):
                  \[
                  Q_{total} = m c (T_{fus} - T_i) + m L_f + m c (T_f - T_{fus})
                  \]
                """)

            # recommendation (real-time)
            if T_final > T_fuse:
                rec = ("Se observa la típica meseta: durante la fusión la energía no eleva la temperatura, "
                       "sino que se usa como calor latente.")
            else:
                rec = "No se alcanza la temperatura de fusión completa; no hay meseta extendida."
            if Lf > 2e5:
                rec += " Material con alto calor latente: cambio de fase exige mucha energía."
            else:
                rec += " Calor latente moderado: transición requiere menos energía."
            st.info(f"📌 Recomendación física (en tiempo real):\n{rec}")

    # ---------- Calor por etapas ----------
    elif choice == "Calor total en procesos por etapas (calentamiento–fusión–ebullición)":
        st.subheader("Calor total en proceso por etapas")
        m = st.number_input("Masa (kg)", 0.1, 10.0, 1.0)
        c_solid = st.number_input("c (sólido) J/kg·°C", 100.0, 5000.0, 2100.0)
        c_liquid = st.number_input("c (líquido) J/kg·°C", 100.0, 5000.0, 4180.0)
        Lf = st.number_input("Lf (J/kg) - fusión", 1e3, 3e6, 334000.0)
        Lv = st.number_input("Lv (J/kg) - vaporización", 1e4, 3e7, 2256000.0)
        Ti = st.number_input("T inicial (°C)", -50.0, 200.0, -10.0)
        Tm = st.number_input("T fusión (°C)", -20.0, 200.0, 0.0)
        Tb = st.number_input("T ebullición (°C)", 50.0, 400.0, 100.0)
        Tf = st.number_input("T final (°C)", Tb, 500.0, 150.0)

        if st.button("Calcular Q total por etapas"):
            Q_steps = []
            # heating solid to fusion
            q1 = m * c_solid * max(0, Tm - Ti)
            Q_steps.append(("Calentamiento sólido", q1))
            # fusion
            q2 = m * Lf
            Q_steps.append(("Fusión", q2))
            # heating liquid to boiling
            q3 = m * c_liquid * max(0, Tb - Tm)
            Q_steps.append(("Calentamiento líquido", q3))
            # vaporization
            q4 = m * Lv
            Q_steps.append(("Ebullición", q4))
            # heating vapor to Tf (approx)
            q5 = m * c_liquid * max(0, Tf - Tb)
            Q_steps.append(("Calentamiento vapor", q5))

            Q_total = sum(q for _, q in Q_steps)
            st.success(f"Calor total aproximado Q = {Q_total:.2f} J")
            df_steps = pd.DataFrame({"Etapa": [s for s,_ in Q_steps], "Q (J)": [q for _,q in Q_steps]})
            st.dataframe(df_steps)
            st.download_button("📥 Descargar Q por etapas (CSV)", data=df_steps.to_csv(index=False).encode('utf-8'),
                               file_name="Q_etapas.csv", mime="text/csv")

            # numeric results
            with st.container():
                st.subheader("📈 Resultados numéricos")
                for name, q in Q_steps:
                    st.write(f"- {name}: Q = {q:.6f} J")
                st.write(f"- Q total aproximado = {Q_total:.6f} J")

            # formulas used
            with st.expander("📘 Fórmulas utilizadas (Procesos por etapas)"):
                st.markdown(r"""
                - Calor sensible:
                  \[
                  Q = m c \Delta T
                  \]
                - Calor latente:
                  \[
                  Q_{lat} = m L
                  \]
                - Energía total: suma de etapas
                  \[
                  Q_{total} = \sum_i Q_i
                  \]
                """)

            # recommendation
            dominant = max(Q_steps, key=lambda s: s[1])
            rec = (f"La etapa que más energia demanda es '{dominant[0]}' con Q≈{dominant[1]:.2f} J. "
                   "Usualmente los calores latentes dominan el presupuesto energético.")
            st.info(f"📌 Recomendación física (en tiempo real):\n{rec}")

    # ---------- Conducción 2D ----------
    else:
        st.subheader("Conducción 2D simplificada — Placa con bordes a distintas temperaturas")
        nx = st.slider("Nodos en x", 10, 120, 40)
        ny = st.slider("Nodos en y", 10, 120, 40)
        alpha2 = st.number_input("Difusividad α (m²/s)", 1e-7, 1e-3, 1e-5, format="%.1e")
        dt = st.number_input("dt (s por paso)", 1e-5, 1.0, 0.01, format="%.5f")
        steps2d = st.slider("Frames (pasos)", 5, 400, 80)
        T_init = st.number_input("T interior inicial (°C)", value=20.0)
        T_top = st.number_input("T borde superior (°C)", value=100.0)
        T_bottom = st.number_input("T borde inferior (°C)", value=0.0)
        T_left = st.number_input("T borde izquierdo (°C)", value=75.0)
        T_right = st.number_input("T borde derecho (°C)", value=25.0)

        if st.button("▶ Generar animación 2D"):
            T = np.ones((ny, nx)) * T_init
            T[0, :] = T_top
            T[-1, :] = T_bottom
            T[:, 0] = T_left
            T[:, -1] = T_right
            frames = []
            dx = dy = 1.0
            for s in range(steps2d):
                Tn = T.copy()
                T[1:-1, 1:-1] = Tn[1:-1, 1:-1] + alpha2 * dt * (
                    (Tn[2:, 1:-1] - 2*Tn[1:-1, 1:-1] + Tn[:-2, 1:-1]) / dy**2 +
                    (Tn[1:-1, 2:] - 2*Tn[1:-1, 1:-1] + Tn[1:-1, :-2]) / dx**2
                )
                T[0, :] = T_top
                T[-1, :] = T_bottom
                T[:, 0] = T_left
                T[:, -1] = T_right
                frames.append(go.Frame(data=[go.Heatmap(z=T.copy())]))

            fig = go.Figure(data=[go.Heatmap(z=frames[0].data[0].z if frames else T)], frames=frames)
            fig.update_layout(**plotly_layout(title="Conducción 2D — Placa (animada)"))
            fig.update_layout(updatemenus=[{
                "type": "buttons",
                "buttons": [
                    {"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": anim_speed, "redraw": True}, "fromcurrent": True}]},
                    {"label": "Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]}
                ],
                "x": 1.02, "y": 1.15
            }])
            st.plotly_chart(fig, use_container_width=True)

            # final matrix download
            df2d = pd.DataFrame(T)
            st.download_button("📥 Descargar matriz 2D final (CSV)", data=df2d.to_csv(index=False).encode('utf-8'),
                               file_name="placa_final.csv", mime="text/csv")

            # numeric results
            with st.container():
                st.subheader("📈 Resultados numéricos")
                st.write(f"- Tamaño placa: {ny} x {nx} nodos")
                st.write(f"- Temp min final: {float(np.min(T)):.6f} °C")
                st.write(f"- Temp max final: {float(np.max(T)):.6f} °C")
                st.write(f"- Promedio final: {float(np.mean(T)):.6f} °C")

            # formulas used
            with st.expander("📘 Fórmulas utilizadas (Conducción 2D)"):
                st.markdown(r"""
                - Ecuación de calor (2D):
                  \[
                  \frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right)
                  \]
                - Esquema explícito discreto (interior):
                  \[
                  T_{i,j}^{n+1} = T_{i,j}^n + \alpha \Delta t \left(\frac{T_{i+1,j}^n - 2T_{i,j}^n + T_{i-1,j}^n}{\Delta x^2} + \frac{T_{i,j+1}^n - 2T_{i,j}^n + T_{i,j-1}^n}{\Delta y^2}\right)
                  \]
                - Para estabilidad, Δt debe ser pequeño (depende de Δx, Δy y α).
                """)

            # recommendation
            grad_sum = abs(T_top - T_bottom) + abs(T_left - T_right)
            if grad_sum > 150:
                rec = "Gradientes fuertes en los bordes → difusión rápida y cambios marcados en la placa."
            else:
                rec = "Gradientes moderados → evolución suave hacia estado estacionario."
            if alpha2 > 5e-5:
                rec += " Alta difusividad: material conductor térmico."
            else:
                rec += " Baja difusividad: material con comportamiento aislante."
            st.info(f"📌 Recomendación física (en tiempo real):\n{rec}")

# -----------------------------
# Sidebar summary & final
# -----------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("📌 Resumen de recomendaciones (rápido)")
st.sidebar.write("- Use Kelvin para cálculos termodinámicos.\n- Mantenga dt pequeño para estabilidad explícita.\n- Aumente resolución para mayor realismo (más CPU requerido).")

with st.expander("📊 Resultados finales y conclusiones"):
    st.markdown("""
    ## Resultados y conclusiones
    - **Equilibrio térmico:** Temperatura final calculada y cuerpo dominante identificado.
    - **Conducción 1D:** Perfil temporal y estado estacionario alcanzable.
    - **Cambio de fase:** Meseta térmica y desglose energético (Q por etapas).
    - **Conducción 2D:** Mapa térmico con influencia de bordes y difusividad.
    """)

st.write("Hecho — modifica parámetros y pulsa los botones correspondientes para ver los resultados numéricos y las fórmulas utilizadas en cada caso.")

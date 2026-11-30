import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons

from math_utils import *
from physics import *


def ejecutar_dashboard():
    # ==========================================================================
    # 1. DATOS DE PARTIDA DE TELEMETRÍA (TEMA 4)
    # ==========================================================================
    rng = np.random.default_rng(42)

    params_masa = np.array([18.5, 75000 * 9.81, 13600000.0, 0.0])
    matriz_geometria = np.array([
        [1.0, 1.0, 1.0],
        [3.2, 20.1, 20.1],
        [0.0, -4.5, 4.5],
    ])
    b = params_masa[1:]

    x_ils = np.linspace(-10000, -500, 200)
    sigma_ils = 8.0
    h_ils = 0.0524 * np.abs(x_ils) + 15.0 + rng.normal(0.0, sigma_ils, size=x_ils.shape)

    altitudes_viento = np.array([0, 50, 100, 200, 500, 1000], dtype=float)
    velocidad_viento = np.array([2.1, 4.5, 7.2, 8.5, 12.0, 15.3], dtype=float)

    tiempo_frenado = np.linspace(0, 35, 1000)
    velocidad_frenado = 70.0 * np.exp(-0.04 * tiempo_frenado) - 1.2 * tiempo_frenado
    velocidad_frenado[velocidad_frenado < 0] = 0.0

    # ==========================================================================
    # 2. EJECUCIÓN DE CÁLCULOS NUMÉRICOS
    # ==========================================================================
    R_m, R_pi, R_pd = Gauss_numpy(matriz_geometria, b)

    m_ils, n_ils = my_regression(x_ils, h_ils)
    gamma_deg = calcular_gamma_deg(m_ils)
    h_ils_recta = m_ils * x_ils + n_ils

    altitud_dh = 60.0
    v_viento_dh = calcular_viento_altura_decision(altitudes_viento, velocidad_viento, altitud_dh)

    v_taxi = 15.0
    t_taxi, _ = calcular_tiempo_rodaje(v_taxi=v_taxi, t0=10.0)

    aceleracion_frenado, info_desacel = calcular_perfil_desaceleracion(tiempo_frenado, velocidad_frenado)
    desacel_max = info_desacel["desaceleracion_max"]
    limite_confort = info_desacel["limite_confort"]

    distancia_pista_m, _ = calcular_distancia_frenado(tiempo_frenado, velocidad_frenado)

    # ==========================================================================
    # 3. INTERFAZ GRÁFICA INTERACTIVA (DASHBOARD MATPLOTLIB)
    # ==========================================================================
    fig = plt.figure(figsize=(13.5, 7.6))
    fig.suptitle(
        "DASHBOARD DE TELEMETRÍA: SENDA DE ATERRIZAJE Y DINÁMICA DE FRENADO",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )

    ax_radio = plt.axes([0.025, 0.64, 0.23, 0.23], facecolor="#f4f6f9")
    ax_radio.set_title("Fase de Maniobra", fontsize=10, fontweight="bold", pad=8)
    radio = RadioButtons(ax_radio, ("Aproximación", "Atmósfera", "Frenado"), active=0)

    ax_texto = plt.axes([0.025, 0.08, 0.23, 0.52], facecolor="#f8f9fa")
    ax_texto.set_xticks([])
    ax_texto.set_yticks([])
    ax_texto.set_title("Resultados Numéricos", fontsize=10, fontweight="bold", pad=8)
    texto_panel = ax_texto.text(
        0.04,
        0.96,
        "",
        transform=ax_texto.transAxes,
        fontsize=8.6,
        verticalalignment="top",
        family="monospace",
    )

    ax_main = plt.axes([0.32, 0.12, 0.64, 0.76])
    ax_fren_vel = plt.axes([0.32, 0.54, 0.64, 0.34])
    ax_fren_acc = plt.axes([0.32, 0.12, 0.64, 0.34], sharex=ax_fren_vel)

    bloque_cargas = (
        "REPARTO DE CARGAS (Ax=b)\n"
        f"• R_morro: {R_m/1000:6.2f} kN\n"
        f"• R_p_izq: {R_pi/1000:6.2f} kN\n"
        f"• R_p_der: {R_pd/1000:6.2f} kN\n"
        "-------------------------\n"
    )

    def dibujar_aproximacion():
        ax_main.clear()
        ax_main.scatter(x_ils, h_ils, s=14, alpha=0.55, color="#4a7c9b", label="Telemetría Radar ILS")
        ax_main.plot(
            x_ils,
            h_ils_recta,
            color="#d9534f",
            linewidth=2.2,
            label=f"Regresión Lineal (γ = {abs(gamma_deg):.2f}°)",
        )
        ax_main.set_title("Calibración de Senda de Planeo ILS (h = m·x + n)", fontsize=11, fontweight="bold")
        ax_main.set_xlabel("Distancia horizontal a umbral de pista x [m]")
        ax_main.set_ylabel("Altitud h [m]")
        ax_main.grid(True, linestyle="--", alpha=0.4)
        ax_main.legend(loc="upper right")

        texto_panel.set_text(
            bloque_cargas
            + "FASE: APROXIMACIÓN ILS\n"
            + f"• Pendiente: {m_ils:.5f}\n"
            + f"• Ordenada:  {n_ils:6.2f} m\n"
            + f"• Ángulo γ:  {abs(gamma_deg):6.2f}°\n"
            + "• Ref. OACI:   3.00°"
        )

    def dibujar_atmosfera():
        ax_main.clear()
        alt_fina = np.linspace(altitudes_viento[0], altitudes_viento[-1], 300)
        v_fina = np.interp(alt_fina, altitudes_viento, velocidad_viento)

        ax_main.plot(velocidad_viento, altitudes_viento, "o--", color="#2b5c8f", label="Datos medidos capa límite")
        ax_main.plot(v_fina, alt_fina, "-", color="#5bc0de", alpha=0.7, label="Perfil interpolado 1D")
        ax_main.scatter(
            [v_viento_dh],
            [altitud_dh],
            color="red",
            s=95,
            zorder=5,
            label=f"DH = {altitud_dh:.0f} m ({v_viento_dh:.2f} m/s)",
        )
        ax_main.axhline(altitud_dh, color="red", linestyle=":", alpha=0.6)
        ax_main.set_title("Perfil Vertical de Viento Cruzado y Altitud de Decisión (DH)", fontsize=11, fontweight="bold")
        ax_main.set_xlabel("Velocidad del viento cruzado [m/s]")
        ax_main.set_ylabel("Altitud sobre pista [m]")
        ax_main.grid(True, linestyle="--", alpha=0.4)
        ax_main.legend(loc="lower right")

        texto_panel.set_text(
            bloque_cargas
            + "FASE: ATMÓSFERA (DH)\n"
            + f"• Altitud DH:{altitud_dh:6.1f} m\n"
            + f"• Viento DH: {v_viento_dh:6.2f} m/s\n"
            + f"• En nudos:  {v_viento_dh * 1.94384:6.2f} kt\n"
            + "• Estado:    DENTRO DE LÍMITE"
        )

    def dibujar_frenado():
        ax_fren_vel.clear()
        ax_fren_acc.clear()

        ax_fren_vel.plot(tiempo_frenado, velocidad_frenado, color="#1f77b4", linewidth=2, label="Velocidad V(t) [m/s]")
        ax_fren_vel.fill_between(
            tiempo_frenado,
            0,
            velocidad_frenado,
            color="#1f77b4",
            alpha=0.18,
            label=f"Distancia frenado S = {distancia_pista_m:.1f} m",
        )
        ax_fren_vel.axvline(
            t_taxi,
            color="#d9534f",
            linestyle="--",
            linewidth=1.6,
            label=f"t_taxi = {t_taxi:.2f} s (V = {v_taxi:.1f} m/s)",
        )
        ax_fren_vel.scatter([t_taxi], [v_taxi], color="#d9534f", s=65, zorder=5)
        ax_fren_vel.set_title("Dinámica de Frenado: Velocidad, Distancia y Desaceleración", fontsize=11, fontweight="bold")
        ax_fren_vel.set_ylabel("Velocidad V [m/s]")
        ax_fren_vel.grid(True, linestyle="--", alpha=0.4)
        ax_fren_vel.legend(loc="upper right", fontsize=8.5)

        ax_fren_acc.plot(tiempo_frenado, aceleracion_frenado, color="#2ca02c", linewidth=2, label="Aceleración a(t) = dV/dt [m/s²]")
        ax_fren_acc.axhline(
            -limite_confort,
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.6,
            label=f"Límite confort (-0.3g = -{limite_confort:.2f} m/s²)",
        )
        ax_fren_acc.axvline(t_taxi, color="#d9534f", linestyle="--", linewidth=1.2, alpha=0.7)
        ax_fren_acc.set_xlabel("Tiempo desde touchdown t [s]")
        ax_fren_acc.set_ylabel("Aceleración a [m/s²]")
        ax_fren_acc.grid(True, linestyle="--", alpha=0.4)
        ax_fren_acc.legend(loc="lower right", fontsize=8.5)

        texto_panel.set_text(
            bloque_cargas
            + "FASE: FRENADO EN PISTA\n"
            + f"• V_taxi:   {v_taxi:5.1f} m/s\n"
            + f"• t_taxi:   {t_taxi:5.2f} s\n"
            + f"• Frenado:  {distancia_pista_m:6.1f} m\n"
            + f"• a_max:    {desacel_max:5.2f} m/s²"
        )

    def actualizar_vista(etiqueta):
        es_aprox = etiqueta == "Aproximación"
        es_atmos = etiqueta == "Atmósfera"
        es_frenado = etiqueta == "Frenado"

        ax_main.set_visible(not es_frenado)
        ax_fren_vel.set_visible(es_frenado)
        ax_fren_acc.set_visible(es_frenado)

        if es_aprox:
            dibujar_aproximacion()
        elif es_atmos:
            dibujar_atmosfera()
        elif es_frenado:
            dibujar_frenado()

        fig.canvas.draw_idle()

    fig._radio_widget = radio
    radio.on_clicked(actualizar_vista)

    actualizar_vista("Aproximación")
    fig.canvas.draw()
    plt.show()
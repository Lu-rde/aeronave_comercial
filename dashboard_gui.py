import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

from math_utils import *
from physics import *
from datos import *


def ejecutar_dashboard():

    # ==========================================================================
    # 1. EJECUCIÓN DE CÁLCULOS NUMÉRICOS
    # ==========================================================================
    R_m, R_pi, R_pd = Gauss_numpy(matriz_geometria, b)

    h_ils_actual = h_ils.copy()
    m_ils, n_ils = my_regression(x_ils, h_ils_actual)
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
    # 2. INTERFAZ GRÁFICA INTERACTIVA (DASHBOARD MATPLOTLIB)
    # ==========================================================================
    plt.rcParams["font.size"] = 15
    plt.rcParams["axes.labelsize"] = 16
    plt.rcParams["axes.titlesize"] = 17
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14
    plt.rcParams["legend.fontsize"] = 14

    fig = plt.figure(figsize=(16.0, 9.2))
    fig.suptitle(
        "DASHBOARD DE TELEMETRÍA: SENDA DE ATERRIZAJE Y DINÁMICA DE FRENADO",
        fontsize=20,
        fontweight="bold",
        y=0.96,
    )

    ax_radio = plt.axes([0.015, 0.64, 0.31, 0.24], facecolor="#f4f6f9")
    ax_radio.set_title("Fase de Maniobra", fontsize=16, fontweight="bold", pad=10)
    radio = RadioButtons(
        ax_radio,
        ("Aproximación", "Atmósfera", "Velocidad", "Desaceleración"),
        active=0,
    )
    for label in radio.labels:
        label.set_fontsize(15)
        label.set_fontweight("bold")

    ax_texto = plt.axes([0.015, 0.12, 0.31, 0.48], facecolor="#f8f9fa")
    ax_texto.set_xticks([])
    ax_texto.set_yticks([])
    ax_texto.set_title("Resultados Numéricos", fontsize=16, fontweight="bold", pad=10)
    texto_panel = ax_texto.text(
        0.03,
        0.96,
        "",
        transform=ax_texto.transAxes,
        fontsize=16.5,
        verticalalignment="top",
        family="monospace",
    )

    ax_main = plt.axes([0.39, 0.18, 0.58, 0.68])

    bloque_cargas = (
        "REPARTO DE CARGAS (Ax=b)\n"
        f"• R_morro: {R_m/1000:6.2f} kN\n"
        f"• R_p_izq: {R_pi/1000:6.2f} kN\n"
        f"• R_p_der: {R_pd/1000:6.2f} kN\n"
        "-----------------------------\n"
    )

    def dibujar_aproximacion():
        ax_main.clear()
        ax_main.scatter(x_ils, h_ils_actual, s=28, alpha=0.55, color="#4a7c9b", label="Telemetría Radar ILS")
        ax_main.plot(
            x_ils,
            h_ils_recta,
            color="#d9534f",
            linewidth=3.0,
            label=f"Regresión Lineal (γ = {abs(gamma_deg):.2f}°)",
        )
        ax_main.set_title("Calibración de Senda de Planeo ILS (h = m·x + n)", fontsize=17, fontweight="bold")
        ax_main.set_xlabel("Distancia horizontal a umbral de pista x [m]", fontsize=15.5)
        ax_main.set_ylabel("Altitud h [m]", fontsize=15.5)
        ax_main.tick_params(axis="both", labelsize=14)
        ax_main.grid(True, linestyle="--", alpha=0.4)
        ax_main.legend(loc="upper right", fontsize=14)

        texto_panel.set_fontsize(16.5)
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

        ax_main.plot(velocidad_viento, altitudes_viento, "o--", linewidth=2.5, markersize=9, color="#2b5c8f", label="Datos medidos capa límite")
        ax_main.plot(v_fina, alt_fina, "-", linewidth=2.8, color="#5bc0de", alpha=0.7, label="Perfil interpolado 1D")
        ax_main.scatter(
            [v_viento_dh],
            [altitud_dh],
            color="red",
            s=150,
            zorder=5,
            label=f"DH = {altitud_dh:.0f} m ({v_viento_dh:.2f} m/s)",
        )
        ax_main.axhline(altitud_dh, color="red", linestyle=":", linewidth=2.0, alpha=0.6)
        ax_main.set_title("Perfil Vertical de Viento Cruzado y Altitud de Decisión (DH)", fontsize=17, fontweight="bold")
        ax_main.set_xlabel("Velocidad del viento cruzado [m/s]", fontsize=15.5)
        ax_main.set_ylabel("Altitud sobre pista [m]", fontsize=15.5)
        ax_main.tick_params(axis="both", labelsize=14)
        ax_main.grid(True, linestyle="--", alpha=0.4)
        ax_main.legend(loc="lower right", fontsize=14)

        texto_panel.set_fontsize(16.5)
        texto_panel.set_text(
            bloque_cargas
            + "FASE: ATMÓSFERA (DH)\n"
            + f"• Altitud DH:{altitud_dh:6.1f} m\n"
            + f"• Viento DH: {v_viento_dh:6.2f} m/s\n"
            + f"• En nudos:  {v_viento_dh * 1.94384:6.2f} kt\n"
            + "• Estado:    DENTRO DE LÍMITE"
        )

    def dibujar_velocidad():
        ax_main.clear()
        ax_main.plot(tiempo_frenado, velocidad_frenado, color="#1f77b4", linewidth=3.0, label="Velocidad V(t) [m/s]")
        ax_main.fill_between(
            tiempo_frenado,
            0,
            velocidad_frenado,
            color="#1f77b4",
            alpha=0.18,
            label=f"Distancia frenado S = {distancia_pista_m:.1f} m",
        )
        ax_main.axvline(
            t_taxi,
            color="#d9534f",
            linestyle="--",
            linewidth=2.2,
            label=f"t_taxi = {t_taxi:.2f} s (V = {v_taxi:.1f} m/s)",
        )
        ax_main.scatter([t_taxi], [v_taxi], color="#d9534f", s=110, zorder=5)
        ax_main.set_title("Dinámica de Frenado: Velocidad y Distancia en Pista", fontsize=17, fontweight="bold")
        ax_main.set_xlabel("Tiempo desde touchdown t [s]", fontsize=15.5)
        ax_main.set_ylabel("Velocidad V [m/s]", fontsize=15.5)
        ax_main.tick_params(axis="both", labelsize=14)
        ax_main.grid(True, linestyle="--", alpha=0.4)
        ax_main.legend(loc="upper right", fontsize=14)

        texto_panel.set_fontsize(16.5)
        texto_panel.set_text(
            bloque_cargas
            + "FASE: VELOCIDAD Y DISTANCIA\n"
            + f"• V_taxi:   {v_taxi:5.1f} m/s\n"
            + f"• t_taxi:   {t_taxi:5.2f} s\n"
            + f"• Frenado:  {distancia_pista_m:6.1f} m\n"
            + f"• a_max:    {desacel_max:5.2f} m/s²"
        )

    def dibujar_desaceleracion():
        ax_main.clear()
        ax_main.plot(tiempo_frenado, aceleracion_frenado, color="#2ca02c", linewidth=3.0, label="Aceleración a(t) = dV/dt [m/s²]")
        ax_main.axhline(
            -limite_confort,
            color="#ff7f0e",
            linestyle="--",
            linewidth=2.2,
            label=f"Límite confort (-0.3g = -{limite_confort:.2f} m/s²)",
        )
        ax_main.axvline(t_taxi, color="#d9534f", linestyle="--", linewidth=2.0, alpha=0.75, label=f"t_taxi = {t_taxi:.2f} s")
        ax_main.set_title("Dinámica de Frenado: Perfil de Desaceleración", fontsize=17, fontweight="bold")
        ax_main.set_xlabel("Tiempo desde touchdown t [s]", fontsize=15.5)
        ax_main.set_ylabel("Aceleración a [m/s²]", fontsize=15.5)
        ax_main.tick_params(axis="both", labelsize=14)
        ax_main.grid(True, linestyle="--", alpha=0.4)
        ax_main.legend(loc="lower right", fontsize=14)

        texto_panel.set_fontsize(16.5)
        texto_panel.set_text(
            bloque_cargas
            + "FASE: DESACELERACIÓN\n"
            + f"• V_taxi:   {v_taxi:5.1f} m/s\n"
            + f"• t_taxi:   {t_taxi:5.2f} s\n"
            + f"• Frenado:  {distancia_pista_m:6.1f} m\n"
            + f"• a_max:    {desacel_max:5.2f} m/s²"
        )

    # ==========================================================================
    # 3. SLIDER ADAPTADO A CADA VISTA
    # ==========================================================================
    ax_slider = plt.axes([0.39, 0.04, 0.58, 0.04], facecolor="#f4f6f9")
    slider = Slider(ax_slider, "Valor", 0.0, 10.0, valinit=1.0)
    slider.label.set_fontsize(14)
    slider.valtext.set_fontsize(14)

    _sincronizando_slider = False

    def configurar_slider_para_vista(etiqueta):
        nonlocal _sincronizando_slider
        _sincronizando_slider = True
        if etiqueta == "Aproximación":
            slider.label.set_text("Ruido ILS")
            slider.valmin = 0.0
            slider.valmax = 20.0
            slider.ax.set_xlim(slider.valmin, slider.valmax)
            slider.set_val(1.0)
        elif etiqueta == "Atmósfera":
            slider.label.set_text("Altitud DH [m]")
            slider.valmin = float(altitudes_viento[0])
            slider.valmax = float(altitudes_viento[-1])
            slider.ax.set_xlim(slider.valmin, slider.valmax)
            slider.set_val(float(altitud_dh))
        elif etiqueta in ("Velocidad", "Desaceleración"):
            slider.label.set_text("V_taxi [m/s]")
            slider.valmin = 5.0
            slider.valmax = 30.0
            slider.ax.set_xlim(slider.valmin, slider.valmax)
            slider.set_val(float(v_taxi))
        _sincronizando_slider = False

    def al_mover_slider(val):
        nonlocal h_ils_actual, m_ils, n_ils, gamma_deg, h_ils_recta
        nonlocal altitud_dh, v_viento_dh, v_taxi, t_taxi
        if _sincronizando_slider:
            return

        vista = radio.value_selected
        if vista == "Aproximación":
            h_ils_actual = h_ils + np.sin(np.linspace(0, 2 * np.pi, len(x_ils))) * val
            m_ils, n_ils = my_regression(x_ils, h_ils_actual)
            gamma_deg = calcular_gamma_deg(m_ils)
            h_ils_recta = m_ils * x_ils + n_ils
            dibujar_aproximacion()
        elif vista == "Atmósfera":
            altitud_dh = float(val)
            v_viento_dh = calcular_viento_altura_decision(altitudes_viento, velocidad_viento, altitud_dh)
            dibujar_atmosfera()
        elif vista == "Velocidad":
            v_taxi = float(val)
            t_taxi, _ = calcular_tiempo_rodaje(v_taxi=v_taxi, t0=10.0)
            dibujar_velocidad()
        elif vista == "Desaceleración":
            v_taxi = float(val)
            t_taxi, _ = calcular_tiempo_rodaje(v_taxi=v_taxi, t0=10.0)
            dibujar_desaceleracion()

        fig.canvas.draw_idle()

    def actualizar_vista(etiqueta):
        configurar_slider_para_vista(etiqueta)
        if etiqueta == "Aproximación":
            dibujar_aproximacion()
        elif etiqueta == "Atmósfera":
            dibujar_atmosfera()
        elif etiqueta == "Velocidad":
            dibujar_velocidad()
        elif etiqueta == "Desaceleración":
            dibujar_desaceleracion()

        fig.canvas.draw_idle()

    slider.on_changed(al_mover_slider)

    fig._radio_widget = radio
    fig._slider_widget = slider
    radio.on_clicked(actualizar_vista)

    actualizar_vista("Aproximación")
    fig.canvas.draw()
    plt.show()
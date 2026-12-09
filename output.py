from math_utils import *
from physics import *
from datos import *

def ejecutar_output():
    # ==============================================================================
    # APARTADO 1: REGRESIÓN LINEAL (CALIBRACIÓN DE LA SENDA DE PLANEOS / ILS)
    # ==============================================================================
    global x_ils, h_ils
    x_ils = np.asarray(x_ils, dtype=float)
    h_ils = np.asarray(h_ils, dtype=float)
    
    res_my_reg = my_regression(x_ils, h_ils)
    m_ils, n_ils = res_my_reg
    res_np_reg = regression_numpy(x_ils, h_ils)
    
    gamma_ils_deg = calcular_gamma_deg(m_ils)
    h_ils_ajuste = m_ils * x_ils + n_ils
    
    print("=============================================================")
    print("--- REGRESIÓN LINEAL ILS (SENDA DE PLANEO) ---")
    print("=============================================================")
    print(f"{'Método':<20} | {'Solución'}")
    print("-" * 60)
    print(f"{'1.a My Regression':<20} | {res_my_reg}")
    print(f"{'1.b Numpy Regression':<20} | {res_np_reg}\n")
    print(f"Ecuación ajustada: h = {m_ils:.6f} * x + {n_ils:.2f} m")
    print(f"Ángulo de descenso (gamma): {gamma_ils_deg:.2f}° (referencia OACI ~ 3.00°)\n")

    print(f"Error en la pendiente: {comprobar_diferencia([res_my_reg[0], res_np_reg[0]])[0]:.2e}")
    print(f"Error en la ordenada: {comprobar_diferencia([res_my_reg[1], res_np_reg[1]])[0]:.2e}\n")

    # ==============================================================================
    # APARTADO 2: INTERPOLACIÓN 1D (VIENTO EN ALTURA DE DECISIÓN = 60 m)
    # ==============================================================================
    altitud_decision = 60.0
    v_viento_dh = calcular_viento_altura_decision(
        altitudes_viento,
        velocidad_viento,
        altitud_decision,
        )
        
    val_vand_manual = my_vandermonde(altitudes_viento, velocidad_viento, altitud_decision)
    val_vand_numpy = vandermonde_numpy(altitudes_viento, velocidad_viento, altitud_decision)
    val_lagrange_manual = v_viento_dh
    val_lagrange_numpy = float(interp_numpy(altitudes_viento, velocidad_viento, altitud_decision))
        
    print("=============================================================")
    print("--- INTERPOLACIÓN 1D: VIENTO EN ALTURA DE DECISIÓN ---")
    print("=============================================================")
    print(f"{'Método':<22} | {'Solución (m/s)'}")
    print("-" * 60)
    print(f"{'1.a My Vandermonde':<22} | {val_vand_manual:.4f}")
    print(f"{'1.b Vandermonde Numpy':<22} | {val_vand_numpy:.4f}")
    print(f"{'2.a Lagrange':<22} | {val_lagrange_manual:.4f}")
    print(f"{'2.b Interp Numpy':<22} | {val_lagrange_numpy:.4f}\n")
        
    print(f"Altitud de decisión (DH): {altitud_decision:.1f} m")
    print(f"Velocidad del viento cruzado estimada: {v_viento_dh:.2f} m/s ({v_viento_dh * 1.94384:.2f} kt)\n")
    print("Interpretación: El viento cruzado a 60 m se sitúa dentro de los márgenes operativos seguros de aproximación.\n")

    print(f"Error en altitud de decisión: {comprobar_diferencia([val_vand_manual, val_vand_numpy, val_lagrange_manual, val_lagrange_numpy])[0]:.2e}\n")

    # ==============================================================================
    # APARTADO 3: SISTEMAS LINEALES (FUERZAS DE REACCIÓN EN LOS TRENES DE ATERRIZAJE)
    # ==============================================================================

    val_gauss_manual = my_Gauss(matriz_geometria, b)
    val_gauss_numpy = Gauss_numpy(matriz_geometria, b)  
    val_lu_scipy = LU(matriz_geometria, b)
    val_jacobi_manual = my_Jacobi(matriz_geometria, b)
    val_gauss_seidel_manual = my_Gauss_Seidel(matriz_geometria, b)

    print("=============================================================")
    print("--- FUERZAS DE REACCIÓN EN LOS TRENES DE ATERRIZAJE ---")
    print("=============================================================")
    print(f"{'Método':<20} | {'Solución'}")
    print("-" * 60)
    print(f"{'1a. Gauss manual':<20} | {val_gauss_manual}")
    print(f"{'1b. Gauss numpy':<20} | {val_gauss_numpy}")
    print(f"{'2.  LU scipy':<20} | {val_lu_scipy}")
    print(f"{'3.  Jacobi manual':<20} | {val_jacobi_manual}")
    print(f"{'4.  Gauss-Seidel':<20} | {val_gauss_seidel_manual}")

    x = LU(matriz_geometria, b)
    print(f"\nTren de Morro (R_m):              {x[0]/1000:.2f} kN ({x[0]:.2f} N)")
    print(f"Tren Principal Izquierdo (R_pi): {x[1]/1000:.2f} kN ({x[1]:.2f} N)")
    print(f"Tren Principal Derecho (R_pd):   {x[2]/1000:.2f} kN ({x[2]:.2f} N)\n")

    print(f"Error en el reparto de cargas: {comprobar_diferencia([val_gauss_manual, val_gauss_numpy, val_lu_scipy, val_jacobi_manual, val_gauss_seidel_manual])[0]:.2e}\n")
   
    # ==============================================================================
    # APARTADO 4: INTEGRACIÓN NUMÉRICA (DISTANCIA DE PISTA CONSUMIDA)
    # ==============================================================================

    distancia_pista_m, info_pista = calcular_distancia_frenado(tiempo_frenado, velocidad_frenado)

    dist_trapecio = my_trapecio(velocidad_frenado, tiempo_frenado)
    dist_trapecio_np = trapecio_numpy(velocidad_frenado, tiempo_frenado)
    dist_simpson = my_simpson(velocidad_frenado, tiempo_frenado)
    dist_simpson_scipy = simpson_scipy(velocidad_frenado, tiempo_frenado)

    print("=============================================================")
    print("--- INTEGRACIÓN NUMÉRICA: DISTANCIA DE PISTA CONSUMIDA ---")
    print("=============================================================")
    print(f"{'Método':<22} | {'Solución (m)'}")
    print("-" * 60)
    print(f"{'1.a My Trapecio':<22} | {dist_trapecio:.4f}")
    print(f"{'1.b Trapecio Numpy':<22} | {dist_trapecio_np:.4f}")
    print(f"{'2.a My Simpson':<22} | {dist_simpson:.4f}")
    print(f"{'2.b Simpson SciPy':<22} | {dist_simpson_scipy:.4f}\n")
    print(f"Distancia de frenado total (S): {distancia_pista_m:.2f} m ({distancia_pista_m / 1000:.2f} km)")
    print("Interpretación: Distancia de roll-out coherente con una aeronave comercial que frena desde ~70 m/s.\n")

    print(f"Error en la distancia: {comprobar_diferencia([dist_trapecio, dist_trapecio_np, dist_simpson, dist_simpson_scipy])[0]:.2e}\n")

    # ==============================================================================
    # APARTADO 5: DERIVACIÓN NUMÉRICA 1D (PERFIL DE DESACELERACIÓN)
    # ==============================================================================
    aceleracion_frenado, info_desacel = calcular_perfil_desaceleracion(
        tiempo_frenado,
        velocidad_frenado,
    )

    acc_centrada = my_3PTOS_centradas(velocidad_frenado, tiempo_frenado)
    acc_retrasada = my_3PTOS_retrasadas(velocidad_frenado, tiempo_frenado)
    acc_adelantada = my_3PTOS_adelantadas(velocidad_frenado, tiempo_frenado)
    acc_numpy = derivada_numpy(velocidad_frenado, tiempo_frenado)

    desacel_max = info_desacel["desaceleracion_max"]
    lim_confort = info_desacel["limite_confort"]

    print("=============================================================")
    print("--- DERIVACIÓN NUMÉRICA 1D: PERFIL DE DESACELERACIÓN ---")
    print("=============================================================")
    print(f"{'Método':<28} | {'Desacel. máx (m/s²)'} | {'a_inicial'}")
    print("-" * 60)
    print(f"{'1. My Tres Puntos Centrado':<28} | {np.max(-acc_centrada):>19.4f} | {acc_centrada[0]:>9.4f}")
    print(f"{'2. My tres puntos retrasada':<28} | {np.max(-acc_retrasada):>19.4f} | {acc_retrasada[0]:>9.4f}")
    print(f"{'3. My tres puntos adelantada':<28} | {np.max(-acc_adelantada):>19.4f} | {acc_adelantada[0]:>9.4f}")
    print(f"{'4. Derivada Numpy':<28} | {np.max(-acc_numpy):>19.4f} | {acc_numpy[0]:>9.4f}\n")

    print(f"Desaceleración máxima alcanzada: {desacel_max:.2f} m/s² ({desacel_max / 9.81:.2f} g)")
    print(f"Límite de confort pasajeros:     {lim_confort:.2f} m/s² (0.30 g)")

    if info_desacel["supera_confort"]:
        print("Interpretación: Se supera ligeramente el umbral de 0.3g en el toque inicial, aunque dentro de márgenes seguros de frenado.\n")
    else:
        print("Interpretación: La desaceleración se mantiene dentro del límite de confort de 0.3g durante toda la carrera de frenado.\n")

    print(f"Error en la aceleración: {comprobar_diferencia([acc_centrada, acc_retrasada, acc_adelantada, acc_numpy])[0]:.2e}\n")
    # ==============================================================================
    # APARTADO 6: ECUACIÓN NO LINEAL (INSTANTE DE VELOCIDAD DE RODAJE) (V_taxi = 15 m/s)
    # ==============================================================================
    v_taxi = 15.0  # [m/s] (~29.16 kt)
    t_taxi, info_taxi = calcular_tiempo_rodaje(v_taxi=v_taxi, t0=10.0)

    f_taxi = lambda t: velocidad_frenado_analitica(t) - v_taxi
    val_newton, _ = my_newton(f_taxi, 10.0)
    val_secante, _ = my_secante(f_taxi, 8.0, 12.0)
    val_biseccion, _ = my_biseccion(f_taxi, 0.0, 35.0)

    print("=============================================================")
    print("--- ECUACIÓN NO LINEAL: INSTANTE DE VELOCIDAD DE RODAJE ---")
    print("=============================================================")
    print(f"{'Método':<22} | {'Solución (s)'}")
    print("-" * 60)
    print(f"{'1. Newton-Raphson':<22} | {val_newton:.6f}")
    print(f"{'2. Secante':<22} | {val_secante:.6f}")
    print(f"{'3. Bisección':<22} | {val_biseccion:.6f}\n")

    print(f"Velocidad objetivo de rodaje (V_taxi): {v_taxi:.2f} m/s ({v_taxi * 1.94384:.2f} kt)")
    print(f"Instante alcanzado (t_taxi):           {t_taxi:.2f} s tras el touchdown")
    print("Interpretación: El avión alcanza la velocidad segura de abandono de pista en ~16.8 s, antes de detenerse por completo.\n")

    print(f"Error en la velocidad: {comprobar_diferencia([val_newton, val_secante, val_biseccion])[0]:.2e}\n")

    # ==============================================================================
    # APARTADO EXTRA: MARGEN OPERATIVO DE PISTA DESDE ALTURA DE DECISIÓN (DH)
    # ==============================================================================
    info_margen_pista = evaluar_margen_pista_total(
        altitud_dh=n_ils,
        gamma_deg=gamma_ils_deg,
        distancia_frenado_m=distancia_pista_m,
        longitud_pista_ref=2800.0,
    )

    print("=============================================================")
    print("--- MARGEN OPERATIVO DE PISTA DESDE ALTURA DE DECISIÓN ---")
    print("=============================================================")
    print(f"{'Parámetro':<34} | {'Valor'}")
    print("-" * 60)
    print(f"{'Distancia aprox. desde DH':<34} | {info_margen_pista['dist_aprox_dh']:.2f} m")
    print(f"{'Distancia de frenado (roll-out)':<34} | {distancia_pista_m:.2f} m")
    print(f"{'Distancia total estimada':<34} | {info_margen_pista['dist_total_estimada']:.2f} m")
    print(f"{'Longitud de pista de referencia':<34} | {info_margen_pista['longitud_pista_ref']:.2f} m")
    print(f"{'Margen libre de pista (m)':<34} | {info_margen_pista['margen_m']:.2f} m")
    print(f"{'Margen libre de pista (%)':<34} | {info_margen_pista['margen_pct']:.2f} %\n")

    if info_margen_pista["margen_m"] >= 0:
        print("Interpretación: Queda margen de pista disponible respecto a la longitud de referencia de 2800 m.")
    else:
        print("Interpretación: La distancia total estimada supera la longitud de pista de referencia de 2800 m.\n")

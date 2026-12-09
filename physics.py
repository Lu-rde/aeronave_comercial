import numpy as np 
from math_utils import *

#============================================================================

def calcular_gamma_deg(m, absoluto=True):

    pendiente = np.abs(m) if absoluto else m
    return float(np.degrees(np.arctan(pendiente)))

def calcular_viento_altura_decision(altitudes_viento, velocidad_viento, altitud_decision=60.0):

    v_dh = float(my_lagrange(altitudes_viento, velocidad_viento, altitud_decision))
    return v_dh

def calcular_perfil_desaceleracion(tiempo_frenado, velocidad_frenado, g=9.81, tol_disp=1e-2):
    aceleracion = my_3PTOS_centradas(velocidad_frenado, tiempo_frenado)

    desaceleracion_max = float(np.max(-aceleracion))
    limite_confort = 0.3 * g  
    supera_confort = desaceleracion_max > limite_confort

    info_numerica = {
        "metodo": "3PTOS_centradas",
        "tol_disp": tol_disp,
    }

    resumen_fisico = {
        "desaceleracion_max": desaceleracion_max,
        "limite_confort": limite_confort,
        "supera_confort": supera_confort,
        "info_numerica": info_numerica,
    }
    return aceleracion, resumen_fisico

def velocidad_frenado_analitica(t):
    
    return 70.0 * np.exp(-0.04 * t) - 1.2 * t


def derivada_velocidad_frenado(t):
    
    return -2.8 * np.exp(-0.04 * t) - 1.2


def calcular_tiempo_rodaje(v_taxi=15.0, t0=10.0, t_min=0.0, t_max=35.0):
    f = lambda t: velocidad_frenado_analitica(t) - v_taxi

    t_taxi, dx_final = my_newton(f=f, x0=t0)
    info_raiz = {
        "dx_final": float(dx_final),
        "t_min": float(t_min),
        "t_max": float(t_max),
    }
    return float(t_taxi), info_raiz

def calcular_distancia_frenado(tiempo_frenado, velocidad_frenado, tol_disp=1e-2):
    """
    Calcula la distancia total de pista consumida S = integral(V(t) dt) [m]
    desde el touchdown hasta la detención de la aeronave.
    """
    distancia_m = float(my_simpson(velocidad_frenado, tiempo_frenado))
    info_integral = {
        "metodo": "my_simpson",
        "tol_disp": tol_disp,
    }
    return distancia_m, info_integral

#============================================================================

# ==============================================================================
# [EXTRA] MARGEN OPERATIVO DE PISTA DESDE ALTURA DE DECISIÓN (DH)
# Definición: Combina la distancia horizontal recorrida en descenso desde la
# altura de decisión (DH = 60 m) con el ángulo de senda ILS más la distancia
# de frenado integrada S, comparándolo con una pista de referencia (2800 m)
# para comprobar cuánta longitud de pista sobra con seguridad.
# ==============================================================================
def evaluar_margen_pista_total(altitud_dh, gamma_deg, distancia_frenado_m, longitud_pista_ref=2800.0):
    """
    Integra las fases de aproximación y frenado: calcula la distancia horizontal
    desde la Altitud de Decisión (DH) hasta el umbral/toque aproximado más la
    distancia de roll-out S, y determina el margen libre sobre una pista estándar.
    """
    ang_rad = np.radians(abs(gamma_deg))
    dist_aprox_dh = float(altitud_dh / np.tan(ang_rad)) if ang_rad > 0 else 0.0
    dist_total_estimada = dist_aprox_dh + float(distancia_frenado_m)
    margen_m = float(longitud_pista_ref - dist_total_estimada)
    margen_pct = float((margen_m / longitud_pista_ref) * 100.0)

    return {
        "dist_aprox_dh": dist_aprox_dh,
        "dist_total_estimada": dist_total_estimada,
        "longitud_pista_ref": float(longitud_pista_ref),
        "margen_m": margen_m,
        "margen_pct": margen_pct,
    }
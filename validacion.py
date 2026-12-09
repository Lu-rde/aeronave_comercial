"""
Aquí se van a poder ejecutar los test de validación de los resultados obtenidos con nuestros propios métodos,
compararemos los reusltados cobtenidos con las funciones definidas por nosotras con los resultados dadso por
métodos de librerías externas (scipy, numpy, etc.) 
"""
import numpy as np
from scipy.integrate import simpson
from math_utils import *


def comprobar(nombre, obtenido, esperado, tol=1e-6):
    ok = np.allclose(obtenido, esperado, rtol=tol, atol=tol)
    estado = "TEST APROBADO" if ok else "TEST SUSPENSO"
    print(f"{nombre}: {estado}")
    return ok


def test():
    resultados = []

    # 1. Sistema lineal: my_Gauss vs np.linalg.solve
    A = np.array([[4.0, 1.0, 2.0], [1.0, 5.0, 1.0], [2.0, 1.0, 6.0]])
    b = np.array([12.0, 13.0, 21.0])
    resultados.append(comprobar("my_Gauss", my_Gauss(A, b), np.linalg.solve(A, b)))

    # 2. Regresión lineal: my_regression vs np.polyfit
    x_reg = np.linspace(-1000.0, -100.0, 50)
    y_reg = -0.05 * x_reg + 15.0
    m_mio, n_mio = my_regression(x_reg, y_reg)
    m_np, n_np = np.polyfit(x_reg, y_reg, 1)
    resultados.append(comprobar("my_regression", [m_mio, n_mio], [m_np, n_np]))

    # 3. Interpolación: my_lagrange y my_vandermonde vs np.polyval(np.polyfit(...))
    x_int = np.array([0.0, 50.0, 100.0, 200.0])
    y_int = np.array([2.0, 4.5, 7.2, 9.8])
    pto = 60.0
    coef_poly = np.polyfit(x_int, y_int, len(x_int) - 1)
    y_ref = np.polyval(coef_poly, pto)
    resultados.append(comprobar("my_lagrange", my_lagrange(x_int, y_int, pto), y_ref))
    resultados.append(comprobar("my_vandermonde", my_vandermonde(x_int, y_int, pto), y_ref))

    # 4. Derivación 3 puntos: centradas, adelantadas, retrasadas vs np.gradient
    t = np.linspace(0.0, 10.0, 101)
    v = 70.0 * np.exp(-0.04 * t) - 1.2 * t
    a_ref = np.gradient(v, t, edge_order=2)
    resultados.append(comprobar("my_3PTOS_centradas", my_3PTOS_centradas(v, t), a_ref, tol=1e-3))
    resultados.append(comprobar("my_3PTOS_adelantadas", my_3PTOS_adelantadas(v, t), a_ref, tol=1e-3))
    resultados.append(comprobar("my_3PTOS_retrasadas", my_3PTOS_retrasadas(v, t), a_ref, tol=1e-3))

    # 5. Raíz no lineal: my_newton (V(t) - 15 = 0)
    f = lambda tau: 70.0 * np.exp(-0.04 * tau) - 1.2 * tau - 15.0
    raiz = my_newton(f, 15.0)
    x_raiz = raiz[0] if isinstance(raiz, (list, tuple, np.ndarray)) else raiz
    resultados.append(comprobar("my_newton", f(x_raiz), 0.0, tol=1e-7))

    # 6. Integración: my_trapecio vs np.trapezoid y my_simpson vs scipy.integrate.simpson
    resultados.append(comprobar("my_trapecio", my_trapecio(v, t), np.trapezoid(v, t)))
    resultados.append(comprobar("my_simpson", my_simpson(v, t), simpson(v, x=t)))

    print("\nRESUMEN GENERAL:", "TEST APROBADO" if all(resultados) else "TEST SUSPENSO")


if __name__ == "__main__":
    test()
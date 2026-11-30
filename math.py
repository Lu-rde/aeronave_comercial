import numpy as np

# Derivada numérica (diferencias centrales, O(h^2)) ----------
def my_derivative(f, x):
    h = 1e-3
    return (f(x + h) - f(x - h)) / (2 * h)

#  1) Newton-Raphson: x_{n+1} = x_n - f(x_n)/f'(x_n) ----------
def my_newton(f, x0):
    x = x0
    dx = 1
    n_iter = 0
    while abs(dx) > 1e-10 and n_iter < 100:
        dx = -f(x) / my_derivative(f, x)
        x = x + dx
        print("x=", x, "dx=", dx)
        n_iter += 1
    return x, dx

#  2) Secante: sustituye f' por la pendiente entre dos puntos ----------
def my_secante(f, x0, x1):
    dx = 1
    n_iter = 0
    while abs(dx) > 1e-10 and n_iter < 100:
        dx = -f(x1) * (x1 - x0) / (f(x1) - f(x0))
        x0 = x1          # el punto nuevo pasa a ser x1
        x1 = x1 + dx
        print("x=", x1, "dx=", dx)
        n_iter += 1
    return x1, dx

#  3) Bisección: se queda con la mitad donde cambia el signo ----------
def my_biseccion(f, x1, x2):
    n_iter = 0
    while abs(x2 - x1) > 1e-8 and n_iter < 100:
        xm = (x1 + x2) / 2
        if f(xm) * f(x2) > 0:
            x2 = xm
        else:
            x1 = xm
        print("xm=", xm, "ancho=", x2 - x1)
        n_iter += 1
    return xm, x2 - x1

f = lambda t: 70 * np.exp(-0.04 * t) - 1.2 * t - 15
t_bisec, _ = my_biseccion(f, 0, 35)
print("Bisección:", t_bisec)

# Función del problema: f(t) = V(t) - V_taxi ----------
V_taxi = 15.0
f = lambda t: 70 * np.exp(-0.04 * t) - 1.2 * t - V_taxi

print("--- Newton (t0 = 10) ---")
t_newton, _ = my_newton(f, 10)

print("--- Secante (t0 = 10, t1 = 12) ---")
t_secante, _ = my_secante(f, 10, 12)

print("--- Bisección ([0, 35]) ---")
t_bisec, _ = my_biseccion(f, 0, 35)

print("\nNewton   :", t_newton)
print("Secante  :", t_secante)
print("Bisección:", t_bisec)

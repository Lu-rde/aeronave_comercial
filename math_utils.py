import numpy as np
import scipy.linalg as la

# ==============================================================================
# APARTADO 1: SISTEMAS LINEALES
# ==============================================================================

def my_Gauss(A, b):
    A = np.asarray(A, dtype=float).copy()
    b = np.asarray(b, dtype=float).copy()
    N = len(b)  
    x = np.zeros(N, dtype=float) 

    for i in range(N):
        for j in range(i+1,N):
            C=A[j,i]/A[i,i]
            A[j,:] = A[j,:] - C*A[i,:]
            b[j] = b[j] - C*b[i]
    for i in range(N-1,-1,-1):
        x[i] = (b[i] - np.dot(A[i,i+1:N],x[i+1:N]))/A[i,i]
    return x


def Gauss_numpy(A, b):
    return np.linalg.solve(A, b)


def LU(A,b):
    lu, piv = la.lu_factor(A)
    x = la.lu_solve((lu, piv), b)
    return x


def my_Jacobi(A, b, tol=1e-6, max_iter=500):
    N=len(b)
    x,y,R=np.zeros(N),np.zeros(N),np.zeros(N)
    LU=np.zeros((N,N))
    LU[:,:] = A[:,:]
    for i in range(N):
        LU[i,i] = 0
    for _ in range(max_iter):
        R=b-np.matmul(LU,x)
        for i in range(N):
            y[i]=R[i]/A[i,i]
        if np.max(np.abs(y - x)) < tol: 
            break 
        x = y.copy()
    return y


def my_Gauss_Seidel(A,b, tol=1e-6, max_iter=500):
    N=len(b)
    x,R=np.zeros(N),np.zeros(N)
    for _ in range(max_iter): 
        x_old = x.copy()
        for i in range(N):
            R[i]=b[i]-np.dot(A[i,i+1:],x[i+1:])
        for i in range(N):
            x[i]=(R[i]-np.dot(A[i,:i],x[:i]))/A[i,i]
        if np.max(np.abs(x - x_old)) < tol: 
            break
    return x

# ==============================================================================
# APARTADO 2 : REGRESIÓN LINEAL
# ==============================================================================

def my_matmul(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if B.ndim == 1:
        M, K = A.shape
        if K != len(B):
            raise ValueError("Las dimensiones internas no coinciden (M x K * K).")

        C = np.zeros(M, dtype=float)
        for i in range(M):
            for k in range(K):
                C[i] += A[i, k] * B[k]
        return C

    else:
        M, K = A.shape
        K_b, N = B.shape
        if K != K_b:
            raise ValueError("Las dimensiones internas no coinciden (M x K * K x N).")

        C = np.zeros((M, N), dtype=float)
        for i in range(M): 
            for j in range(N): 
                for k in range(K):  
                    C[i, j] += A[i, k] * B[k, j]
        return C
    
def my_regression(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    N = len(x)

    X = np.column_stack((x, np.ones(N, dtype=float)))

    XtX = my_matmul(X.T, X)
    Xty = my_matmul(X.T, y)

    theta = np.linalg.solve(XtX, Xty)

    m = float(theta[0])  
    n = float(theta[1])  

    return m, n 


def regression_numpy(x, y):

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    m, n = np.polyfit(x, y, 1)
    return float(m), float(n)


# ==============================================================================
# APARTADO 3: INTERPOLACIÓN 1D (NUMPY, VANDERMONDE Y LAGRANGE)
# ==============================================================================

def interp_numpy(x_tab, y_tab, x_eval):
    """
    Interpolación lineal 1D por tramos utilizando np.interp.
    """
    x_tab = np.asarray(x_tab, dtype=float).ravel()
    y_tab = np.asarray(y_tab, dtype=float).ravel()
    # np.interp funciona tanto para un escalar (ej. 60.0) como para un array de puntos
    return np.interp(x_eval, x_tab, y_tab)


def interp_vandermonde(x_tab, y_tab, x_eval):
    """
    Interpolación polinómica global mediante matriz de Vandermonde (totalmente vectorizada).
    Resuelve V @ c = y para obtener los coeficientes del polinomio de grado N-1 y lo evalúa en x_eval.
    """
    x_tab = np.asarray(x_tab, dtype=float).ravel()
    y_tab = np.asarray(y_tab, dtype=float).ravel()
    escalar = np.ndim(x_eval) == 0  # Recordamos si la entrada era un único número o un array
    x_q = np.atleast_1d(np.asarray(x_eval, dtype=float))

    # Construimos la matriz de Vandermonde V (N x N) con potencias crecientes: [1, x, x^2, ..., x^(N-1)]
    V = np.vander(x_tab, increasing=True)

    # Resolvemos el sistema lineal V @ c = y para obtener los coeficientes del polinomio interpolador
    coeficientes = np.linalg.solve(V, y_tab)

    # Evaluamos el polinomio en x_q de forma matricial: V_eval @ coeficientes
    V_eval = np.vander(x_q, N=len(x_tab), increasing=True)
    y_q = V_eval @ coeficientes

    return float(y_q[0]) if escalar else y_q


def interp_lagrange(x_tab, y_tab, x_eval):
    """
    Interpolación polinómica global de Lagrange de forma 100 % vectorizada (sin bucles for).
    Calcula los polinomios base L_i(x) mediante broadcasting de NumPy y combina sum(y_i * L_i(x)).
    """
    x_tab = np.asarray(x_tab, dtype=float).ravel()
    y_tab = np.asarray(y_tab, dtype=float).ravel()
    escalar = np.ndim(x_eval) == 0
    x_q = np.atleast_1d(np.asarray(x_eval, dtype=float))  # Forma (M,)
    N = len(x_tab)

    # Denominadores de cada base L_i: prod_{j != i} (x_i - x_j)
    # Matriz de diferencias entre nodos (N x N): diff_nodos[i, j] = x_tab[i] - x_tab[j]
    diff_nodos = x_tab[:, None] - x_tab[None, :]
    # Ponemos 1.0 en la diagonal (j == i) para que el producto por filas ignore el término nulo
    np.fill_diagonal(diff_nodos, 1.0)
    denominadores = np.prod(diff_nodos, axis=1)  # Forma (N,)

    # Numeradores para cada punto de evaluación x_q[m] y cada base i: prod_{j != i} (x_q[m] - x_tab[j])
    # diff_eval tiene forma (M, N): diff_eval[m, j] = x_q[m] - x_tab[j]
    diff_eval = x_q[:, None] - x_tab[None, :]
    # Replicamos a (M, N, N) donde el eje 1 corresponde a i y el eje 2 a j
    numeradores_mat = np.broadcast_to(diff_eval[:, None, :], (len(x_q), N, N)).copy()
    # En la diagonal (i == j) ponemos 1.0 para excluir el factor (x_q - x_i) del producto
    idx = np.arange(N)
    numeradores_mat[:, idx, idx] = 1.0
    numeradores = np.prod(numeradores_mat, axis=2)  # Forma (M, N)

    # Polinomios base de Lagrange L_i(x_q) de forma (M, N)
    L = numeradores / denominadores[None, :]

    # Combinación lineal: P(x_q) = sum_i y_tab[i] * L_i(x_q)
    y_q = L @ y_tab

    return float(y_q[0]) if escalar else y_q


def interpolar_con_consenso(x_tab, y_tab, x_eval, tol_disp=0.5):
    """
    Evalúa la interpolación en x_eval mediante NumPy (lineal), Vandermonde y Lagrange.
    Calcula por dentro la dispersión entre métodos y devuelve (valor_final, info).
    """
    val_np = interp_numpy(x_tab, y_tab, x_eval)
    val_van = interp_vandermonde(x_tab, y_tab, x_eval)
    val_lag = interp_lagrange(x_tab, y_tab, x_eval)

    # Apilamos los tres resultados para medir la dispersión máxima entre métodos
    todos = np.vstack([np.atleast_1d(val_np), np.atleast_1d(val_van), np.atleast_1d(val_lag)])
    dispersion = float(np.max(np.ptp(todos, axis=0)))

    if dispersion <= tol_disp:
        # Si los tres métodos coinciden dentro del margen, devolvemos la media
        val_final = np.mean(todos, axis=0)
        if np.ndim(x_eval) == 0:
            val_final = float(val_final[0])
        dentro_umbral = True
    else:
        # Si el polinomio global oscila respecto a la interpolación lineal, priorizamos
        # la interpolación lineal de NumPy que pide el enunciado
        val_final = val_np
        dentro_umbral = False

    info = {
        "numpy": val_np,
        "vandermonde": val_van,
        "lagrange": val_lag,
        "dispersion": dispersion,
        "dentro_umbral": dentro_umbral,
    }
    return val_final, info

# ==============================================================================
# APARTADO 4: INTEGRACIÓN NUMÉRICA 1D (TRAPECIO, SIMPSON Y NUMPY)
# ==============================================================================

def my_trapecio(y, x):
    """
    Regla del trapecio compuesta 100 % vectorizada (soporta espaciado uniforme o no uniforme).
    Integra y(x) respecto a x sin usar bucles.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()

    if len(x) < 2 or len(x) != len(y):
        raise ValueError("x e y deben tener la misma longitud y al menos 2 puntos.")

    # Anchura de cada subintervalo: dx[i] = x[i+1] - x[i]
    dx = np.diff(x)
    # Altura media en cada subintervalo: 0.5 * (y[i] + y[i+1])
    altura_media = 0.5 * (y[:-1] + y[1:])

    return float(np.sum(altura_media * dx))


def my_simpson(y, x):
    """
    Regla de Simpson compuesta 100 % vectorizada para malla equiespaciada (o casi uniforme).
    Si el número de subintervalos es impar, combina Simpson en los subintervalos pares
    y añade el último tramo por trapecio, todo de forma vectorial y sin bucles.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n_puntos = len(x)

    if n_puntos < 2 or n_puntos != len(y):
        raise ValueError("x e y deben tener la misma longitud y al menos 2 puntos.")
    if n_puntos == 2:
        return my_trapecio(y, x)

    n_subintervalos = n_puntos - 1
    dx_arr = np.diff(x)
    h = float(np.mean(dx_arr))

    # Si hay un número impar de subintervalos, reservamos el último para trapecio vectorial
    if n_subintervalos % 2 == 1:
        idx_fin_simpson = n_puntos - 1  # Último índice incluido en Simpson (par -> n_subintervalos - 1 tramos)
        tramo_extra = 0.5 * (y[-2] + y[-1]) * (x[-1] - x[-2])
    else:
        idx_fin_simpson = n_puntos
        tramo_extra = 0.0

    # Pesos vectoriales de Simpson: [1, 4, 2, 4, 2, ..., 4, 1]
    pesos = np.full(idx_fin_simpson, 2.0, dtype=float)
    pesos[1:-1:2] = 4.0  # Índices impares interiores multiplican por 4
    pesos[0] = 1.0
    pesos[-1] = 1.0

    integral_simpson = (h / 3.0) * float(np.dot(pesos, y[:idx_fin_simpson]))
    return integral_simpson + float(tramo_extra)


def integracion_numpy(y, x):
    """
    Integración numérica de y(x) respecto a x utilizando NumPy.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()

    # np.trapezoid está disponible en versiones recientes de NumPy; np.trapz en anteriores
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def integrar_con_consenso(y, x, tol_disp=1e-2):
    """
    Calcula la integral de y(x) con my_trapecio, my_simpson y NumPy, evalúa la
    dispersión máxima entre métodos por dentro y devuelve (valor_final, info).
    """
    val_trap = my_trapecio(y, x)
    val_simp = my_simpson(y, x)
    val_np = integracion_numpy(y, x)

    valores = np.array([val_trap, val_simp, val_np], dtype=float)
    dispersion = float(np.ptp(valores))  # max - min entre los tres métodos

    if dispersion <= tol_disp:
        val_final = float(np.mean(valores))
        dentro_umbral = True
    else:
        # Simpson tiene mayor orden en funciones suaves; si supera tolerancia, lo priorizamos
        val_final = val_simp
        dentro_umbral = False

    info = {
        "trapecio": val_trap,
        "simpson": val_simp,
        "numpy": val_np,
        "dispersion": dispersion,
        "dentro_umbral": dentro_umbral,
    }
    return val_final, info

# ==============================================================================
# APARTADO 5: DERIVACIÓN NUMÉRICA 1D (CENTRALES, 3 PUNTOS EXTREMOS Y NUMPY)
# ==============================================================================

def my_derivada_central(y, x):
    """
    Derivada numérica dy/dx 100 % vectorizada usando diferencias finitas centrales
    de 3 puntos (orden O(h^2)) en los nodos interiores, y esquemas de 3 puntos
    adelantados/retrasados en los extremos izquierdo y derecho.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()

    if len(x) < 3 or len(x) != len(y):
        raise ValueError("x e y deben tener la misma longitud y al menos 3 puntos.")

    h = float(np.mean(np.diff(x)))  # Paso temporal uniforme dt
    dy = np.empty_like(y)

    # Puntos interiores (1 a N-2): diferencia finita central de 3 puntos
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * h)

    # Extremo izquierdo (índice 0): fórmula adelantada de 3 puntos O(h^2)
    dy[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h)

    # Extremo derecho (índice -1): fórmula retrasada de 3 puntos O(h^2)
    dy[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * h)

    return dy


def my_derivada_tres_puntos_extremos(y, x):
    """
    Derivada numérica dy/dx 100 % vectorizada usando exclusivamente esquemas
    de 3 puntos adelantados (progresivos) y 3 puntos retrasados (regresivos) O(h^2).
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()

    if len(x) < 3 or len(x) != len(y):
        raise ValueError("x e y deben tener la misma longitud y al menos 3 puntos.")

    h = float(np.mean(np.diff(x)))
    dy = np.empty_like(y)

    # Nodos [0 .. N-3]: fórmula de 3 puntos adelantados -> (-3*y_i + 4*y_{i+1} - y_{i+2}) / (2h)
    dy[:-2] = (-3.0 * y[:-2] + 4.0 * y[1:-1] - y[2:]) / (2.0 * h)

    # Últimos dos nodos [N-2, N-1]: fórmula de 3 puntos retrasados -> (3*y_i - 4*y_{i-1} + y_{i-2}) / (2h)
    dy[-2:] = (3.0 * y[-2:] - 4.0 * y[-3:-1] + y[-4:-2]) / (2.0 * h)

    return dy


def derivada_numpy(y, x):
    """
    Derivada numérica dy/dx utilizando np.gradient.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    return np.gradient(y, x)


def derivar_con_consenso(y, x, tol_disp=1e-2):
    """
    Calcula la derivada dy/dx con tres métodos (centrales, 3 puntos adelantados/retrasados
    y NumPy), evalúa la dispersión máxima por dentro y devuelve (dy_final, info).
    """
    dy_cent = my_derivada_central(y, x)
    dy_3pts = my_derivada_tres_puntos_extremos(y, x)
    dy_np = derivada_numpy(y, x)

    todos = np.vstack([dy_cent, dy_3pts, dy_np])
    # Dispersión máxima entre los 3 métodos a lo largo de todo el perfil
    dispersion = float(np.max(np.ptp(todos, axis=0)))

    if dispersion <= tol_disp:
        dy_final = np.mean(todos, axis=0)
        dentro_umbral = True
    else:
        # En el punto donde la velocidad se corta a 0 (esquina no derivable), los esquemas
        # unilaterales pueden discrepar ligeramente del central; priorizamos el central
        dy_final = dy_cent
        dentro_umbral = False

    info = {
        "centrales": dy_cent,
        "tres_puntos_extremos": dy_3pts,
        "numpy": dy_np,
        "dispersion": dispersion,
        "dentro_umbral": dentro_umbral,
    }
    return dy_final, info

# ==============================================================================
# APARTADO 6: BÚSQUEDA DE RAÍCES 1D (NEWTON-RAPHSON, BISECCIÓN VECTORIZADA Y NUMPY)
# ==============================================================================

def my_newton(f, df, x0, tol=1e-10, max_iter=100):
    """
    Método de Newton-Raphson para resolver f(x) = 0 partiendo de la semilla x0.
    (Único bucle while autorizado expresamente por el enunciado).
    """
    x = float(x0)
    fx = float(f(x))
    dx = 0

    while dx < max_iter and abs(fx) > tol:
        dfx = float(df(x))

        if np.isclose(dfx, 0.0):
            raise ZeroDivisionError("Derivada nula en Newton-Raphson.")
        x_nuevo = x - fx / dfx

        if abs(x_nuevo - x) < tol:
            return float(x_nuevo)

        x = x_nuevo
        fx = float(f(x))
        dx += 1
        print ("x=", x, "dx=", dx)
    return float(x), dx


def my_biseccion(f, a, b, n_subdiv=100000):
    """
    Búsqueda de raíz en [a, b] por cambio de signo y punto medio de forma 100 % vectorizada
    (sin bucles for/while): subdivide [a, b] y toma el punto medio del intervalo donde f cambia de signo.
    """
    a, b = float(a), float(b)
    if float(f(a)) * float(f(b)) > 0:
        raise ValueError("El intervalo [a, b] no encierra un cambio de signo.")

    # Malla densa sobre [a, b] para localizar el subintervalo exacto sin iteraciones en Python
    grid = np.linspace(a, b, n_subdiv + 1)
    vals = f(grid)

    # Localizamos el primer índice donde cambia el signo entre grid[i] y grid[i+1]
    cambios = np.where(vals[:-1] * vals[1:] <= 0)[0]
    if len(cambios) == 0:
        raise ValueError("No se detectó cambio de signo en la malla.")

    idx = int(cambios[0])
    # Punto medio del subintervalo [grid[idx], grid[idx+1]] (paso final de bisección)
    return float(0.5 * (grid[idx] + grid[idx + 1]))


def raices_numpy(f, a, b, n_puntos=100000):
    """
    Búsqueda de raíz en [a, b] usando vectorización de NumPy e interpolación lineal
    local (secante en el subintervalo de cambio de signo).
    """
    grid = np.linspace(float(a), float(b), n_puntos)
    vals = f(grid)

    cambios = np.where(vals[:-1] * vals[1:] <= 0)[0]
    if len(cambios) == 0:
        raise ValueError("No se encontró raíz en el intervalo dado.")

    idx = int(cambios[0])
    x1, x2 = grid[idx], grid[idx + 1]
    y1, y2 = vals[idx], vals[idx + 1]

    if np.isclose(y2 - y1, 0.0):
        return float(x1)

    # Interpolación lineal inversa (corte con el eje y = 0 entre x1 y x2)
    return float(x1 - y1 * (x2 - x1) / (y2 - y1))


def resolver_raiz_con_consenso(f, df, x0, a, b, tol_disp=1e-4):
    """
    Calcula la raíz de f(x) = 0 con my_newton, my_biseccion y raices_numpy,
    evalúa la dispersión máxima por dentro y devuelve (raiz_final, info).
    """
    r_newton = my_newton(f, df, x0)
    r_bisec = my_biseccion(f, a, b)
    r_numpy = raices_numpy(f, a, b)

    raices = np.array([r_newton, r_bisec, r_numpy], dtype=float)
    dispersion = float(np.ptp(raices))

    if dispersion <= tol_disp:
        raiz_final = float(np.mean(raices))
        dentro_umbral = True
    else:
        # Priorizamos Newton-Raphson por su convergencia cuadrática en funciones suaves
        raiz_final = r_newton
        dentro_umbral = False

    info = {
        "newton": r_newton,
        "biseccion": r_bisec,
        "numpy": r_numpy,
        "dispersion": dispersion,
        "dentro_umbral": dentro_umbral,
    }
    return raiz_final, info
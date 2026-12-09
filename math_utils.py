import numpy as np
import scipy.linalg as la

# ==============================================================================
# APARTADO 1: REGRESIÓN LINEAL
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

    theta = my_Gauss(XtX, Xty)

    m = float(theta[0])  
    n = float(theta[1])  

    return m, n 


def regression_numpy(x, y):

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    m, n = np.polyfit(x, y, 1)
    return float(m), float(n)

# ==============================================================================
# APARTADO 2: INTERPOLACIÓN 1D (NUMPY, VANDERMONDE Y LAGRANGE)
# ==============================================================================

def interp_numpy(x_tab, y_tab, x_eval):
    x_tab = np.asarray(x_tab, dtype=float).ravel()
    y_tab = np.asarray(y_tab, dtype=float).ravel()
    return np.interp(x_eval, x_tab, y_tab)


def _seleccionar_nodos(x, y, punto, grado=None):
    if grado is None:
        return x, y
    n_nodos = min(int(grado) + 1, len(x))
    if n_nodos < 2:
        n_nodos = min(2, len(x))
    idx_orden = np.argsort(np.abs(x - punto))[:n_nodos]
    idx_orden = np.sort(idx_orden)
    return x[idx_orden], y[idx_orden]


def vandermonde_numpy(x, y, punto, grado=None):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x_sub, y_sub = _seleccionar_nodos(x, y, punto, grado=grado)
    n = len(x_sub)

    V = np.vander(x_sub, N=n, increasing=True)
    c = np.linalg.solve(V, y_sub)
    V_punto = np.vander(np.array([punto], dtype=float), N=n, increasing=True)
    resultado = np.matmul(V_punto, c)

    return float(resultado[0])


def my_lagrange(x, y, punto, grado=None):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x_sub, y_sub = _seleccionar_nodos(x, y, punto, grado=grado)
    n = len(x_sub)

    resultado = 0.0
    for i in range(n):
        L = 1.0
        for j in range(n):
            if i != j:
                L = L * (punto - x_sub[j]) / (x_sub[i] - x_sub[j])
        resultado += y_sub[i] * L

    return float(resultado)


def my_vandermonde(x, y, punto, grado=None):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x_sub, y_sub = _seleccionar_nodos(x, y, punto, grado=grado)
    n = len(x_sub)

    V = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            V[i][j] = float(x_sub[i]) ** j

    c = my_Gauss(V, y_sub)

    resultado = 0.0
    for j in range(n):
        resultado += float(c[j]) * (float(punto) ** j)

    return float(resultado)

# ==============================================================================
# APARTADO 3: SISTEMAS LINEALES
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
# APARTADO 4: INTEGRACIÓN NUMÉRICA 1D (TRAPECIO, SIMPSON Y NUMPY)
# ==============================================================================
from scipy.integrate import simpson

def my_trapecio(v, t):
    dt = t[1] - t[0]
    
    return dt / 2.0 * (v[0] + 2.0 * np.sum(v[1:-1]) + v[-1])

def trapecio_numpy(v, t):
    return np.trapezoid(v, t)

def my_simpson(v, t):
    n = len(v) - 1              
    dt = t[1] - t[0]
    m = n if n % 2 == 0 else n - 1  
   
    s = dt / 3.0 * (v[0] + 4.0 * np.sum(v[1:m:2]) + 2.0 * np.sum(v[2:m-1:2]) + v[m])
    if m != n:                  
        s += dt * (v[-2] + v[-1]) / 2.0
    return s

def simpson_scipy(v, t):
    return simpson(v, x=t)

def derivada_numpy(y, x):
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    return np.gradient(y, x)

# ==============================================================================
# APARTADO 5: DERIVACIÓN NUMÉRICA 1D (CENTRALES, 3 PUNTOS EXTREMOS Y NUMPY)
# ==============================================================================
def my_3PTOS_centradas(v, t):
    n = len(v)
    dt = t[1] - t[0]
    a = np.zeros(n)
    a[0] = (-3.0 * v[0] + 4.0 * v[1] - v[2]) / (2.0 * dt)
    for i in range(1, n - 1):
        a[i] = (v[i + 1] - v[i - 1]) / (2.0 * dt)
    a[-1] = (3.0 * v[-1] - 4.0 * v[-2] + v[-3]) / (2.0 * dt)
    return a

def my_3PTOS_adelantadas(v, t):
    n = len(v)
    dt = t[1] - t[0]
    a = np.zeros(n, dtype=float)
    # Puntos principales: Adelantada 3 puntos O(dt^2)
    for i in range(n - 2):
        a[i] = (-3.0 * v[i] + 4.0 * v[i + 1] - v[i + 2]) / (2.0 * dt)
    # Puntos finales adaptados por falta de puntos futuros
    a[-2] = (v[-1] - v[-3]) / (2.0 * dt)
    a[-1] = (3.0 * v[-1] - 4.0 * v[-2] + v[-3]) / (2.0 * dt)
    return a

def my_3PTOS_retrasadas(v, t):
    n = len(v)
    dt = t[1] - t[0]
    a = np.zeros(n)
    a[0] = (-3.0 * v[0] + 4.0 * v[1] - v[2]) / (2.0 * dt)
    a[1] = (v[2] - v[0]) / (2.0 * dt)
    for i in range(2, n):
        a[i] = (3.0 * v[i] - 4.0 * v[i - 1] + v[i - 2]) / (2.0 * dt)
    return a


def derivada_numpy(y, x):

    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    return np.gradient(y, x)

# ==============================================================================
# APARTADO 6: BÚSQUEDA DE RAÍCES 1D (NEWTON-RAPHSON, BISECCIÓN VECTORIZADA Y NUMPY)
# ==============================================================================

def my_derivative(f, x):
    h = 1e-3
    return (f(x + h) - f(x - h)) / (2 * h)

def my_newton(f, x0):
    x = x0
    dx = 1
    n_iter = 0
    while abs(dx) > 1e-10 and n_iter < 100:
        dx = -f(x) / my_derivative(f, x)
        x = x + dx
        if __name__=="__main__":
            print("x=", x, "dx=", dx)
        n_iter += 1
    return x, dx

def my_secante(f, x0, x1):
    dx = 1
    n_iter = 0
    while abs(dx) > 1e-10 and n_iter < 100:
        dx = -f(x1) * (x1 - x0) / (f(x1) - f(x0))
        x0 = x1          
        x1 = x1 + dx
        if __name__=="__main__":
            print("x=", x1, "dx=", dx)
        n_iter += 1
    return x1, dx

def my_biseccion(f, x1, x2):
    n_iter = 0
    while abs(x2 - x1) > 1e-8 and n_iter < 100:
        xm = (x1 + x2) / 2
        if f(xm) * f(x2) > 0:
            x2 = xm
        else:
            x1 = xm
        if __name__=="__main__":
            print("xm=", xm, "ancho=", x2 - x1)
        n_iter += 1
    return xm, x2 - x1

#=============================================================================
#   ERRORES (DIFERENCIA ENTRE VALORES)
#=============================================================================
def comprobar_diferencia(resultados):
    if len(resultados) == 1 and isinstance(resultados[0], (list, tuple)):
        resultados = resultados[0]

    arrays = [np.asarray(r, dtype=float) for r in resultados]
    max_val = max(float(np.max(a)) for a in arrays)
    min_val = min(float(np.min(a)) for a in arrays)
    diferencia = max_val - min_val
    cumple = bool(diferencia < 1e-6)

    return diferencia, cumple

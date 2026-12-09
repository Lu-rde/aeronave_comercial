
# Tema 4: Senda de Aterrizaje y Dinámica de Frenado de una Aeronave Comercial

**Asignatura:** Programación / Cálculo I — Grado en Ingeniería Aeroespacial  
**Participantes:** Lucía Rodríguez Esteban, Paula Pulido Heras, Alba Refojos Reyes, Lidia Piqué Marchán, Paula Pérez Terriza  
**Proyecto:** Panel de Control (Dashboard) Interactivo para Análisis de Telemetría Aeroespacial  

# Análisis Numérico y Telemetría de Aterrizaje en Aeronave Comercial (Tema 4)

Aplicación modular en Python para el análisis numérico y físico de la fase de aproximación, transición atmosférica y carrera de frenado (*roll-out*) de una aeronave comercial, acompañada de una consola de evaluación física y un *dashboard* interactivo en `matplotlib`.

---

## Tabla de contenidos

1. [Arquitectura del proyecto](#arquitectura-del-proyecto)
2. [Requisitos e instalación](#requisitos-e-instalación)
3. [Ejecución y flujo de trabajo con Git](#ejecución-y-flujo-de-trabajo-con-git)
4. [Bloques numéricos y consenso de métodos](#bloques-numéricos-y-consenso-de-métodos)
5. [Modelado físico y mejoras extra (`[EXTRA]`)](#modelado-físico-y-mejoras-extra-extra)
6. [Dashboard interactivo](#dashboard-interactivo)
7. [Criterios técnicos y diseño vectorizado](#criterios-técnicos-y-diseño-vectorizado)
8. [Trabajo futuro](#trabajo-futuro)

---

## Arquitectura del proyecto

El código está organizado en cuatro módulos con separación de responsabilidades:

    aeronave_comercial/
    ├── main.py            # Carga de telemetría, comparativa por apartado, interpretación física y lanzamiento del dashboard
    ├── dashboard_gui.py   # Interfaz gráfica interactiva en Matplotlib con selector RadioButtons por fase de vuelo
    ├── physics.py         # Modelos físicos aeronáuticos y funciones de análisis operativo de pista
    └── math_utils.py      # Algoritmos numéricos propios y de NumPy/SciPy (sistemas, regresión, interpolación, integración, derivación y raíces)

| Módulo | Responsabilidad principal |
| :--- | :--- |
| `math_utils.py` | Implementación de métodos numéricos de sistemas lineales (`my_Gauss`, `Gauss_numpy`, `LU`, `my_Jacobi`, `my_Gauss_Seidel`), regresión (`my_regression`, `regression_numpy`), interpolación (`my_vandermonde`, `vandermonde_numpy`, `my_lagrange`, `interp_numpy`), integración (`my_trapecio`, `trapecio_numpy`, `my_simpson`, `simpson_scipy`), derivación (`my_3PTOS_centradas`, `my_3PTOS_adelantadas`, `my_3PTOS_retrasadas`, `derivada_numpy`) y raíces (`my_newton`, `my_secante`, `my_biseccion`). |
| `physics.py` | Traducción de los resultados numéricos a magnitudes aeronáuticas (`calcular_gamma_deg`, `calcular_viento_altura_decision`, `calcular_distancia_frenado`, `calcular_perfil_desaceleracion`, `calcular_tiempo_rodaje` y `evaluar_margen_pista_total`). |
| `main.py` | Ejecución de los apartados numéricos y del margen de pista, impresión de tablas e interpretaciones físicas en consola y llamada a `ejecutar_dashboard()`. |
| `dashboard_gui.py` | Renderizado de la ventana interactiva en `matplotlib` con selector `RadioButtons` por fase (*Aproximación*, *Atmósfera*, *Frenado*) y panel lateral de resultados numéricos. |

---

## Requisitos e instalación

El proyecto requiere **Python 3.10+** y las siguientes librerías científicas:

* `numpy`
* `scipy`
* `matplotlib`

Instalación de dependencias en PowerShell:

    pip install numpy scipy matplotlib

---

## Ejecución y flujo de trabajo con Git

### Ejecutar la aplicación

Desde la carpeta raíz del proyecto en PowerShell:

    python main.py

### Trabajar en una rama distinta de la principal

    git checkout -b tema-4
    git add .
    git commit -m "Implementación completa de métodos numéricos, salida física y dashboard"
    git push -u origin tema-4

---

## Bloques numéricos y consenso de métodos

Cada bloque numérico contrasta implementaciones propias en `math_utils.py` frente a funciones de NumPy/SciPy sobre los datos de telemetría de aterrizaje y frenado:

1. **Sistemas de ecuaciones lineales (Reacciones en trenes de aterrizaje)**
   * **Métodos:** eliminación gaussiana manual (`my_Gauss`), solver directo de NumPy (`Gauss_numpy`), factorización LU con SciPy (`LU`) y métodos iterativos (`my_Jacobi` y `my_Gauss_Seidel`).
   * **Contexto:** equilibrio estático de fuerzas verticales y momentos para determinar las reacciones en los trenes de aterrizaje (morro, principal izquierdo y principal derecho).

2. **Regresión lineal (Calibración de senda de planeo ILS)**
   * **Métodos:** ecuaciones normales matriciales con multiplicación matricial propia (`my_regression` y `my_matmul`) y ajuste polinómico de grado 1 (`regression_numpy`).
   * **Contexto:** calibración de la recta de senda de planeo ILS $h = m \cdot x + n$ a partir de datos radar con ruido y cálculo del ángulo de descenso $\gamma = \arctan(|m|)$ frente a la referencia OACI de $\approx 3^\circ$.

3. **Interpolación 1D (Viento cruzado en Altura de Decisión)**
   * **Métodos:** interpolación local por tramos con matriz de Vandermonde manual (`my_vandermonde`), Vandermonde con NumPy (`vandermonde_numpy`), polinomio de Lagrange (`my_lagrange`) e interpolación lineal (`interp_numpy`).
   * **Contexto:** estimación de la velocidad del viento en la Altura de Decisión ($\text{DH} = 60\text{ m}$) a partir del perfil discreto de la capa límite atmosférica.

4. **Integración numérica 1D (Distancia de pista consumida)**
   * **Métodos:** regla del trapecio compuesta (`my_trapecio` y `trapecio_numpy`) y regla de Simpson compuesta (`my_simpson` y `simpson_scipy`).
   * **Contexto:** cálculo de la distancia de pista consumida durante la carrera de frenado $S = \int V(t)\,dt$.

5. **Derivación numérica 1D (Perfil de desaceleración y confort)**
   * **Métodos:** diferencias finitas de 3 puntos centradas (`my_3PTOS_centradas`), retrasadas (`my_3PTOS_retrasadas`), adelantadas (`my_3PTOS_adelantadas`) y gradiente numérico (`derivada_numpy`).
   * **Contexto:** obtención del perfil de desaceleración $a(t) = \frac{dV}{dt}$ y contraste de la desaceleración máxima frente al umbral de confort de $0{,}3g$.

6. **Búsqueda de raíces 1D (Instante de velocidad de rodaje)**
   * **Métodos:** Newton-Raphson (`my_newton`), secante (`my_secante`) y bisección (`my_biseccion`).
   * **Contexto:** resolución de $V(t) - V_{\text{taxi}} = 0$ para hallar el instante $t_{\text{taxi}}$ en el que la aeronave alcanza la velocidad objetivo de rodaje ($V_{\text{taxi}} = 15\text{ m/s}$ inicialmente).

---

## Modelado físico y mejoras extra (`[EXTRA]`)

Además de los cálculos base del enunciado, se ha incorporado la evaluación operativa integrada señalizada con la etiqueta `[EXTRA]`:

* **`[EXTRA]` Margen operativo de pista desde Altura de Decisión (`evaluar_margen_pista_total` en `physics.py`):** estima la distancia horizontal de aproximación desde $\text{DH} = 60\text{ m}$ según el ángulo de senda ILS, la suma a la distancia de frenado integrada $S$ y calcula los metros y el porcentaje de margen libre respecto a una pista de referencia de $2800\text{ m}$.

---

## Dashboard interactivo

La ventana interactiva de `matplotlib` se estructura en:

* **Selector `RadioButtons` (Fase de Maniobra):** permite alternar entre *Aproximación*, *Atmósfera* y *Frenado*.
* **Panel numérico lateral (Resultados Numéricos):** muestra el reparto de cargas en los trenes de aterrizaje y los indicadores clave de la vista activa.
* **Área gráfica principal:**
  * **Aproximación:** nube de puntos ILS, recta ajustada por regresión lineal y ángulo de descenso.
  * **Atmósfera:** perfil vertical de viento en la capa límite y punto interpolado en la altitud de decisión.
  * **Frenado:** subgráficas sincronizadas de velocidad $V(t)$ (con área integrada $S$ y marcador de $t_{\text{taxi}}$) y aceleración $a(t)$ (con línea de referencia del límite de confort $-0{,}3g$).

---

## Criterios técnicos y diseño vectorizado

* Los cálculos matriciales, de regresión, interpolación, integración y derivación se apoyan en arrays y operaciones vectorizadas de NumPy/SciPy, reservando los bucles iterativos para los algoritmos numéricos correspondientes (`my_Gauss`, `my_Jacobi`, `my_Gauss_Seidel`, `my_vandermonde`, `my_lagrange`, `my_newton`, `my_secante` y `my_biseccion`).
* Las referencias a los widgets interactivos (`RadioButtons`) se mantienen ligadas a la figura para garantizar su respuesta continua durante la interacción del usuario.

---

## Trabajo futuro

En próximas iteraciones del proyecto se incorporarán las siguientes mejoras:

* **Cálculos de error:** cálculo de errores absolutos y relativos de los métodos propios frente a las soluciones analíticas o de referencia de NumPy/SciPy, junto con comprobaciones de convergencia y sensibilidad al paso temporal/espacial.
* **Validaciones:** verificación de dimensiones, singularidad/condicionamiento de matrices, rangos de interpolación, *brackets* de raíces y entradas no válidas o nulas en `math_utils.py`, `physics.py` y `dashboard_gui.py`.
* **Slider:** incorporación de controles deslizantes (`Slider`) interactivos en `dashboard_gui.py` para ajustar en tiempo real parámetros como el ruido radar ILS ($\sigma$), la altitud de decisión ($\text{DH}$) y la velocidad objetivo de rodaje ($V_{\text{taxi}}$) con actualización inmediata de gráficas y métricas.

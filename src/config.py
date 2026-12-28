"""Parámetros del proyecto: escala maestra, cohortes, escenario simulado y umbrales."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
REPORTS = RAIZ / "reports"
IMG = REPORTS / "img"

SEMILLA = 2026

# Escala maestra: PD a 12 meses que el modelo asigna a cada grado de rating.
ESCALA_MAESTRA = {
    1: 0.0010,
    2: 0.0020,
    3: 0.0040,
    4: 0.0070,
    5: 0.0120,
    6: 0.0200,
    7: 0.0350,
    8: 0.0600,
    9: 0.1000,
    10: 0.1800,
}

# Cohorte de desarrollo (con la que se construyó el modelo) y cohortes de monitoreo.
# Cada cohorte es la foto de la cartera en diciembre de ese año; el default se
# observa en los 12 meses siguientes.
COHORTE_DESARROLLO = 2019
COHORTES_MONITOREO = [2020, 2021, 2022, 2023, 2024]
CLIENTES_POR_COHORTE = 15_000

# Distribución de clientes por grado en la cohorte de desarrollo.
DISTRIBUCION_DESARROLLO = [0.06, 0.10, 0.14, 0.16, 0.16, 0.13, 0.10, 0.07, 0.05, 0.03]

# Cuánto se inclina la distribución hacia grados peores en cada cohorte
# (0 = igual que en desarrollo). Ver distribucion_cohorte en generar_datos.py.
INCLINACION = {2019: 0.00, 2020: 0.01, 2021: 0.00, 2022: 0.03, 2023: 0.08, 2024: 0.16}

# Escenario "real" que el modelo no conoce: la PD verdadera es la PD asignada
# multiplicada por un factor del ciclo económico y, en algunos grados, por un
# factor de deterioro del modelo.
FACTOR_CICLO = {2019: 1.00, 2020: 1.20, 2021: 0.90, 2022: 1.00, 2023: 1.10, 2024: 1.25}
DETERIORO_GRADOS = {2023: {7: 1.25, 8: 1.25}, 2024: {6: 1.30, 7: 1.45, 8: 1.45}}

# Umbrales de las pruebas.
NIVEL_AMBAR = 0.05   # p-valor por debajo: ámbar
NIVEL_ROJO = 0.01    # p-valor por debajo: rojo
CORRELACION_ACTIVOS = 0.12  # rho del modelo de Vasicek para la prueba de cartera
PSI_VIGILAR = 0.10
PSI_CAMBIO = 0.25

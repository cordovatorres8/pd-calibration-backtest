"""Pruebas estadísticas de calibración y estabilidad de una PD."""

import numpy as np
from scipy import stats

import config


def binomial_pvalor(defaults: int, clientes: int, pd: float) -> float:
    """P(X >= defaults) si la PD fuera correcta. Valor bajo: la PD se queda corta."""
    if clientes == 0:
        return np.nan
    return float(stats.binom.sf(defaults - 1, clientes, pd))


def binomial_pvalor_inferior(defaults: int, clientes: int, pd: float) -> float:
    """P(X <= defaults) si la PD fuera correcta. Valor bajo: la PD es conservadora."""
    if clientes == 0:
        return np.nan
    return float(stats.binom.cdf(defaults, clientes, pd))


def jeffreys_pvalor(defaults: int, clientes: int, pd: float) -> float:
    """Prueba de Jeffreys: probabilidad, según la Beta(D+1/2, N-D+1/2), de que la PD real sea <= pd."""
    if clientes == 0:
        return np.nan
    return float(stats.beta.cdf(pd, defaults + 0.5, clientes - defaults + 0.5))


def jeffreys_intervalo(defaults: int, clientes: int, nivel: float = 0.95) -> tuple[float, float]:
    """Intervalo de Jeffreys para la tasa de default."""
    alfa = 1 - nivel
    a, b = defaults + 0.5, clientes - defaults + 0.5
    inferior = 0.0 if defaults == 0 else float(stats.beta.ppf(alfa / 2, a, b))
    superior = 1.0 if defaults == clientes else float(stats.beta.ppf(1 - alfa / 2, a, b))
    return inferior, superior


def semaforo(pvalor: float) -> str:
    if pvalor < config.NIVEL_ROJO:
        return "rojo"
    if pvalor < config.NIVEL_AMBAR:
        return "ambar"
    return "verde"


def hosmer_lemeshow(defaults, clientes, pd) -> tuple[float, int, float]:
    """Estadístico de Hosmer-Lemeshow por grado, con G grados de libertad (muestra de validación)."""
    d = np.asarray(defaults, dtype=float)
    n = np.asarray(clientes, dtype=float)
    p = np.asarray(pd, dtype=float)
    usar = n > 0
    d, n, p = d[usar], n[usar], p[usar]
    estadistico = float(np.sum((d - n * p) ** 2 / (n * p * (1 - p))))
    gl = int(usar.sum())
    return estadistico, gl, float(stats.chi2.sf(estadistico, gl))


def cartera_independiente_pvalor(defaults, clientes, pd) -> float:
    """Defaults totales vs esperados suponiendo defaults independientes (aproximación normal)."""
    d = np.asarray(defaults, dtype=float)
    n = np.asarray(clientes, dtype=float)
    p = np.asarray(pd, dtype=float)
    esperado = np.sum(n * p)
    varianza = np.sum(n * p * (1 - p))
    z = (d.sum() - esperado) / np.sqrt(varianza)
    return float(stats.norm.sf(z))


def vasicek_pvalor(tasa_observada: float, pd: float, rho: float = config.CORRELACION_ACTIVOS) -> float:
    """P(tasa de default >= observada) con el modelo de un factor de Vasicek (cartera grande)."""
    if tasa_observada <= 0:
        return 1.0
    if tasa_observada >= 1:
        return 0.0
    z = (np.sqrt(1 - rho) * stats.norm.ppf(tasa_observada) - stats.norm.ppf(pd)) / np.sqrt(rho)
    return float(stats.norm.sf(z))


def psi(esperado, actual, minimo: float = 1e-6) -> float:
    """Population Stability Index entre dos distribuciones (proporciones por grado)."""
    e = np.clip(np.asarray(esperado, dtype=float), minimo, None)
    a = np.clip(np.asarray(actual, dtype=float), minimo, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def lectura_psi(valor: float) -> str:
    if valor < config.PSI_VIGILAR:
        return "estable"
    if valor < config.PSI_CAMBIO:
        return "vigilar"
    return "cambio importante"

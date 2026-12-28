import numpy as np
import pytest
from scipy import stats

import config
import generar_datos
import pruebas


def test_binomial_coincide_con_suma_directa():
    n, d, p = 200, 7, 0.02
    directo = sum(stats.binom.pmf(k, n, p) for k in range(d, n + 1))
    assert pruebas.binomial_pvalor(d, n, p) == pytest.approx(directo)


def test_binomial_cero_defaults_no_rechaza():
    assert pruebas.binomial_pvalor(0, 500, 0.01) == pytest.approx(1.0)


def test_jeffreys_y_binomial_dan_lecturas_parecidas():
    p_bin = pruebas.binomial_pvalor(40, 1000, 0.03)
    p_jef = pruebas.jeffreys_pvalor(40, 1000, 0.03)
    assert p_bin < 0.10 and p_jef < 0.10
    assert abs(p_bin - p_jef) < 0.02


def test_intervalo_jeffreys_contiene_la_tasa_y_respeta_bordes():
    inferior, superior = pruebas.jeffreys_intervalo(12, 400)
    assert inferior < 12 / 400 < superior
    assert pruebas.jeffreys_intervalo(0, 400)[0] == 0.0
    assert pruebas.jeffreys_intervalo(400, 400)[1] == 1.0


def test_semaforo():
    assert pruebas.semaforo(0.20) == "verde"
    assert pruebas.semaforo(0.03) == "ambar"
    assert pruebas.semaforo(0.005) == "rojo"


def test_hosmer_lemeshow_perfecto_da_cero():
    n = np.array([1000, 2000, 500])
    p = np.array([0.01, 0.05, 0.20])
    estadistico, gl, pvalor = pruebas.hosmer_lemeshow(n * p, n, p)
    assert estadistico == pytest.approx(0.0)
    assert gl == 3
    assert pvalor == pytest.approx(1.0)


def test_vasicek_es_mas_tolerante_que_independencia():
    n = np.array([10_000])
    p = np.array([0.02])
    d = np.array([260])  # 2.6% observado vs 2% esperado
    assert pruebas.cartera_independiente_pvalor(d, n, p) < 0.01
    assert pruebas.vasicek_pvalor(0.026, 0.02, rho=0.12) > 0.10


def test_vasicek_mediana():
    # Con rho > 0 la mediana de la tasa de default queda por debajo de la PD.
    mediana = stats.norm.cdf(stats.norm.ppf(0.02) / np.sqrt(1 - 0.12))
    assert pruebas.vasicek_pvalor(mediana, 0.02, rho=0.12) == pytest.approx(0.5)


def test_psi():
    base = [0.2, 0.3, 0.5]
    assert pruebas.psi(base, base) == pytest.approx(0.0)
    assert pruebas.psi(base, [0.5, 0.3, 0.2]) > config.PSI_CAMBIO


def test_distribucion_sin_inclinacion_es_la_de_desarrollo():
    base = np.array(config.DISTRIBUCION_DESARROLLO) / sum(config.DISTRIBUCION_DESARROLLO)
    assert np.allclose(generar_datos.distribucion_cohorte(0.0), base)
    inclinada = generar_datos.distribucion_cohorte(0.2)
    assert inclinada[-1] > base[-1] and inclinada[0] < base[0]


def test_cartera_reproducible():
    a = generar_datos.generar_cartera()
    b = generar_datos.generar_cartera()
    assert a.equals(b)
    assert len(a) == config.CLIENTES_POR_COHORTE * (1 + len(config.COHORTES_MONITOREO))

"""Genera la cartera sintética: una fila por cliente y cohorte.

Cada cohorte es la foto de la cartera en diciembre de un año. Para cada cliente
se guarda el grado de rating, la PD que le asigna el modelo y si cayó en default
en los 12 meses siguientes.
"""

import numpy as np
import pandas as pd

import config


def distribucion_cohorte(inclinacion: float) -> np.ndarray:
    """Inclina la distribución de desarrollo hacia los grados peores.

    Cada grado g se multiplica por exp(inclinacion * (g - 5.5)) y se normaliza:
    con inclinación 0 queda igual; con valores positivos pesan más los grados altos.
    """
    base = np.array(config.DISTRIBUCION_DESARROLLO, dtype=float)
    base = base / base.sum()
    grados = np.arange(1, len(base) + 1)
    inclinada = base * np.exp(inclinacion * (grados - 5.5))
    return inclinada / inclinada.sum()


def pd_verdadera(cohorte: int, grado: int) -> float:
    """PD real del escenario simulado, que el modelo no conoce."""
    pd_asignada = config.ESCALA_MAESTRA[grado]
    factor = config.FACTOR_CICLO[cohorte] * config.DETERIORO_GRADOS.get(cohorte, {}).get(grado, 1.0)
    return min(pd_asignada * factor, 0.99)


def generar_cartera(semilla: int = config.SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    grados = np.array(sorted(config.ESCALA_MAESTRA))
    cohortes = [config.COHORTE_DESARROLLO] + config.COHORTES_MONITOREO
    bloques = []
    for cohorte in cohortes:
        probs = distribucion_cohorte(config.INCLINACION[cohorte])
        grado = rng.choice(grados, size=config.CLIENTES_POR_COHORTE, p=probs)
        pd_real = np.array([pd_verdadera(cohorte, g) for g in grados])[grado - 1]
        default = (rng.random(config.CLIENTES_POR_COHORTE) < pd_real).astype(int)
        bloques.append(
            pd.DataFrame(
                {
                    "cohorte": cohorte,
                    "grado": grado,
                    "pd_asignada": [config.ESCALA_MAESTRA[g] for g in grado],
                    "default_12m": default,
                }
            )
        )
    cartera = pd.concat(bloques, ignore_index=True)
    cartera.insert(0, "id_cliente", [f"C{i:06d}" for i in range(1, len(cartera) + 1)])
    return cartera


def main() -> None:
    config.DATA.mkdir(parents=True, exist_ok=True)
    cartera = generar_cartera()
    ruta = config.DATA / "cartera.csv"
    cartera.to_csv(ruta, index=False)
    resumen = cartera.groupby("cohorte").agg(clientes=("grado", "size"), defaults=("default_12m", "sum"))
    print(f"Cartera guardada en {ruta.relative_to(config.RAIZ)}: {len(cartera):,} filas")
    print(resumen.to_string())


if __name__ == "__main__":
    main()

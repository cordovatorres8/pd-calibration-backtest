"""Backtesting de calibración de la PD por grado y por cohorte, más estabilidad (PSI).

Lee data/cartera.csv y escribe en reports/ los cuadros, un resumen y los gráficos.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

import config
import pruebas

COLORES = {"verde": "#2e9e5b", "ambar": "#f0b429", "rojo": "#d64545"}
ORDEN_SEMAFORO = {"verde": 0, "ambar": 1, "rojo": 2}


def cargar_cartera() -> pd.DataFrame:
    return pd.read_csv(config.DATA / "cartera.csv")


def backtest_por_grado(cartera: pd.DataFrame) -> pd.DataFrame:
    tabla = (
        cartera.groupby(["cohorte", "grado"])
        .agg(clientes=("default_12m", "size"), defaults=("default_12m", "sum"), pd_asignada=("pd_asignada", "first"))
        .reset_index()
    )
    tabla["tasa_default"] = tabla["defaults"] / tabla["clientes"]
    tabla["defaults_esperados"] = tabla["clientes"] * tabla["pd_asignada"]
    intervalos = [pruebas.jeffreys_intervalo(d, n) for d, n in zip(tabla["defaults"], tabla["clientes"])]
    tabla["ic95_inferior"] = [i[0] for i in intervalos]
    tabla["ic95_superior"] = [i[1] for i in intervalos]
    tabla["p_binomial"] = [
        pruebas.binomial_pvalor(d, n, p) for d, n, p in zip(tabla["defaults"], tabla["clientes"], tabla["pd_asignada"])
    ]
    tabla["p_jeffreys"] = [
        pruebas.jeffreys_pvalor(d, n, p) for d, n, p in zip(tabla["defaults"], tabla["clientes"], tabla["pd_asignada"])
    ]
    tabla["p_conservadora"] = [
        pruebas.binomial_pvalor_inferior(d, n, p)
        for d, n, p in zip(tabla["defaults"], tabla["clientes"], tabla["pd_asignada"])
    ]
    tabla["semaforo"] = tabla["p_binomial"].map(pruebas.semaforo)
    tabla["semaforo_jeffreys"] = tabla["p_jeffreys"].map(pruebas.semaforo)
    return tabla


def distribucion_grados(cartera: pd.DataFrame) -> pd.DataFrame:
    conteo = pd.crosstab(cartera["grado"], cartera["cohorte"])
    return conteo / conteo.sum()


def backtest_cartera(por_grado: pd.DataFrame, distribucion: pd.DataFrame) -> pd.DataFrame:
    filas = []
    desarrollo = distribucion[config.COHORTE_DESARROLLO]
    for cohorte, g in por_grado.groupby("cohorte"):
        clientes = int(g["clientes"].sum())
        defaults = int(g["defaults"].sum())
        pd_media = float(np.sum(g["clientes"] * g["pd_asignada"]) / clientes)
        tasa = defaults / clientes
        hl, gl, p_hl = pruebas.hosmer_lemeshow(g["defaults"], g["clientes"], g["pd_asignada"])
        valor_psi = pruebas.psi(desarrollo, distribucion[cohorte])
        filas.append(
            {
                "cohorte": cohorte,
                "clientes": clientes,
                "defaults": defaults,
                "pd_media": pd_media,
                "tasa_default": tasa,
                "hl_estadistico": hl,
                "hl_gl": gl,
                "p_hosmer_lemeshow": p_hl,
                "p_cartera_independiente": pruebas.cartera_independiente_pvalor(
                    g["defaults"], g["clientes"], g["pd_asignada"]
                ),
                "p_cartera_vasicek": pruebas.vasicek_pvalor(tasa, pd_media),
                "grados_rojo": int((g["semaforo"] == "rojo").sum()),
                "grados_ambar": int((g["semaforo"] == "ambar").sum()),
                "psi": valor_psi,
                "lectura_psi": pruebas.lectura_psi(valor_psi),
            }
        )
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- gráficos

def nombre_cohorte(cohorte: int) -> str:
    return f"{cohorte}\n(desarrollo)" if cohorte == config.COHORTE_DESARROLLO else str(cohorte)


def grafico_calibracion(por_grado: pd.DataFrame, cohortes: list[int], ruta) -> None:
    piso = 2e-4
    fig, ejes = plt.subplots(1, len(cohortes), figsize=(6.2 * len(cohortes), 4.8), sharey=True)
    for eje, cohorte in zip(np.atleast_1d(ejes), cohortes):
        g = por_grado[por_grado["cohorte"] == cohorte]
        eje.plot(g["grado"], g["pd_asignada"], "-", color="#555555", lw=1.8, label="PD asignada (escala maestra)")
        for _, fila in g.iterrows():
            color = COLORES[fila["semaforo"]]
            if fila["defaults"] == 0:
                eje.plot(fila["grado"], piso, "v", color=color, ms=8, mfc="white")
                continue
            abajo = fila["tasa_default"] - fila["ic95_inferior"]
            arriba = fila["ic95_superior"] - fila["tasa_default"]
            eje.errorbar(
                fila["grado"], fila["tasa_default"], yerr=[[abajo], [arriba]], fmt="o", color=color, ms=7, capsize=3
            )
        eje.set_yscale("log")
        eje.set_ylim(piso * 0.7, 0.4)
        eje.set_xticks(range(1, 11))
        eje.set_xlabel("Grado de rating (1 = mejor)")
        eje.set_title(f"Cohorte {cohorte}")
        eje.grid(alpha=0.3, which="both")
    np.atleast_1d(ejes)[0].set_ylabel("PD y tasa de default observada (escala log)")
    manijas = [
        plt.Line2D([], [], color="#555555", lw=1.8, label="PD asignada"),
        plt.Line2D([], [], marker="o", ls="", color=COLORES["verde"], label="Observada: verde"),
        plt.Line2D([], [], marker="o", ls="", color=COLORES["ambar"], label="Observada: ámbar"),
        plt.Line2D([], [], marker="o", ls="", color=COLORES["rojo"], label="Observada: rojo"),
        plt.Line2D([], [], marker="v", ls="", color="#555555", mfc="white", label="Grado sin defaults"),
    ]
    fig.legend(handles=manijas, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Tasa de default observada con intervalo de Jeffreys al 95% frente a la PD asignada")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def grafico_semaforo(por_grado: pd.DataFrame, ruta) -> None:
    cohortes = sorted(por_grado["cohorte"].unique())
    codigos = por_grado.pivot(index="grado", columns="cohorte", values="semaforo").replace(ORDEN_SEMAFORO)
    codigos = codigos.astype(float)
    ratio = por_grado.pivot(index="grado", columns="cohorte", values="tasa_default") / por_grado.pivot(
        index="grado", columns="cohorte", values="pd_asignada"
    )
    fig, eje = plt.subplots(figsize=(8.4, 6.2))
    mapa = ListedColormap([COLORES["verde"], COLORES["ambar"], COLORES["rojo"]])
    eje.imshow(codigos.values, cmap=mapa, vmin=-0.5, vmax=2.5, aspect="auto")
    for i, grado in enumerate(codigos.index):
        for j, cohorte in enumerate(cohortes):
            eje.text(j, i, f"{ratio.loc[grado, cohorte]:.2f}x", ha="center", va="center", fontsize=9, color="black")
    eje.set_xticks(range(len(cohortes)), [nombre_cohorte(c) for c in cohortes])
    eje.set_yticks(range(len(codigos.index)), [f"Grado {g}" for g in codigos.index])
    eje.set_title("Semáforo de calibración (prueba binomial)\nNúmero = tasa de default observada / PD asignada")
    eje.set_xticks(np.arange(-0.5, len(cohortes)), minor=True)
    eje.set_yticks(np.arange(-0.5, len(codigos.index)), minor=True)
    eje.grid(which="minor", color="white", lw=2)
    eje.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def grafico_cartera(cartera_bt: pd.DataFrame, ruta) -> None:
    fig, eje = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(cartera_bt))
    eje.bar(x - 0.2, cartera_bt["pd_media"] * 100, width=0.4, color="#9aa5b1", label="PD media asignada")
    eje.bar(x + 0.2, cartera_bt["tasa_default"] * 100, width=0.4, color="#3e7cb1", label="Tasa de default observada")
    for xi, fila in zip(x, cartera_bt.itertuples()):
        eje.text(
            xi,
            max(fila.pd_media, fila.tasa_default) * 100 + 0.12,
            f"p indep. {fila.p_cartera_independiente:.3f}\np Vasicek {fila.p_cartera_vasicek:.2f}",
            ha="center",
            fontsize=8,
        )
    eje.set_xticks(x, [nombre_cohorte(c) for c in cartera_bt["cohorte"]])
    eje.set_ylabel("Porcentaje de clientes")
    eje.set_ylim(0, cartera_bt[["pd_media", "tasa_default"]].max().max() * 100 + 1.2)
    eje.set_title("Cartera completa: PD media frente a tasa de default observada")
    eje.legend(frameon=False, loc="upper left")
    eje.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def grafico_psi(distribucion: pd.DataFrame, cartera_bt: pd.DataFrame, ruta) -> None:
    ultima = config.COHORTES_MONITOREO[-1]
    fig, (izq, der) = plt.subplots(1, 2, figsize=(12, 4.6))
    grados = distribucion.index.values
    izq.bar(grados - 0.2, distribucion[config.COHORTE_DESARROLLO] * 100, width=0.4, color="#9aa5b1",
            label=f"{config.COHORTE_DESARROLLO} (desarrollo)")
    izq.bar(grados + 0.2, distribucion[ultima] * 100, width=0.4, color="#3e7cb1", label=str(ultima))
    izq.set_xticks(grados)
    izq.set_xlabel("Grado de rating (1 = mejor)")
    izq.set_ylabel("Porcentaje de clientes")
    izq.set_title("Distribución por grado")
    izq.legend(frameon=False)
    izq.grid(axis="y", alpha=0.3)

    monitoreo = cartera_bt[cartera_bt["cohorte"] != config.COHORTE_DESARROLLO]
    colores = ["#2e9e5b" if v < config.PSI_VIGILAR else "#f0b429" if v < config.PSI_CAMBIO else "#d64545"
               for v in monitoreo["psi"]]
    der.bar(monitoreo["cohorte"].astype(str), monitoreo["psi"], color=colores)
    der.axhline(config.PSI_VIGILAR, color="#f0b429", ls="--", lw=1.2, label=f"Vigilar ({config.PSI_VIGILAR})")
    der.axhline(config.PSI_CAMBIO, color="#d64545", ls="--", lw=1.2, label=f"Cambio importante ({config.PSI_CAMBIO})")
    for c, v in zip(monitoreo["cohorte"].astype(str), monitoreo["psi"]):
        der.text(c, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    der.set_ylim(0, max(config.PSI_CAMBIO, monitoreo["psi"].max()) * 1.2)
    der.set_title(f"PSI frente a la cohorte {config.COHORTE_DESARROLLO}")
    der.set_ylabel("PSI")
    der.legend(frameon=False, loc="upper left")
    der.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- resumen

def pct(x: float, dec: int = 2) -> str:
    return f"{x * 100:.{dec}f}"


def escribir_resumen(por_grado: pd.DataFrame, cartera_bt: pd.DataFrame, ruta) -> None:
    lineas = ["# Resumen del backtesting de PD", "", "## Cartera por cohorte", ""]
    lineas.append(
        "| Cohorte | Clientes | Defaults | PD media (%) | Tasa observada (%) | p Hosmer-Lemeshow | p cartera independiente "
        "| p cartera Vasicek | Grados rojo | Grados ámbar | PSI | Lectura PSI |"
    )
    lineas.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for f in cartera_bt.itertuples():
        lineas.append(
            f"| {f.cohorte} | {f.clientes:,} | {f.defaults:,} | {pct(f.pd_media)} | {pct(f.tasa_default)} "
            f"| {f.p_hosmer_lemeshow:.4f} | {f.p_cartera_independiente:.4f} | {f.p_cartera_vasicek:.4f} "
            f"| {f.grados_rojo} | {f.grados_ambar} | {f.psi:.3f} | {f.lectura_psi} |"
        )
    for cohorte, g in por_grado.groupby("cohorte"):
        lineas += ["", f"## Cohorte {cohorte} por grado", ""]
        lineas.append(
            "| Grado | Clientes | Defaults | Esperados | PD asignada (%) | Tasa observada (%) | IC 95% Jeffreys (%) "
            "| p binomial | p Jeffreys | Semáforo |"
        )
        lineas.append("|---:|---:|---:|---:|---:|---:|---|---:|---:|---|")
        for f in g.itertuples():
            lineas.append(
                f"| {f.grado} | {f.clientes:,} | {f.defaults} | {f.defaults_esperados:.1f} | {pct(f.pd_asignada)} "
                f"| {pct(f.tasa_default)} | {pct(f.ic95_inferior)} a {pct(f.ic95_superior)} "
                f"| {f.p_binomial:.4f} | {f.p_jeffreys:.4f} | {f.semaforo} |"
            )
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")


def main() -> None:
    config.IMG.mkdir(parents=True, exist_ok=True)
    cartera = cargar_cartera()
    por_grado = backtest_por_grado(cartera)
    distribucion = distribucion_grados(cartera)
    cartera_bt = backtest_cartera(por_grado, distribucion)

    por_grado.round(6).to_csv(config.REPORTS / "backtest_por_grado.csv", index=False)
    cartera_bt.round(6).to_csv(config.REPORTS / "backtest_cartera.csv", index=False)
    (distribucion * 100).round(3).rename_axis(index="grado").to_csv(config.REPORTS / "distribucion_grados.csv")
    escribir_resumen(por_grado, cartera_bt, config.REPORTS / "resumen.md")

    grafico_calibracion(por_grado, [2022, config.COHORTES_MONITOREO[-1]], config.IMG / "calibracion.png")
    grafico_semaforo(por_grado, config.IMG / "semaforo.png")
    grafico_cartera(cartera_bt, config.IMG / "cartera.png")
    grafico_psi(distribucion, cartera_bt, config.IMG / "psi.png")

    columnas = ["cohorte", "defaults", "pd_media", "tasa_default", "p_hosmer_lemeshow",
                "p_cartera_independiente", "p_cartera_vasicek", "grados_rojo", "grados_ambar", "psi"]
    print(cartera_bt[columnas].round(4).to_string(index=False))
    print(f"\nSalidas en {config.REPORTS.relative_to(config.RAIZ)}/")


if __name__ == "__main__":
    main()

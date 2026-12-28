# Backtesting de calibración de la PD

Proyecto en Python que revisa si la **probabilidad de default (PD)** que asigna un modelo de rating **se cumple en la realidad**. Para cada grado de rating y cada año se compara la PD asignada con la tasa de default observada en los 12 meses siguientes, y se decide con pruebas estadísticas si la diferencia es ruido o una señal de que el modelo se quedó corto.

Trabaja con una cartera **sintética** de 90,000 observaciones (15,000 clientes por año, de 2019 a 2024) generada por un script, así que puedes replicarlo de principio a fin sin datos reales.

Está pensado para quien empieza en riesgo de crédito y quiere entender, con código corto, cómo se arma el **semáforo de calibración** que se usa en el monitoreo de modelos de PD.

## Objetivo

- Entender qué significa que una PD esté "bien calibrada" y cómo se mide.
- Aplicar las pruebas más usadas: **binomial**, **Jeffreys**, **Hosmer-Lemeshow** y una prueba de cartera con **correlación de Vasicek**.
- Pintar un **semáforo** (verde, ámbar, rojo) por grado y por año.
- Medir con el **PSI** si la cartera actual se parece a la cartera con la que se construyó el modelo.
- Leer los resultados con criterio: falsas alarmas, grados con pocos clientes y efecto del ciclo económico.

## ¿Qué aprenderás?

| Tema | Dónde está |
|---|---|
| Simular una cartera con grados de rating y defaults | `src/generar_datos.py` |
| Prueba binomial y prueba de Jeffreys por grado | `binomial_pvalor` y `jeffreys_pvalor` en `src/pruebas.py` |
| Intervalo de confianza de la tasa de default | `jeffreys_intervalo` |
| Prueba de Hosmer-Lemeshow para todos los grados a la vez | `hosmer_lemeshow` |
| Prueba de cartera con y sin correlación entre defaults | `cartera_independiente_pvalor` y `vasicek_pvalor` |
| Estabilidad de la población (PSI) | `psi` |
| Cuadros, resumen y gráficos | `src/backtest.py` |
| Pruebas que validan los cálculos | `tests/test_pruebas.py` |

## Cómo funciona

```mermaid
flowchart LR
    A["generar_datos.py<br/>15,000 clientes por año"] --> B["data/cartera.csv<br/>grado, PD asignada, default 12m"]
    B --> C["Defaults y clientes<br/>por año y grado"]
    C --> D["Binomial y Jeffreys<br/>por grado"]
    D --> E["Semáforo<br/>verde, ámbar, rojo"]
    C --> F["Hosmer-Lemeshow y<br/>prueba de cartera"]
    B --> G["Distribución por grado<br/>vs año de desarrollo"]
    G --> H["PSI"]
    E --> I["reports/ con CSV,<br/>resumen y gráficos"]
    F --> I
    H --> I
```

### Los datos

`data/cartera.csv` tiene una fila por cliente y año:

| id_cliente | cohorte | grado | pd_asignada | default_12m |
|---|---:|---:|---:|---:|
| C000001 | 2019 | 3 | 0.004 | 0 |
| C000002 | 2019 | 6 | 0.02 | 0 |

- **cohorte** es la foto de la cartera en diciembre de ese año. El default se observa en los 12 meses siguientes: la cohorte 2024 se mira hasta diciembre de 2025.
- **grado** va de 1 (mejor) a 10 (peor). Cada grado tiene una PD fija en la **escala maestra**, que va de 0.10% en el grado 1 a 18% en el grado 10 (`src/config.py`).
- **default_12m** vale 1 si el cliente cayó en default en esos 12 meses.
- La cohorte **2019** es la de **desarrollo**: con ella se construyó el modelo. De 2020 a 2024 son cohortes de **monitoreo**.

El script simula un escenario que el modelo no conoce: un año malo (2020), un año bueno (2021), un deterioro del modelo en los grados 7 y 8 en 2023 y del 6 al 8 en 2024, y una cartera que en 2024 se mueve hacia grados peores. Los factores están en `src/config.py`.

### Las pruebas

En cada grado hay $N$ clientes, $D$ defaults y una PD asignada. La pregunta es: si la PD fuera correcta, ¿qué tan raro sería ver $D$ defaults o más?

**Prueba binomial.** Si los defaults son independientes, el número de defaults sigue una binomial y el p-valor es:

$$
p_{\mathrm{binomial}} = P(X \ge D) = \sum_{k=D}^{N} \binom{N}{k} \mathrm{PD}^{k} (1-\mathrm{PD})^{N-k}
$$

**Prueba de Jeffreys.** Mira el mismo problema desde el lado bayesiano: con lo observado, la tasa de default real sigue una distribución Beta, y el p-valor es la probabilidad de que esa tasa real sea menor o igual a la PD asignada:

$$
\mathrm{DR} \sim \mathrm{Beta}\left(D + \frac{1}{2},\ N - D + \frac{1}{2}\right), \qquad p_{\mathrm{Jeffreys}} = P(\mathrm{DR} \le \mathrm{PD})
$$

La misma Beta da el **intervalo de confianza al 95%** que se dibuja en los gráficos.

En los dos casos, un p-valor bajo dice que la PD **se queda corta** (subestima el riesgo). Con eso se arma el semáforo:

| p-valor | Color | Lectura |
|---|---|---|
| 5% o más | verde | la diferencia cabe en el azar |
| entre 1% y 5% | ámbar | vigilar |
| menos de 1% | rojo | la PD está subestimada |

Estos umbrales son comunes en la práctica; cada banco fija los suyos en su política de validación.

**Hosmer-Lemeshow.** Junta los $G$ grados en un solo número. Como los datos de monitoreo no se usaron para construir el modelo, se compara con una chi-cuadrado de $G$ grados de libertad (no $G-2$):

$$
\mathrm{HL} = \sum_{g=1}^{G} \frac{\left(D_g - N_g \mathrm{PD}_g\right)^2}{N_g \mathrm{PD}_g \left(1-\mathrm{PD}_g\right)}
$$

**Prueba de cartera.** Compara los defaults totales con los esperados. Primero suponiendo defaults independientes y luego con el **modelo de un factor de Vasicek**, que reconoce que en un año malo todos los clientes caen a la vez (correlación de activos $\rho$, aquí 0.12):

$$
P(\mathrm{DR} \ge x) = 1 - \Phi\left(\frac{\sqrt{1-\rho}\ \Phi^{-1}(x) - \Phi^{-1}(\overline{\mathrm{PD}})}{\sqrt{\rho}}\right)
$$

donde $x$ es la tasa de default observada de la cartera y $\overline{\mathrm{PD}}$ la PD media asignada.

**PSI (Population Stability Index).** Compara la proporción de clientes de cada grado en el año actual ($a_g$) con la del año de desarrollo ($e_g$):

$$
\mathrm{PSI} = \sum_{g=1}^{G} \left(a_g - e_g\right) \ln\frac{a_g}{e_g}
$$

Menos de 0.10 es estable, entre 0.10 y 0.25 hay que vigilar y más de 0.25 es un cambio importante.

## Estructura

```text
pd-calibration-backtest/
├── src/
│   ├── config.py           # escala maestra, cohortes, escenario y umbrales
│   ├── generar_datos.py    # crea data/cartera.csv
│   ├── pruebas.py          # binomial, Jeffreys, Hosmer-Lemeshow, Vasicek, PSI
│   └── backtest.py         # arma los cuadros, el resumen y los gráficos
├── data/
│   └── cartera.csv
├── reports/
│   ├── backtest_por_grado.csv
│   ├── backtest_cartera.csv
│   ├── distribucion_grados.csv
│   ├── resumen.md
│   └── img/                # gráficos PNG
├── tests/
│   └── test_pruebas.py
└── requirements.txt
```

## Pasos para replicarlo

1. Clona el repositorio y entra a la carpeta.

   ```bash
   git clone https://github.com/cordovatorres8/pd-calibration-backtest.git
   cd pd-calibration-backtest
   ```

2. Crea un entorno virtual e instala las librerías. Necesitas Python 3.10 o más reciente.

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Mac o Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Genera la cartera sintética. La semilla es fija, así que obtendrás los mismos datos.

   ```bash
   python src/generar_datos.py
   ```

4. Corre el backtesting. Las salidas quedan en `reports/`.

   ```bash
   python src/backtest.py
   ```

5. Corre las pruebas.

   ```bash
   python -m pytest -q
   ```

## Resultados

### Cartera completa

| Cohorte | Defaults | PD media (%) | Tasa observada (%) | p Hosmer-Lemeshow | p cartera independiente | p cartera Vasicek | PSI |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 (desarrollo) | 402 | 2.51 | 2.68 | 0.349 | 0.083 | 0.33 | 0.000 |
| 2020 | 425 | 2.45 | 2.83 | 0.096 | 0.001 | 0.30 | 0.003 |
| 2021 | 346 | 2.46 | 2.31 | 0.799 | 0.897 | 0.39 | 0.002 |
| 2022 | 424 | 2.68 | 2.83 | 0.473 | 0.125 | 0.34 | 0.005 |
| 2023 | 534 | 2.99 | 3.56 | menos de 0.001 | menos de 0.001 | 0.29 | 0.027 |
| 2024 | 836 | 3.76 | 5.57 | menos de 0.001 | menos de 0.001 | 0.20 | 0.135 |

![PD media frente a tasa de default observada](reports/img/cartera.png)

- **De 2019 a 2022 casi no hay problemas:** Hosmer-Lemeshow no rechaza en ningún año, la tasa observada queda cerca de la PD media y en el semáforo solo hay un rojo (grado 8 en 2020).
- **2020 es el caso que enseña más.** La prueba de cartera con defaults independientes rechaza (p = 0.001), pero Hosmer-Lemeshow no (p = 0.096). En un año malo todos los grados suben un poco a la vez; eso pesa en la suma total, pero grado por grado la subida cabe en el azar salvo en el grado 8.
- **2023 y 2024 fallan** en Hosmer-Lemeshow y en la prueba de cartera independiente. En 2024 se observa 5.57% contra 3.76% esperado.
- **La prueba con correlación de Vasicek nunca rechaza**, ni siquiera en 2024. Con correlación, la tasa de default de un solo año puede moverse mucho, así que una sola observación anual casi nunca basta para rechazar. Por eso el monitoreo mira los grados y varios años seguidos, no solo el total de la cartera.

### Semáforo por grado

![Semáforo de calibración por grado y año](reports/img/semaforo.png)

- **El deterioro se ve donde ocurrió.** En 2023 se ponen en rojo los grados 7 y 8 y en ámbar el 6; en 2024 están en rojo del 6 al 10 (con tasas observadas de hasta 1.81 veces la PD asignada) y en ámbar el 4.
- **Hay falsas alarmas.** En 2019, el mismo año en que se construyó el modelo y donde la PD es correcta por diseño, el grado 8 sale ámbar (p binomial 0.0101). Con 10 grados y 6 años se hacen 60 pruebas; si la PD fuera correcta en todas, alrededor de tres podrían salir en ámbar o rojo solo por azar. Un ámbar aislado se vigila; un rojo que se repite o grados vecinos en rojo son una señal.
- **Jeffreys es un poco más exigente que la binomial.** En ese mismo caso de 2019, Jeffreys da 0.0086 y lo pinta rojo. La columna `semaforo_jeffreys` de `reports/backtest_por_grado.csv` muestra las dos lecturas.
- **Los grados buenos tienen poca información.** En 2024 el grado 1 tiene 1 default en 438 clientes: la tasa observada es 2.28 veces la PD, pero el intervalo va de 0.02% a 1.06% y la prueba no puede decir nada. Con PD muy bajas hacen falta muchos clientes o varios años juntos.

![Tasa de default observada frente a la PD asignada, 2022 y 2024](reports/img/calibracion.png)

En 2022 los puntos caen cerca de la línea de la escala maestra y todos los intervalos la cruzan. En 2024 los grados 6 a 10 quedan por encima y sus intervalos ya no la tocan. El triángulo vacío marca un grado sin defaults, que en escala logarítmica no se puede dibujar en cero.

### Estabilidad de la cartera (PSI)

![Distribución por grado y PSI](reports/img/psi.png)

El PSI se mantiene por debajo de 0.03 hasta 2023 y sube a **0.135** en 2024: hay más clientes en los grados 6 a 10 que en el año de desarrollo. El PSI no dice si la PD está bien o mal; dice que la cartera cambió y que conviene revisar si el modelo sigue representando a la población actual.

El detalle completo, grado por grado y año por año, está en `reports/resumen.md`.

> Los datos son sintéticos. Los clientes, grados y defaults no corresponden a personas ni empresas reales.

## Supuestos y límites

- **Defaults independientes en la binomial y Jeffreys.** En la realidad hay correlación y estas pruebas rechazan más de la cuenta en años malos. La prueba de Vasicek muestra el otro extremo.
- **Una sola cola.** El semáforo solo busca PD subestimadas, que es el riesgo que más preocupa. Una PD demasiado conservadora también es un error de calibración; el p-valor de esa cola está en la columna `p_conservadora`.
- **Hosmer-Lemeshow con pocos defaults esperados.** En los grados 1 y 2 se esperan menos de 5 defaults por año y la aproximación chi-cuadrado pierde precisión.
- **PD point-in-time o through-the-cycle.** Para IFRS 9 la PD debe seguir el ciclo, así que un año malo que se escapa es un problema. Para capital regulatorio (Basilea) la PD es de largo plazo y se espera que un año malo quede por encima; ahí pesa más el promedio de varios años.
- **Solo calibración.** Este proyecto no mide el poder discriminante (por ejemplo, el AUC o el Gini), que responde otra pregunta: si el modelo ordena bien a los buenos y a los malos clientes.

## Ideas para seguir practicando

- Juntar varios años por grado y repetir las pruebas con la tasa de default de largo plazo.
- Calcular el AUC y el Gini por año a partir de los grados y ver si el modelo sigue ordenando bien aunque la calibración falle.
- Recalibrar la escala maestra de 2024 (por ejemplo, multiplicando las PD por un factor) y volver a correr el semáforo.
- Cambiar la correlación $\rho$ en `src/config.py` y ver desde qué valor la prueba de Vasicek empieza a rechazar en 2024.

## Licencia

MIT.

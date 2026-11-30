---
title: Reproducibilidad del Entregable 3
---

Este capítulo amplía el [capítulo 22](22-reproducibilidad.md), que cubre el Entregable 2, con lo que añade el Entregable 3: el modelo original y sus ablaciones, la evaluación ampliada, la exportación y el cómputo total. Todos los parámetros están en `configs/`, la lógica en `src/`, y los notebooks solo llaman funciones y muestran resultados. Las tablas del Entregable 3 las genera el notebook 25 (sección 10) en `outputs/reproduce/e3_*.csv`.

## Entorno

El entorno de entrenamiento, exportación y pruebas es el contenedor del `Dockerfile`: Python 3.11.18 (`python:3.11.18-slim-bookworm`), uv 0.13.10 y `uv sync --frozen` con las versiones exactas de `uv.lock`. Los datos y los resultados se montan como volúmenes. `requirements-train.txt` es la exportación de `uv.lock` para instalar sin uv, y `dashboard/requirements.txt` contiene solo las dependencias de inferencia del dashboard.

Las versiones que registra cada corrida en `run_info.json` (`environment`) son las mismas en las 129 corridas de `outputs/runs/` y `outputs/archivo/`: Python 3.11.18, TensorFlow 2.20.0, Keras 3.15.1, CUDA 12.5.1 y cuDNN 9. La exportación registra tf2onnx 1.17.0 y ONNX Runtime 1.32.0 (`artifacts/<modelo>/metadata.json` → `versions`). Las corridas se hicieron en dos GPU, también registradas en `run_info.json`:

- **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (capacidad de cómputo 8.6): ajuste y corridas definitivas de MobileNetV2, ResNet-50, Inception-V3, ConvNeXt-Tiny, EfficientNet-B0 y los dos baselines.
- **NVIDIA L4** (capacidad 8.9): ajuste y corridas definitivas de VGG-16, DenseNet-201 y ViT-B/16, y las corridas de cci y de sus ablaciones (v1 y v2).

La [](#tbl-e3-computo) detalla qué corrió en cada GPU.

## Semillas y determinismo

- Semilla global: `seed` = 42 (`configs/base.yaml`).
- Corridas definitivas: semilla 0 en los pliegues 0 a 4 (`final.seeds` = [0], `final.folds` = [0, 1, 2, 3, 4]; desviación D3).
- Ajuste: muestreador con semilla 2026 (`train.tuning.sampler_seed`).
- Bootstrap por lesión, conformal, OOD y FP16: semilla 2026.

`train.deterministic` = false y `train.mixed_precision` = true (la capa CCI en float32). Por eso repetir una corrida en GPU no da resultados idénticos bit a bit. La variabilidad entre corridas incluye ese no determinismo además de la partición (capítulo 7, «Reproducibilidad»).

## Hiperparámetros y número de ejecuciones

Cada modelo del benchmark se ajustó con búsqueda aleatoria de 6 configuraciones (desviación D1), todas sobre el pliegue de validación 0 con la semilla 0, hasta 15 épocas de la fase B (`train.tuning.max_epochs`). El espacio de búsqueda está en `outputs/tuning/<modelo>/best.json` → `tuning.space`:

| Hiperparámetro | Distribución | Rango |
|---|---|---|
| Tasa de aprendizaje | log-uniforme | $[10^{-5}, 10^{-3}]$ |
| Decaimiento de pesos | log-uniforme | $[10^{-6}, 10^{-3}]$ |
| Dropout | elección | {0,0; 0,2; 0,4} |

El entrenamiento tiene dos fases, iguales para todos los modelos:

- **Fase A:** 5 épocas con el backbone congelado y tasa de $10^{-3}$.
- **Fase B:** hasta 30 épocas con todo descongelado, decaimiento coseno y parada temprana sobre la BA de validación, con paciencia 5 y restauración de los mejores pesos.

El modelo original y sus ablaciones no tienen ajuste propio. Usan los hiperparámetros del backbone (`outputs/tuning/vit_b16/best.json`, ensayo 1: tasa $5{,}51 \times 10^{-5}$, decaimiento $1{,}16 \times 10^{-5}$ y dropout 0,2; desviación D4) y `jit_compile: false` ([](../experiments/design_log.md)).

Hay 5 corridas definitivas por modelo, 65 en total para los 13 modelos (`outputs/final/<modelo>/summary.csv`). El ajuste suma 49 configuraciones: 6 por cada uno de los 8 modelos del benchmark, más la configuración t06 de MobileNetV2, que se evaluó antes de D1, se conserva y queda excluida de la selección. La versión preliminar v1 de cci añade 15 corridas archivadas (`outputs/archivo/cci_mobilenetv2/`).

## Dispersión entre corridas

La [](#tbl-e3-dispersion) muestra la dispersión de la métrica primaria según la tabla maestra (`outputs/benchmark_e2/tabla_maestra.csv`). La tabla maestra reúne, en formato largo y para cada modelo, las 11 métricas de `e2_stats.table_metrics` en test: media, desviación estándar, IC 95 % por t de Student y, para la exactitud balanceada, IC 95 % por bootstrap por lesión. Es la que lee el dashboard.

:::{table} Exactitud balanceada en test: media, desviación estándar entre las 5 corridas e IC 95 % (t de Student y bootstrap por lesión). Fuente: `outputs/benchmark_e2/tabla_maestra.csv`.
:label: tbl-e3-dispersion

| Modelo | Media | Desv. est. | IC 95 % (t) | IC 95 % (lesión) |
|---|---|---|---|---|
| mobilenetv2 | 0,6316 | 0,0160 | [0,6117; 0,6515] | [0,5814; 0,6844] |
| resnet50 | 0,6434 | 0,0155 | [0,6241; 0,6627] | [0,5896; 0,7023] |
| vgg16 | 0,6423 | 0,0377 | [0,5955; 0,6890] | [0,5877; 0,7008] |
| densenet201 | 0,6837 | 0,0134 | [0,6671; 0,7003] | [0,6299; 0,7399] |
| inceptionv3 | 0,6382 | 0,0312 | [0,5994; 0,6769] | [0,5932; 0,6875] |
| convnext_tiny | 0,6792 | 0,0292 | [0,6430; 0,7155] | [0,6210; 0,7393] |
| vit_b16 | 0,6709 | 0,0190 | [0,6473; 0,6944] | [0,6133; 0,7296] |
| efficientnetb0 | 0,6490 | 0,0229 | [0,6206; 0,6775] | [0,6007; 0,7024] |
| trivial | 0,1429 | 0,0000 | [0,1429; 0,1429] | [0,1429; 0,1429] |
| logreg | 0,5606 | 0,0148 | [0,5422; 0,5789] | [0,4989; 0,6245] |
| cci | 0,6286 | 0,0096 | [0,6167; 0,6405] | [0,5673; 0,6933] |
| cci_fixed_p | 0,6402 | 0,0082 | [0,6300; 0,6505] | [0,5789; 0,7045] |
| cci_uniform_weights | 0,6665 | 0,0353 | [0,6228; 0,7103] | [0,6139; 0,7209] |
:::

## Tiempo de cómputo y consumo energético

El tiempo de cómputo es la suma de `train_time_s.total` de los 129 `run_info.json` de `outputs/runs/` y `outputs/archivo/cci_mobilenetv2/runs/`. Incluye las corridas de ajuste y las definitivas, pero no las mediciones de costo y velocidad, la robustez, la interpretabilidad, la exportación ni el análisis estadístico. La [](#tbl-e3-computo) lo desglosa.

:::{table} Horas de entrenamiento por GPU y tipo de corrida (suma de `train_time_s.total` de los `run_info.json`).
:label: tbl-e3-computo

| GPU | Tipo | Corridas | Horas |
|---|---|---|---|
| RTX 3050 6GB Laptop | Ajuste | 31 | 7,69 |
| RTX 3050 6GB Laptop | Definitivas | 35 | 4,30 |
| NVIDIA L4 | Ajuste | 18 | 5,22 |
| NVIDIA L4 | Definitivas (cci con ViT-B/16, ablaciones, DenseNet-201, VGG-16 y ViT-B/16) | 30 | 11,50 |
| NVIDIA L4 | Definitivas archivadas (v1 de cci con MobileNetV2) | 15 | 1,45 |
| **Total** | | **129** | **30,17** |
:::

El consumo energético se estima como las horas de GPU por la potencia nominal de cada GPU:

$$
E = \sum_{g} h_g \, P_g,
$$ (energia)

donde $h_g$ son las horas de entrenamiento en la GPU $g$ y $P_g$ su potencia nominal.

- **NVIDIA L4:** potencia nominal (TDP) de 72 W.
- **RTX 3050 Laptop:** su potencia gráfica total depende del fabricante del portátil, entre 35 y 80 W según la especificación de NVIDIA. Se toma el máximo, 80 W, como cota superior.

Con la ecuación {eq}`energia`:

- RTX 3050 Laptop: $11{,}99 \text{ h} \times 80 \text{ W} \approx 0{,}96$ kWh.
- L4: $18{,}17 \text{ h} \times 72 \text{ W} \approx 1{,}31$ kWh.
- Total: **unos 2,27 kWh**. Con 35 W para la RTX 3050 Laptop, el total baja a unos 1,73 kWh.

El cálculo supone que la GPU trabaja a su potencia nominal durante todo el entrenamiento, por lo que tiende a sobrestimar el consumo de la GPU. Por otro lado, no incluye la CPU, la memoria, la pantalla ni la eficiencia del centro de datos (PUE), y no se midió el consumo real.

## Datos y código

- **Archivo citable:** [DOI 10.5281/zenodo.24667778](https://doi.org/10.5281/zenodo.24667778). Corresponde a la release [v0.3.1](https://github.com/luencaro/skin-lesion-dl/releases/tag/v0.3.1), con el cierre documental del E3. La versión anterior v0.3.0 se conserva en [su depósito](https://doi.org/10.5281/zenodo.24664240). Los cambios posteriores a una publicación no modifican sus archivos archivados.
- **Dashboard:** [Cromia](https://skin-lesion-dashboard.onrender.com).

- **Código:** [github.com/luencaro/skin-lesion-dl](https://github.com/luencaro/skin-lesion-dl/), con la licencia de `LICENSE` y la cita en `CITATION.cff`. El protocolo está congelado en el tag `e3-protocolo` y el estándar en `e3-estandar`.
- **Datos:** HAM10000, versión 4 en Harvard Dataverse ([doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)), con descarga manual en `data/raw/` y verificación con `python -m src.verify_data` (SHA-256 de `data/hashes.json`). La partición es `data/splits.csv`, con su hash en `data/splits_hash.json`.
- **Resultados:** se versionan las salidas livianas de `outputs/` y los `metadata.json` de `artifacts/`. Los pesos (`model.weights.h5`) y los `.onnx` de `artifacts/` no se versionan por tamaño.

## Comandos del Entregable 3

1. Pasos del capítulo 22 para el benchmark.
2. Modelo original y ablaciones: `python -m src.final --model cci`, `--model cci_fixed_p` y `--model cci_uniform_weights`.
3. `python -m src.cost --model cci` (y variantes) y `python -m src.robustness --model cci` (y variantes).
4. Interpretabilidad de cci: `python -m src.interpret --model densenet201 --model cci`, con `interpretability.batch_size` = 4 en una configuración temporal. DenseNet-201 va primero para que la muestra de imágenes sea la de DenseNet-201. Los mapas se copian a `outputs/interpretability/cci/`.
5. Exportación: `python -m src.export --model <modelo> --fp16`, un modelo por proceso, y `python -m src.export_dashboard`.
6. Notebook 25 completo: `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 book/25-modelo-original-implementacion.ipynb`. Genera `outputs/reproduce/e3_*.csv`.
7. Pruebas: `uv run pytest tests/ --junitxml=outputs/tests/junit.xml -q`.

## Lista de verificación de reproducibilidad

Los estados y la mayoría de los ítems son los del capítulo 22. Aquí se indican los que cambian o se añaden con el Entregable 3.

| Ítem | Estado | Evidencia |
|---|---|---|
| Estándar y protocolo congelados antes de las corridas definitivas | cumple | tags `e3-estandar` y `e3-protocolo` (2026-11-26); primera corrida de cci el 2026-11-28 |
| Bitácora de variantes de diseño con Nd | cumple | `experiments/design_log.md` (Nd = 2) |
| Variante final fijada sin mirar el test | cumple | regla del capítulo 24 aplicada con validación; commit `4b9b348` anterior a toda corrida de cci |
| Dependencias con versiones exactas y contenedor | cumple | `uv.lock`, `requirements-train.txt`, `Dockerfile` |
| Versiones del entorno registradas por corrida | cumple | `run_info.json` → `environment` |
| Semillas fijadas y registradas | cumple | `seed`, `final.seeds`, `train.tuning.sampler_seed`; `config.yaml` de cada corrida |
| Determinismo de GPU | parcial | `train.deterministic: false` |
| Número de corridas justificado por potencia | desviación | 5 corridas (D3); potencia y DMD a posteriori en `outputs/reproduce/e3_r3_potencia.csv` |
| Al menos 10 semillas | desviación | 1 semilla × 5 pliegues (D3) |
| Familia completa de contrastes con Holm y tres pruebas por contraste | cumple | `outputs/reproduce/e3_r3_contrastes.csv` |
| Tamaños de efecto con IC | cumple | d de Cohen, delta de Cliff y A12 con IC en `e3_r3_contrastes.csv` |
| Ablaciones | parcial | `cci_fixed_p` y `cci_uniform_weights`; `cci_no_invariance` y `cci_shades_of_gray` sin entrenar |
| Evaluación en conjuntos externos | desviación | no se evaluó ninguno de los tres conjuntos del protocolo (D5 preveía solo evaluación externa) |
| Calibración, conformal, robustez e interpretabilidad del modelo original | cumple | `outputs/reproduce/e3_temperatura.csv`, `e3_conforme_global.csv`, `e3_robustez_indice.csv`, `e3_ganancia_canal.csv`, `e3_interpretabilidad.csv` |
| Prueba de ida y vuelta de la exportación | cumple | `artifacts/<modelo>/metadata.json` → `roundtrip` ([capítulo 28](28-dashboard-despliegue.md)) |
| Pruebas unitarias | cumple | `outputs/tests/junit.xml` |
| Regeneración de las tablas del Entregable 3 con código | cumple | notebook 25, sección 10 |
| Tiempo de cómputo y energía | cumple | [](#tbl-e3-computo) y ecuación {eq}`energia` |
| Reproducción independiente | parcial, satisfactoria para análisis | seis tablas regeneradas en CPU; acta firmada, sección siguiente |

## Reproducción independiente

El 29/11/2026, José Manuel Menco Galván (científico de datos), ajeno al diseño y desarrollo, verificó el commit `6875531b786ebcb4c8ecdd7336ce65582758f4b5` en Windows 11, Python 3.11.5 y CPU. El intento de `uv sync --frozen` falló por incompatibilidad de un paquete CUDA y la descarga alternativa por conectividad; se utilizaron NumPy 2.2.4, pandas 2.2.3, SciPy 1.15.2 y scikit-learn 1.6.1 con adaptador de importaciones, sin modificar el código original ni el lockfile.

| Tabla | Valores comparados | Discrepancia absoluta máxima |
|---|---:|---:|
| Tabla maestra E2 y E3 (143 filas; 13 modelos, 65 corridas) | 741 | 3,553e-15 |
| Tabla principal larga E2 | 570 | 3,553e-15 |
| Contrastes RQ1 | 130 | 3,331e-16 |
| Contrastes RQ2 | 208 | 2,000e-16 |
| Friedman | 9 | 6,617e-24 |
| Temperatura | 180 | 1,535e-12 |
| Total | 1.838 | 1,535e-12 |

Coincidieron claves, columnas, rótulos y valores ausentes; todas las discrepancias quedaron por debajo de la tolerancia absoluta 1e-8 (relativa cero). El [acta independiente](anexo-reproduccion-independiente.md) registra el concepto satisfactorio y el entorno. Los registros y CSV originales fueron entregados por el evaluador en un ZIP de evidencias; se conserva el documento firmado por separado.

Esta es una reproducción **parcial del análisis**, no una reproducción completa del entrenamiento, inferencia o del contenedor exigido por el E3. No demuestra reproducibilidad de las 65 corridas desde cero, ni verifica todas las tablas específicas de E3.

## Trazabilidad de correcciones del Entregable 2

No se recibieron observaciones ni solicitudes de corrección del docente sobre el Entregable 2. Por ello no hay correcciones docentes que consignar en una matriz de trazabilidad; las modificaciones del E3 corresponden a la evolución del proyecto y a sus requisitos propios.

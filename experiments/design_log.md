# Bitácora de diseño del modelo original

Cada variante de diseño evaluada se registra con su fecha, la métrica de validación en la partición de desarrollo y la decisión tomada. El número total de variantes, Nd, se declara en el informe.

La partición de desarrollo es el pliegue de validación 0 (`experiments/protocolo.md`, sección 6), así que la columna «BA en desarrollo» es la exactitud balanceada de validación de la corrida `s0_f0` (`metrics.json` → `val.balanced_accuracy`). La media de validación de los cinco pliegues se añade solo como referencia: los pliegues 1 a 4 únicamente controlan la parada temprana. Las fechas son las de `finished_at` en los `run_info.json` (UTC). Todas las corridas se entrenaron en una NVIDIA L4 (`run_info.json` → `environment.gpus`).

## Variantes

| Fecha (UTC) | Variante | Cambio respecto de la anterior | BA en desarrollo (`s0_f0`) | Media de validación (5 pliegues) | Decisión |
|---|---|---|---|---|---|
| 2026-11-26 | v0: capa CCI (p aprendido, pesos aprendidos sobre representación invariante) | Diseño inicial a partir de la limitación del paper guía y del análisis exploratorio (capítulo 24) | No aplica (sin corridas) | No aplica | Implementar |
| 2026-11-28, 09:59–10:25 | v1: CCI completa con backbone MobileNetV2 | Backbone provisional MobileNetV2 con sus hiperparámetros (`outputs/tuning/mobilenetv2/best.json`), sin ajuste propio (D4) | 0,6987 | 0,6953 | Versión preliminar, usada en la exposición. Se archiva en `outputs/archivo/cci_mobilenetv2/` y no sustenta R3 |
| 2026-11-28, 10:32–10:57 | v1, ablación `cci_fixed_p` | $p$ fijo (sin aprender), resto igual a v1 | 0,7153 | 0,7043 | Ablación predeclarada; archivada con v1 |
| 2026-11-28, 11:03–11:27 | v1, ablación `cci_uniform_weights` | Pesos espaciales uniformes, resto igual a v1 | 0,7145 | 0,6953 | Ablación predeclarada; archivada con v1 |
| 2026-11-28, 20:16–21:59 | v2: CCI completa con backbone ViT-B/16 | Backbone de la regla del capítulo 24 (ViT-B/16) con sus hiperparámetros (`outputs/tuning/vit_b16/best.json`, ensayo 1), sin ajuste propio, y `jit_compile: false` | 0,7472 | 0,7594 | **Variante final** del modelo original (fijada antes de sus corridas, ver abajo) |
| 2026-11-28 22:48 – 2026-11-29 00:38 | v2, ablación `cci_fixed_p` | $p$ fijo, resto igual a v2 | 0,7645 | 0,7651 | Ablación predeclarada (familia de la ablación) |
| 2026-11-29, 01:09–02:40 | v2, ablación `cci_uniform_weights` | Pesos espaciales uniformes, resto igual a v2 | 0,7778 | 0,7604 | Ablación predeclarada (familia de la ablación) |

Fuentes: `outputs/archivo/cci_mobilenetv2/runs/<modelo>/final/s0_f*/{run_info,metrics}.json` (v1) y `outputs/runs/<modelo>/final/s0_f*/{run_info,metrics}.json` (v2); las medias de v2 coinciden con `outputs/final/<modelo>/summary.csv`.

Configuradas pero no entrenadas, en ninguna de las dos versiones: `cci_no_invariance` y `cci_shades_of_gray` (`configs/cci_no_invariance.yaml`, `configs/cci_shades_of_gray.yaml`).

Hiperparámetros:
- v1: tasa de aprendizaje $2{,}02 \times 10^{-4}$, decaimiento de pesos $7{,}85 \times 10^{-6}$ y dropout 0,0.
- v2: tasa de aprendizaje $5{,}51 \times 10^{-5}$, decaimiento de pesos $1{,}16 \times 10^{-5}$ y dropout 0,2.

En las dos versiones, las ablaciones usan los mismos hiperparámetros que el modelo completo (D4).

**Por qué `jit_compile: false` en v2.** Con XLA (`jit_compile: "auto"`), CCI con ViT-B/16 tardaba unos 7 s por paso, frente a unos 0,5 s sin XLA (prueba de velocidad del 2026-11-28, comentario en `configs/cci.yaml`). Es un cambio de implementación, no de diseño. No altera ningún valor del protocolo: hiperparámetros, épocas, semilla, lote y precisión mixta son los mismos.

## Número de variantes de diseño

**Nd = 2** (v1 y v2). Son las dos versiones del modelo completo que se entrenaron y evaluaron. Difieren en el backbone, en sus hiperparámetros heredados y en `jit_compile`. La capa CCI es la misma en ambas, con la misma formulación, la misma inicialización y los mismos parámetros (`configs/cci.yaml` → `cci`).

Las ablaciones no cuentan como variantes de diseño: están predeclaradas en el capítulo 24 y en el protocolo (sección 7, «Familia de la ablación») y no compiten por ser la variante final. Para un control más conservador del sesgo de selección, se pueden contar las 6 configuraciones entrenadas (2 versiones × 3 variantes cada una).

## Control del sesgo de selección

La variante final (v2: modelo completo con ViT-B/16) no se eligió mirando el conjunto de prueba ni comparando variantes en validación:

1. **El backbone lo fija una regla previa.** El capítulo 24 y `configs/cci.yaml` establecen que el backbone es el modelo del benchmark con mayor exactitud balanceada media en validación en el Entregable 2, con los mismos pesos de ImageNet. Ese modelo es ViT-B/16, con 0,7832 (`outputs/final/vit_b16/summary.csv`), por delante de ConvNeXt-Tiny, con 0,7796 (`outputs/final/convnext_tiny/summary.csv`). La regla solo usa resultados de validación.
2. **La elección quedó registrada antes de cualquier corrida de CCI.** El commit `4b9b348` («Backbone de cci: vit_b16», 2026-11-27 21:40 −05:00, es decir, 2026-11-28 02:40 UTC) fija `backbone: vit_b16`. Es anterior a la primera corrida de v1 (2026-11-28 09:59 UTC) y a todas las de v2 (desde 2026-11-28 20:16 UTC).
3. **MobileNetV2 fue un sustituto provisional, no un candidato.** El commit `37abac6` (2026-11-28 04:44 −05:00) cambió temporalmente el backbone a MobileNetV2 para tener resultados en la exposición. El commit `258a7ec` (2026-11-28 14:07 −05:00) restableció el backbone de la regla y archivó los resultados de v1 sin borrarlos (`outputs/archivo/cci_mobilenetv2/`).
4. **La variante completa está fijada por diseño.** El modelo original es la variante `full`. Las ablaciones solo miden la contribución de cada componente. En v2, el modelo completo tiene la menor BA en desarrollo de las tres variantes (0,7472, frente a 0,7645 y 0,7778), y aun así sigue siendo la variante final: no se cambió el diseño para quedarse con la que daba mejor resultado.

Transparencia sobre el conjunto de prueba: `src.final` evalúa la prueba al terminar cada corrida. Las métricas de prueba de v1 existían, y se mostraron en la exposición, antes de entrenar v2. Esas cifras no intervinieron en ninguna decisión: el backbone de v2 estaba fijado desde el commit `4b9b348` y el resto del diseño no cambió entre v1 y v2.

Nd hasta la fecha: 2.

---
title: Evaluación ampliada del modelo original
---

Este capítulo evalúa el modelo original (cci, capa CCI con backbone ViT-B/16) más allá de la métrica primaria: la brecha entre fuentes (H2), la ablación, la calibración, la predicción conforme, la robustez, la ganancia por canal (predicción secundaria 1), el costo y la interpretabilidad. En casi todas las comparaciones la referencia es su backbone sin la capa, ViT-B/16. Las cifras salen de la sección 10 de [](25-modelo-original-implementacion.ipynb), guardadas en `outputs/reproduce/e3_*.csv`. Los contrastes confirmatorios están en el [capítulo 26](26-validacion-estadistica.md).

## Brecha entre fuentes (H2)

La limitación que motiva la capa (capítulo 24) es la dependencia del desempeño respecto de la fuente de adquisición. Se cuantifica como la exactitud balanceada en test de las 567 imágenes de vidir_molemax menos la de las 864 del resto de fuentes, con IC 95 % por bootstrap por lesión y ajuste de Benjamini–Hochberg entre las filas, por ser exploratorio. La [](#tbl-brecha) la da por modelo.

:::{table} Exactitud balanceada en test de vidir_molemax y del resto de fuentes (media entre las 5 corridas), brecha, IC 95 % por bootstrap por lesión y p ajustado por Benjamini–Hochberg. Fuente: `outputs/reproduce/e3_brecha_fuentes.csv`.
:label: tbl-brecha

| Modelo | BA vidir_molemax | BA resto | Brecha | IC 95 % | p (BH) |
|---|---|---|---|---|---|
| vit_b16 | 0,7858 | 0,6116 | 0,1742 | [0,0346; 0,3114] | 0,015 |
| cci | 0,6912 | 0,5842 | 0,1071 | [-0,0350; 0,2516] | 0,135 |
| cci_fixed_p | 0,7820 | 0,5842 | 0,1979 | [0,0530; 0,3444] | 0,014 |
| cci_uniform_weights | 0,7738 | 0,6089 | 0,1649 | [0,0564; 0,2757] | 0,008 |
:::

H2 exige que la reducción de la brecha respecto del backbone, brecha(vit_b16) − brecha(cci), tenga el límite inferior del IC 95 % mayor que 0 y una estimación de al menos $\delta$. La reducción es 0,0671, con IC 95 % [−0,0059; 0,1498] y p = 0,069 (`outputs/reproduce/e3_h2_reduccion_brecha.csv`). **H2 no se cumple**: el intervalo incluye 0.

Además, la brecha de cci es menor por la razón equivocada. Su exactitud balanceada en vidir_molemax cae de 0,7858 a 0,6912, mientras que en el resto de fuentes también baja, de 0,6116 a 0,5842. La capa no mejora las fuentes peor clasificadas: empeora la mejor, y en conjunto empeora el modelo. Las dos ablaciones, que conservan la capa con un componente menos, mantienen brechas del orden de la del backbone.

## Ablación

La [](#tbl-ablacion) del capítulo 26 contrasta el modelo completo con las dos variantes entrenadas. El modelo completo queda por debajo de las dos:

- **Frente a `cci_fixed_p`** ($p$ fijo): $\bar{d} = -0{,}0116$, con IC 95 % de Nadeau y Bengio [−0,0360; 0,0128].
- **Frente a `cci_uniform_weights`** (pesos espaciales uniformes): $\bar{d} = -0{,}0379$, IC [−0,0926; 0,0167]. El IC por bootstrap por lesión, [−0,0628; −0,0157], queda entero por debajo de 0.

No se demuestra que el orden $p$ aprendido ni los pesos espaciales aprendidos mejoren la exactitud balanceada: ambos contrastes tienen diferencias medias negativas y la decisión preregistrada es no concluyente. El modelo sin pesos espaciales aprendidos es el mejor de las tres variantes en test (0,6665, frente a 0,6286 del completo; `outputs/benchmark_e2/tabla_maestra.csv`). Las variantes `cci_no_invariance` (predicción secundaria 2) y `cci_shades_of_gray` están configuradas, pero no se entrenaron, así que no se puede comprobar si la ventaja desaparece al retirar la invarianza.

## Calibración

La temperatura se ajusta en la validación de cada corrida [@guo2017calibration], y las métricas de probabilidad se miden en test antes y después del ajuste. La [](#tbl-calibracion) las resume.

:::{table} Escalado de temperatura: T (media ± desviación estándar entre corridas), ECE con 15 intervalos de igual ancho antes y después, y la media de ECE adaptativo, Brier y log-loss antes → después. Fuente: `outputs/reproduce/e3_temperatura.csv`.
:label: tbl-calibracion

| Modelo | T | ECE antes | ECE después | ECE adaptativo | Brier | Log-loss |
|---|---|---|---|---|---|---|
| vit_b16 | 1,67 ± 0,12 | 0,0915 ± 0,0188 | 0,0239 ± 0,0067 | 0,0903 → 0,0251 | 0,3126 → 0,2938 | 0,6586 → 0,5607 |
| cci | 1,68 ± 0,26 | 0,0906 ± 0,0195 | 0,0225 ± 0,0077 | 0,0879 → 0,0277 | 0,3100 → 0,2905 | 0,6540 → 0,5547 |
| cci_fixed_p | 1,68 ± 0,24 | 0,0914 ± 0,0210 | 0,0222 ± 0,0068 | 0,0909 → 0,0270 | 0,3299 → 0,3117 | 0,7064 → 0,6000 |
| cci_uniform_weights | 1,47 ± 0,18 | 0,0788 ± 0,0110 | 0,0293 ± 0,0069 | 0,0770 → 0,0344 | 0,3453 → 0,3326 | 0,6952 → 0,6375 |
:::

Todos los modelos están sobreconfiados antes del ajuste (T > 1). El escalado reduce el ECE de cci de 0,0906 a 0,0225, prácticamente igual que en su backbone (de 0,0915 a 0,0239). La capa no cambia la calibración de forma apreciable.

## Predicción conforme

Se usan conjuntos de predicción LAC [@sadinle2019], calibrados en la validación de cada corrida con las probabilidades escaladas por temperatura, y se evalúan en test. La [](#tbl-conforme) da la cobertura y el tamaño de los conjuntos.

:::{table} Predicción conforme LAC en test: cobertura y tamaño medio del conjunto (media ± desviación estándar entre las 5 corridas) para cada nivel objetivo $1-\alpha$. Fuente: `outputs/reproduce/e3_conforme_global.csv`.
:label: tbl-conforme

| Modelo | $1-\alpha$ | Cobertura | Tamaño medio |
|---|---|---|---|
| vit_b16 | 0,90 | 0,8897 ± 0,0136 | 1,32 ± 0,10 |
| vit_b16 | 0,95 | 0,9399 ± 0,0061 | 1,64 ± 0,11 |
| cci | 0,90 | 0,8943 ± 0,0064 | 1,33 ± 0,09 |
| cci | 0,95 | 0,9504 ± 0,0033 | 1,69 ± 0,11 |
| cci_fixed_p | 0,90 | 0,8966 ± 0,0034 | 1,39 ± 0,10 |
| cci_fixed_p | 0,95 | 0,9403 ± 0,0039 | 1,73 ± 0,10 |
| cci_uniform_weights | 0,90 | 0,8936 ± 0,0138 | 1,49 ± 0,19 |
| cci_uniform_weights | 0,95 | 0,9465 ± 0,0092 | 1,88 ± 0,26 |
:::

La cobertura global queda a menos de 0,011 del objetivo en todos los modelos, con conjuntos de 1,3 a 1,9 clases de media. Por fuente, la cobertura no es uniforme (`outputs/reproduce/e3_conforme_fuente.csv`). Con $1 - \alpha = 0{,}90$, cci cubre 0,7612 en rosendahl y 0,9827 en vidir_molemax; vit_b16, 0,7436 y 0,9873. La garantía de la predicción conforme es marginal, no condicional a la fuente, y la capa no corrige esa falta de cobertura en rosendahl.

## Robustez

La [](#tbl-robustez) resume la robustez frente a cuatro perturbaciones (ruido gaussiano, desenfoque gaussiano, compresión JPEG y brillo, con 3 severidades cada una), evaluada en la corrida `s0_f0`. Es la única con resultados de robustez guardados, así que la tabla no tiene dispersión entre corridas. El índice de robustez es el área bajo la curva de exactitud balanceada frente a la severidad, dividida por la severidad máxima y por la exactitud sin perturbar:

$$
I = \frac{1}{s_{\max}\, \mathrm{BA}_0} \int_0^{s_{\max}} \mathrm{BA}(s)\, ds,
$$ (indice-robustez)

calculada por la regla del trapecio. Un índice de 1 indica que la perturbación no afecta al modelo.

:::{table} Índice de robustez {eq}`indice-robustez` por perturbación y su media, en la corrida `s0_f0`. Fuente: `outputs/reproduce/e3_robustez_indice.csv`.
:label: tbl-robustez

| Modelo | Ruido gaussiano | Desenfoque | JPEG | Brillo | Media |
|---|---|---|---|---|---|
| cci | 0,854 | 0,947 | 0,940 | 0,975 | 0,929 |
| cci_fixed_p | 0,852 | 0,990 | 0,950 | 1,001 | 0,948 |
| cci_uniform_weights | 0,778 | 0,923 | 0,879 | 0,957 | 0,885 |
| vit_b16 | 0,880 | 1,000 | 0,974 | 1,020 | 0,968 |
:::

cci es algo menos robusto que su backbone frente a las cuatro perturbaciones (índice medio de 0,929 frente a 0,968). La predicción secundaria 3 decía que la capa no aportaría ventaja frente a perturbaciones que no son ganancias de canal, y se cumple: no hay ventaja. La exactitud balanceada por severidad está en `outputs/reproduce/e3_robustez_degradacion.csv`.

## Ganancia por canal (predicción secundaria 1)

Las 1431 imágenes de test se multiplican por una ganancia por canal log-uniforme en $[0{,}5;\ 2]$, distinta por imagen y por canal, y se recortan a $[0, 255]$, como haría una cámara. Hay 3 sorteos con la semilla 2026, y cada sorteo usa la misma ganancia por imagen para los dos modelos (corrida `s0_f0`). La [](#tbl-ganancia) da el resultado.

:::{table} Ganancia por canal en $[0{,}5;\ 2]$ con recorte: BA sin perturbar, BA con ganancias (media ± desviación estándar de 3 sorteos), caída, fracción de predicciones que cambian y fracción de valores de píxel recortados. Fuente: `outputs/reproduce/e3_ganancia_canal.csv`.
:label: tbl-ganancia

| Modelo | BA original | BA con ganancias | Caída | Predicciones que cambian | Píxeles recortados |
|---|---|---|---|---|---|
| vit_b16 | 0,6673 | 0,4731 ± 0,0189 | 0,1942 | 0,270 | 0,181 |
| cci | 0,6339 | 0,5794 ± 0,0129 | 0,0545 | 0,090 | 0,181 |
:::

Es el único resultado favorable al mecanismo. Con ganancias de canal, la exactitud balanceada del backbone cae 0,1942 y cambian el 27 % de sus predicciones. La de cci cae 0,0545 y cambian el 9 %. La caída de cci no es nula porque el recorte, que afecta al 18 % de los valores de píxel, rompe la invarianza exacta (capítulo 24). Con ganancias de canal, cci (0,5794) supera al backbone (0,4731), aunque sin perturbar está por debajo (0,6339 frente a 0,6673). Este es el rango de sensibilidad del protocolo, de 0,5 a 2 con saturación, y es exploratorio. El rango confirmatorio de la predicción 1, de 0,5 a 1 sin saturación, no se evaluó.

Pendiente: predicción secundaria 1 en el rango confirmatorio (ganancias de 0,5 a 1, sin saturación).

## Costo

El modelo completo añade 2786 parámetros a los 85 804 039 de ViT-B/16 (85 806 825 en total) y 0,018 GFLOPs (35,26 frente a 35,24 GFLOPs por imagen) (`outputs/cost/cci.json` y `outputs/cost/vit_b16.json`).

- **Entrenamiento:** en la NVIDIA L4, una corrida definitiva de cci tardó de media 1574 s, frente a 688 s de ViT-B/16, con un número de épocas similar: 11,8 y 12,2 épocas de la fase B (`outputs/final/<modelo>/summary.csv`). cci se entrena sin XLA (`jit_compile: false`) y ViT-B/16 con XLA.
- **Medición de costo:** la del paso de entrenamiento en la RTX 3050 Laptop (`src.cost`) falló por falta de memoria con las tres variantes de cci (`oom_entrenamiento: true` en `outputs/cost/cci*.json`).
- **Inferencia:** en CPU, el ONNX de cci tarda 209,8 ms por imagen, frente a 206,7 ms del backbone (latencia mediana con 2 hilos; `artifacts/<modelo>/metadata.json`; [capítulo 28](28-dashboard-despliegue.md)).

## Interpretabilidad

Los mapas de saliencia de cci son de attention rollout [@abnar2020], porque el backbone es ViT-B/16. Se calcularon con `src.interpret` para la corrida `s0_f0` sobre una muestra fija de 28 imágenes de test, con 4 por clase entre aciertos y errores. La prueba de borrado e inserción mide su fidelidad: un mapa fiel tiene un AUC de borrado menor y un AUC de inserción mayor que un mapa aleatorio. La [](#tbl-interpretabilidad) la resume.

:::{table} Prueba de borrado e inserción: AUC medio del mapa y del control aleatorio sobre 28 imágenes. Fuente: `outputs/reproduce/e3_interpretabilidad.csv` (de `outputs/interpretability/<modelo>/borrado_insercion.csv`).
:label: tbl-interpretabilidad

| Modelo | AUC borrado | AUC borrado (aleatorio) | AUC inserción | AUC inserción (aleatorio) | Imágenes |
|---|---|---|---|---|---|
| vit_b16 | 0,457 | 0,573 | 0,593 | 0,578 | 28 |
| cci | 0,482 | 0,595 | 0,724 | 0,601 | 28 |
:::

En los dos modelos el mapa supera al control aleatorio en borrado y en inserción. En cci la ventaja en inserción es mayor (0,724 frente a 0,601). Las dos filas no son sobre las mismas imágenes: la muestra de cci es la de DenseNet-201, y la de vit_b16 es la suya propia, así que la comparación entre modelos es solo orientativa.

Pendiente: mapas de pesos espaciales $w$ por clase y por fuente, y sonda lineal de la fuente sobre las representaciones con y sin la capa (predicción secundaria 4).

## Conjuntos externos

El protocolo preveía evaluar las 5 corridas de cada modelo, sin reentrenar, en PAD-UFES-20, Derm7pt y BCN20000 (desviación D5). No se evaluó ninguno: no hay resultados de evaluación externa en `outputs/`, así que la generalización fuera de HAM10000 queda sin medir. Es una limitación del estudio ([capítulo 29](29-conclusiones.md)).

Pendiente: evaluación externa en PAD-UFES-20, Derm7pt y BCN20000.

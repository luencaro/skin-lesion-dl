---
title: Validación estadística del modelo original
---

Este capítulo contrasta el modelo original, la capa CCI con backbone ViT-B/16, con cada modelo del benchmark y con los dos baselines, según el protocolo preregistrado (`experiments/protocolo.md`, tag `e3-protocolo`). El código está en la sección 10 de [](25-modelo-original-implementacion.ipynb), que llama a las funciones de `src/benchmark.py` y `src/stats.py` sin modificarlas. Las tablas de este capítulo se leen de los CSV que ese notebook guarda en `outputs/reproduce/`.

## Protocolo

- **Métrica primaria:** exactitud balanceada en el conjunto de prueba (1431 imágenes).
- **Margen de relevancia:** $\delta = 0{,}02$. **Nivel:** $\alpha = 0{,}05$.
- **Corridas:** 5 por modelo, la semilla 0 en cada uno de los 5 pliegues de validación (desviación D3), pareadas por pliegue. Las 65 corridas de los 13 modelos están completas y pareadas (`outputs/reproduce/e3_disponibilidad.csv`).

Ninguna corrida del modelo original ni de sus ablaciones cumple la regla de exclusión del preregistro (pérdida NaN o exactitud balanceada de validación menor que 0,30). La menor exactitud balanceada de validación es 0,7090 (`outputs/reproduce/e3_sanidad_corridas.csv`).

La familia confirmatoria R3 tiene 10 contrastes: cci frente a los 8 modelos del benchmark (MobileNetV2, ResNet-50, VGG-16, DenseNet-201, Inception-V3, ConvNeXt-Tiny, ViT-B/16 y EfficientNet-B0) y frente a los dos baselines (trivial y regresión logística sobre embeddings congelados de MobileNetV2). En cada contraste $k$ y cada corrida $r$ se calcula

$$
d_r = \mathrm{BA}_{\mathrm{cci},\,r} - \mathrm{BA}_{k,\,r}, \qquad H_0: \mu_d \le 0, \quad H_1: \mu_d > 0.
$$ (r3-diferencia)

Cada contraste se evalúa con cuatro pruebas:

- la t pareada con la corrección de Nadeau y Bengio [@nadeau2003];
- la prueba de Wilcoxon de rangos con signo exacta;
- el bootstrap pareado por lesión sobre el conjunto de prueba, con 10 000 remuestreos;
- el TOST de equivalencia con margen $\pm\delta$.

La t de Nadeau y Bengio corrige el error estándar por el solapamiento de los conjuntos de entrenamiento entre corridas:

$$
t = \frac{\bar{d}}{\hat{\sigma}_d \sqrt{\dfrac{1}{R} + \dfrac{n_{\mathrm{val}}}{n_{\mathrm{train}}}}},
$$ (r3-nadeau-bengio)

con $R = 5$ y $n_{\mathrm{val}}/n_{\mathrm{train}} = 0{,}25$ (`outputs/reproduce/e3_r3_potencia.csv`). Los p de cada prueba se ajustan con el método de Holm [@holm1979] sobre los 10 contrastes. Si $p_{(1)} \le \dots \le p_{(m)}$ son los p ordenados, el p ajustado es

$$
\tilde{p}_{(i)} = \max_{j \le i} \min\!\left\{1,\ (m - j + 1)\, p_{(j)}\right\}, \qquad m = 10.
$$ (holm)

La decisión sigue la regla preregistrada (`B.decide`). Si Shapiro–Wilk no rechaza la normalidad de las diferencias, decide la t de Nadeau y Bengio; si la rechaza, deben ser significativos Wilcoxon y el bootstrap. Las etiquetas posibles son:

- **superior y relevante:** significativo y $\bar{d} \ge \delta$;
- **superior sin relevancia:** significativo y $\bar{d} < \delta$;
- **equivalente:** TOST significativo;
- **no concluyente:** cualquier otro caso.

Los tamaños de efecto son la d de Cohen pareada, $d_z = \bar{d}/\hat{\sigma}_d$; la delta de Cliff [@cliff1993], $\Delta = P(X > Y) - P(X < Y)$; y la A12 de Vargha y Delaney [@vargha2000], $A_{12} = P(X > Y) + \tfrac{1}{2} P(X = Y)$, con IC bootstrap sobre las corridas.

## Familia R3

La [](#tbl-r3-pruebas) reporta las diferencias y los p ajustados, y la [](#tbl-r3-efectos), los tamaños de efecto y la decisión.

:::{table} Familia R3: $d = \mathrm{BA}_{\mathrm{cci}} - \mathrm{BA}_k$ en test (media de las 5 corridas), IC 95 % de Nadeau y Bengio y por bootstrap por lesión, p de Shapiro–Wilk y p ajustados por Holm sobre los 10 contrastes. Fuente: `outputs/reproduce/e3_r3_contrastes.csv`.
:label: tbl-r3-pruebas

| Referencia $k$ | $\bar{d}$ | IC 95 % (NB) | IC 95 % (lesión) | Shapiro–Wilk p | p NB (Holm) | p Wilcoxon (Holm) | p bootstrap (Holm) | p TOST (Holm) |
|---|---|---|---|---|---|---|---|---|
| mobilenetv2 | -0,0030 | [-0,0458; 0,0398] | [-0,0536; 0,0460] | 0,037 | 1,000 | 1,000 | 1,000 | 1,000 |
| resnet50 | -0,0148 | [-0,0500; 0,0205] | [-0,0586; 0,0233] | 0,326 | 1,000 | 1,000 | 1,000 | 1,000 |
| vgg16 | -0,0137 | [-0,0803; 0,0530] | [-0,0678; 0,0337] | 0,288 | 1,000 | 1,000 | 1,000 | 1,000 |
| densenet201 | -0,0551 | [-0,0675; -0,0426] | [-0,0981; -0,0136] | 0,800 | 1,000 | 1,000 | 1,000 | 1,000 |
| inceptionv3 | -0,0095 | [-0,0644; 0,0454] | [-0,0526; 0,0290] | 0,127 | 1,000 | 1,000 | 1,000 | 1,000 |
| convnext_tiny | -0,0506 | [-0,1150; 0,0138] | [-0,0871; -0,0146] | 0,157 | 1,000 | 1,000 | 1,000 | 1,000 |
| vit_b16 | -0,0423 | [-0,0652; -0,0194] | [-0,0651; -0,0231] | 0,278 | 1,000 | 1,000 | 1,000 | 1,000 |
| efficientnetb0 | -0,0204 | [-0,0578; 0,0169] | [-0,0662; 0,0177] | 0,560 | 1,000 | 1,000 | 1,000 | 1,000 |
| trivial | 0,4858 | [0,4679; 0,5036] | [0,4245; 0,5504] | 0,872 | 9,3e-07 | 0,312 | 1,0e-03 | 1,000 |
| logreg | 0,0680 | [0,0343; 0,1018] | [0,0285; 0,1067] | 0,905 | 0,023 | 0,312 | 0,004 | 1,000 |
:::

:::{table} Familia R3: tamaños de efecto (A12 con IC 95 % bootstrap sobre corridas), prueba que decide según la regla y decisión preregistrada, con una nota cuando el IC de la diferencia queda entero por debajo de 0. Fuente: `outputs/reproduce/e3_r3_contrastes.csv`.
:label: tbl-r3-efectos

| Referencia $k$ | d de Cohen | Delta de Cliff | A12 [IC 95 %] | Prueba de decisión | Decisión preregistrada | Nota |
|---|---|---|---|---|---|---|
| mobilenetv2 | -0,13 | -0,04 | 0,48 [0,12; 0,84] | Wilcoxon y bootstrap por lesión | no concluyente | |
| resnet50 | -0,78 | -0,60 | 0,20 [0,00; 0,52] | t de Nadeau-Bengio | no concluyente | |
| vgg16 | -0,38 | -0,20 | 0,40 [0,00; 0,80] | t de Nadeau-Bengio | no concluyente | |
| densenet201 | -8,24 | -1,00 | 0,00 [0,00; 0,00] | t de Nadeau-Bengio | no concluyente | IC de la diferencia completamente por debajo de 0: cci es inferior |
| inceptionv3 | -0,32 | -0,28 | 0,36 [0,00; 0,64] | t de Nadeau-Bengio | no concluyente | |
| convnext_tiny | -1,46 | -1,00 | 0,00 [0,00; 0,00] | t de Nadeau-Bengio | no concluyente | IC por lesión completamente por debajo de 0 (el IC de Nadeau-Bengio incluye 0) |
| vit_b16 | -3,44 | -1,00 | 0,00 [0,00; 0,00] | t de Nadeau-Bengio | no concluyente | IC de la diferencia completamente por debajo de 0: cci es inferior |
| efficientnetb0 | -1,02 | -0,60 | 0,20 [0,00; 0,60] | t de Nadeau-Bengio | no concluyente | |
| trivial | 50,59 | 1,00 | 1,00 [1,00; 1,00] | t de Nadeau-Bengio | superior y relevante | |
| logreg | 3,75 | 1,00 | 1,00 [1,00; 1,00] | t de Nadeau-Bengio | superior y relevante | |
:::

**Nota sobre los p.** Las pruebas de Nadeau y Bengio, Wilcoxon y bootstrap son unilaterales de superioridad ({eq}`r3-diferencia`). Por eso valen cerca de 1, y 1 tras Holm, cuando cci queda por debajo de la referencia: un p alto no indica equivalencia ni ausencia de diferencia. La regla preregistrada solo distingue superioridad, equivalencia y resultado no concluyente. Por eso las referencias frente a las que cci es significativamente peor llevan la etiqueta «no concluyente», y la nota de la [](#tbl-r3-efectos) lo indica.

**Lectura.** cci supera de forma significativa y relevante solo a los dos baselines: al trivial ($\bar{d} = 0{,}4858$) y a la regresión logística ($\bar{d} = 0{,}0680$, IC 95 % de Nadeau y Bengio [0,0343; 0,1018], p de Holm 0,023). Frente a los 8 modelos del benchmark, la diferencia media es negativa. Frente a DenseNet-201 ($-0{,}0551$) y ViT-B/16 ($-0{,}0423$), el IC 95 % de Nadeau y Bengio queda entero por debajo de 0. Frente a ConvNeXt-Tiny ($-0{,}0506$), solo el IC por bootstrap por lesión queda por debajo de 0. Con 5 corridas, Wilcoxon no puede rechazar tras Holm: el p exacto unilateral mínimo, $1/2^5 \approx 0{,}031$, multiplicado por 10 da 0,312, el valor que aparece para los dos baselines.

## H3: cci frente a su backbone

La no inferioridad frente al backbone sin la capa (H3) es una hipótesis separada de R3, así que usa el TOST sin ajustar por la familia R3. La [](#tbl-h3) la resume.

:::{table} H3: cci frente a ViT-B/16. Diferencia media, IC 95 % de Nadeau y Bengio y por bootstrap por lesión, p del TOST con $\pm\delta$ y su IC $1-2\alpha$. Fuente: `outputs/reproduce/e3_h3_backbone.csv`.
:label: tbl-h3

| $\bar{d}$ | IC 95 % (NB) | IC 95 % (lesión) | p TOST | IC 90 % (TOST) | d de Cohen | A12 | No inferior | Nota |
|---|---|---|---|---|---|---|---|---|
| -0,0423 | [-0,0652; -0,0194] | [-0,0651; -0,0231] | 0,973 | [-0,0598; -0,0247] | -3,44 | 0,00 | no | IC de la diferencia completamente por debajo de 0: cci es inferior |
:::

El IC 90 % del TOST queda entero por debajo de $-\delta = -0{,}02$. No solo no se demuestra la no inferioridad: la exactitud balanceada de cci es menor que la de su backbone en más de $\delta$, que es el criterio de diseño fallido del [capítulo 24](24-modelo-original-diseno.md).

## Familia de la ablación

Se contrasta el modelo completo con las dos variantes de ablación entrenadas ($d = \mathrm{BA}_{\mathrm{cci}} - \mathrm{BA}_{\mathrm{variante}}$, H1: $d > 0$), con Holm entre los 2 contrastes. `cci_no_invariance` y `cci_shades_of_gray` no se entrenaron, y la comparación con el backbone es H3. El [capítulo 27](27-evaluacion-ampliada.md) interpreta la [](#tbl-ablacion).

:::{table} Ablación: modelo completo frente a cada variante. Fuente: `outputs/reproduce/e3_ablacion_contrastes.csv`.
:label: tbl-ablacion

| Variante | $\bar{d}$ | IC 95 % (NB) | IC 95 % (lesión) | p NB (Holm) | p bootstrap (Holm) | d de Cohen | A12 | Decisión preregistrada | Nota |
|---|---|---|---|---|---|---|---|---|---|
| cci_fixed_p | -0,0116 | [-0,0360; 0,0128] | [-0,0323; 0,0064] | 1,000 | 1,000 | -0,89 | 0,16 | no concluyente | |
| cci_uniform_weights | -0,0379 | [-0,0926; 0,0167] | [-0,0628; -0,0157] | 1,000 | 1,000 | -1,29 | 0,16 | no concluyente | IC por lesión completamente por debajo de 0 (el IC de Nadeau-Bengio incluye 0) |
:::

## Potencia y diferencia mínima detectable

La diferencia mínima detectable a posteriori (capítulo 7, «Número de corridas») es

$$
\mathrm{DMD} = \left(t_{1-\alpha/2,\,R-1} + t_{1-\beta,\,R-1}\right) \hat{\sigma}_d \sqrt{\frac{1}{R} + \frac{n_{\mathrm{val}}}{n_{\mathrm{train}}}},
$$ (dmd)

con $1 - \beta = 0{,}80$. La potencia para detectar $\delta$ usa la t no central con el mismo error estándar corregido. La [](#tbl-potencia) da ambas para cada contraste.

:::{table} Potencia por contraste de R3: media y desviación estándar de las diferencias pareadas, DMD de la ecuación {eq}`dmd` y potencia para $\delta = 0{,}02$. Fuente: `outputs/reproduce/e3_r3_potencia.csv`.
:label: tbl-potencia

| Referencia $k$ | $\bar{d}$ | $\hat{\sigma}_d$ | DMD | DMD > $\delta$ | Potencia para $\delta$ |
|---|---|---|---|---|---|
| mobilenetv2 | -0,0030 | 0,0230 | 0,0573 | sí | 0,172 |
| resnet50 | -0,0148 | 0,0189 | 0,0472 | sí | 0,230 |
| vgg16 | -0,0137 | 0,0358 | 0,0892 | sí | 0,100 |
| densenet201 | -0,0551 | 0,0067 | 0,0167 | no | 0,907 |
| inceptionv3 | -0,0095 | 0,0295 | 0,0735 | sí | 0,124 |
| convnext_tiny | -0,0506 | 0,0346 | 0,0862 | sí | 0,104 |
| vit_b16 | -0,0423 | 0,0123 | 0,0307 | sí | 0,456 |
| efficientnetb0 | -0,0204 | 0,0201 | 0,0500 | sí | 0,210 |
| trivial | 0,4858 | 0,0096 | 0,0239 | sí | 0,648 |
| logreg | 0,0680 | 0,0181 | 0,0452 | sí | 0,246 |
:::

La DMD supera $\delta$ en 9 de los 10 contrastes. La excepción es DenseNet-201, con DMD 0,0167 y potencia 0,907, la única por encima de 0,90. La potencia conjunta, aproximada como el producto de las 10 potencias, es $7{,}0 \times 10^{-7}$, y la potencia mínima es 0,100 (`outputs/reproduce/e3_r3_potencia_conjunta.csv`). El producto supone contrastes independientes, aunque todos comparten cci, así que es solo una aproximación.

Con 5 corridas, el diseño no tiene potencia para detectar una superioridad de $\delta$ frente a casi ninguna referencia, como se declaró antes de congelar el protocolo (desviación D3). En este caso, sin embargo, el resultado no depende de la potencia: las diferencias medias son negativas frente a los 8 modelos del benchmark, así que ninguna potencia adicional produciría superioridad con estos datos.

## Versión preliminar

La versión preliminar v1, con backbone MobileNetV2 y usada en la exposición, obtuvo una exactitud balanceada media en test de 0,6350 en sus 5 corridas (`outputs/archivo/cci_mobilenetv2/final/cci/summary.csv`). No forma parte de la familia R3 ni de este análisis ([](../experiments/design_log.md)).

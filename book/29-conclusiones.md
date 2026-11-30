---
title: Conclusiones y limitaciones
---

Este capítulo reúne los hallazgos del Entregable 3, el veredicto sobre las tres condiciones del estándar (R1 novedad, R2 sustento formal e implementación propia, R3 superioridad), las amenazas a la validez, las limitaciones, los riesgos y el trabajo futuro. Las cifras salen de los CSV de `outputs/reproduce/` que generan la sección 10 de [](25-modelo-original-implementacion.ipynb) y la tabla maestra (`outputs/benchmark_e2/tabla_maestra.csv`).

## Hallazgos

1. **El modelo original no mejora la exactitud balanceada.** cci obtiene 0,6286 en test (desviación estándar 0,0096 entre 5 corridas), frente a 0,6709 de su backbone ViT-B/16 y 0,6837 de DenseNet-201, el mejor modelo del benchmark (`tabla_maestra.csv`). Queda por debajo de los 8 modelos del benchmark ([](#tbl-r3-pruebas)) y solo supera a los dos baselines.
2. **Es inferior a su backbone en más de $\delta$.** La diferencia es $-0{,}0423$ y el IC 90 % del TOST, [−0,0598; −0,0247], queda entero por debajo de $-\delta$ ([](#tbl-h3)). Por el criterio del [capítulo 24](24-modelo-original-diseno.md) («la exactitud balanceada global empeora en más de $\delta$»), el diseño fracasa en HAM10000.
3. **No reduce la brecha entre fuentes de forma demostrable.** La reducción respecto del backbone es 0,0671, con IC 95 % [−0,0059; 0,1498] (H2 no se cumple), y se debe a que empeora en vidir_molemax, no a que mejore en el resto ([](#tbl-brecha)).
4. **Cumple su propiedad formal y protege frente a ganancias de canal.** La invarianza a ganancias diagonales se verifica numéricamente (sección 4 del notebook 25). Con ganancias por canal en $[0{,}5;\ 2]$ y recorte, cci pierde 0,0545 de exactitud balanceada, frente a 0,1942 del backbone, y cambia el 9 % de sus predicciones, frente al 27 % ([](#tbl-ganancia)). Es el único resultado favorable al mecanismo, y es exploratorio (rango de sensibilidad).
5. **No se demuestra una mejora por los componentes aprendidos.** El modelo completo queda por debajo de las variantes con $p$ fijo ($-0{,}0116$) y con pesos uniformes ($-0{,}0379$) ([](#tbl-ablacion)).
6. **Calibración, predicción conforme y robustez frente a otras perturbaciones apenas cambian respecto del backbone.**
   - Calibración: el ECE de cci pasa de 0,0906 a 0,0225 con la temperatura, frente a 0,0915 → 0,0239 del backbone ([](#tbl-calibracion)).
   - Predicción conforme: la cobertura global queda dentro de 0,011 del objetivo, pero en rosendahl es 0,7612 con objetivo 0,90 ([](#tbl-conforme)).
   - Robustez: el índice medio es 0,929, frente a 0,968 del backbone ([](#tbl-robustez)).

La lectura conjunta es que la hipótesis del mecanismo no se confirma en HAM10000. La capa elimina por construcción las ganancias de canal y cumple esa garantía, pero la diferencia de color entre fuentes en este conjunto no es solo una ganancia por canal, o bien esa ganancia lleva información útil para la clasificación que la capa elimina.

## Veredicto

El veredicto experimental se genera en el notebook 25 (`outputs/reproduce/e3_veredicto.csv`); la valoración de R1 se actualiza con la evidencia bibliográfica posterior sin alterar los resultados experimentales.

- **R1, novedad: evidencia favorable acotada; no confirmada de manera concluyente.** El [capítulo 23](23-novedad.md) registra seis cadenas en Scopus, arXiv y PubMed, revisión de código y [snowballing dirigido](snowballing-cci.md). No se identificó una formulación equivalente en las fuentes examinadas. El orden de Minkowski aprendible y la ponderación por confianza tienen antecedentes; la contribución candidata es conservar la invarianza al aprender los pesos desde una representación invariante y optimizar la capa con la pérdida de clasificación. El [concepto independiente](anexo-verificacion-novedad.md) es no concluyente y la ejecución independiente de C4 no está acreditada por captura. R1 queda sujeto a valoración del docente.
- **R2, sustento formal e implementación propia: cumplida.** La invarianza está demostrada en el capítulo 24, y la capa es una implementación propia en Keras (`src/original_model.py`). Las 41 pruebas de `tests/test_original_model.py` están aprobadas (`outputs/tests/junit.xml`, 2026-11-29). En la verificación numérica, la discrepancia máxima es de $7{,}48 \times 10^{-4}$ con la capa, frente a un mínimo de 0,315 sin ella, en la ejecución guardada; la cifra varía entre ejecuciones por el no determinismo de la GPU.
- **R3, superioridad: no cumplida.** Solo 2 de los 10 contrastes son «superior y relevante», los de los baselines trivial y regresión logística; los otros 8 son «no concluyente» ([](#tbl-r3-efectos)). La diferencia media frente a los 8 modelos del benchmark es negativa, y frente a DenseNet-201 y ViT-B/16 el IC 95 % de la diferencia queda entero por debajo de 0, es decir, cci es inferior. La DMD supera $\delta$ en 9 de 10 contrastes, y la potencia conjunta aproximada es $7{,}0 \times 10^{-7}$ ([](#tbl-potencia)). Aunque el diseño tenía poca potencia (desviación D3), la no superioridad no se debe a ella, porque las diferencias tienen el signo contrario al de la hipótesis.

## Amenazas a la validez

- **Validez interna.**
  - El modelo original y sus ablaciones usan los hiperparámetros del backbone, sin ajuste propio (desviación D4). Eso puede penalizar a la capa, cuya parte entrenable ($g_\phi$ y $\vartheta$) quizá necesite otra tasa de aprendizaje.
  - cci se entrenó sin XLA y ViT-B/16 con XLA. El cambio es de implementación, pero las operaciones numéricas no son idénticas.
  - El entrenamiento en GPU no es determinista y la precisión es mixta.
  - Las corridas se repartieron entre dos GPU (RTX 3050 Laptop y L4). El modelo original y su backbone se entrenaron en la misma GPU, la L4.
- **Validez de constructo.** La brecha entre fuentes se mide solo como vidir_molemax frente al resto, y la fuente está asociada con la clase (capítulos 5 y 6), así que la brecha mezcla el efecto de la fuente con la distribución de clases de cada fuente.
- **Validez de la conclusión estadística.** Con 5 corridas, la potencia por contraste está entre 0,10 y 0,91, y Wilcoxon no puede rechazar tras Holm (su p mínimo ajustado es 0,312). Las conclusiones de inferioridad se apoyan en los IC, no en pruebas unilaterales diseñadas para ello.
- **Sesgo de selección.** Se evaluaron 2 variantes de diseño (Nd = 2; `experiments/design_log.md`). La variante final se fijó con la regla del capítulo 24 antes de cualquier corrida de cci. Las métricas de prueba de la versión preliminar v1 se vieron antes de entrenar v2, pero no intervinieron en ninguna decisión.
- **Validez externa.** Todo el análisis es sobre HAM10000 (véase «Limitaciones»).

## Limitaciones

- **5 corridas** (una semilla, 5 pliegues), por debajo de las al menos 10 semillas del estándar (desviación D3), sin estudio piloto (D2) y con 6 configuraciones de ajuste en lugar de 12 (D1).
- **Sin conjuntos externos.** PAD-UFES-20, Derm7pt y BCN20000 no se evaluaron, así que la generalización fuera de HAM10000, que es la motivación del paper guía, queda sin medir.
- **Una sola base de datos.** Las cuatro fuentes de HAM10000 tienen dermatoscopios y periodos distintos, pero proceden de dos centros, así que el desplazamiento entre fuentes es limitado.
- **Ablación parcial.** Se completaron cinco corridas de `cci_fixed_p` y cinco de `cci_uniform_weights`. No constan corridas definitivas de `cci_no_invariance` ni `cci_shades_of_gray` en `outputs/reproduce/e3_disponibilidad.csv`, de modo que la predicción secundaria 2 y la comparación directa con Shades of Gray fijo quedan sin evaluar.
- **Predicciones secundarias incompletas.** La predicción 1 solo se evaluó en el rango de sensibilidad (0,5 a 2 con recorte) y en una corrida. Los pesos espaciales por clase y por fuente y la sonda lineal de la fuente (predicción 4) no se calcularon.
- **Robustez e interpretabilidad en una sola corrida** (`s0_f0`), sin dispersión.
- **Sin inferencia en vivo para el modelo original.** El ONNX de cci ocupa 327,6 MB y supera el límite de 95 MB del despliegue, así que el dashboard muestra sus resultados precalculados ([capítulo 28](28-dashboard-despliegue.md)).

- **Revisión bibliográfica no exhaustiva.** Tres bases y seis cadenas, con cribado desigual, búsqueda por citaciones dirigida y concepto externo no concluyente.
- **Reproducción independiente parcial.** Se regeneraron seis tablas en CPU a partir de las corridas guardadas (1.838 valores; discrepancia máxima 1,535 × 10⁻¹², tolerancia absoluta 10⁻⁸); no se reprodujo el entrenamiento ni el entorno fijado en Docker ([anexo](anexo-reproduccion-independiente.md)).

## Riesgos

- **Uso clínico indebido.** Es un modelo de investigación, con exactitud balanceada de 0,63 en test. No es un dispositivo médico, y el dashboard lo advierte ([`MODEL_CARD.md`](../MODEL_CARD.md), «Usos no recomendados»).
- **Desempeño desigual por fuente.** La cobertura de la predicción conforme baja a 0,76 en rosendahl con objetivo 0,90, y la exactitud balanceada varía entre fuentes. Un usuario con un equipo distinto de los de HAM10000 puede obtener un desempeño peor que el reportado.
- **Falsa sensación de robustez.** La invarianza a ganancias de canal es real, pero no implica robustez al cambio de fuente ni a otras perturbaciones: el índice de robustez de cci es menor que el de su backbone.
- **Población.** HAM10000 no informa el fototipo, así que no se puede evaluar el desempeño en pieles oscuras.

## Trabajo futuro

1. Entrenar `cci_no_invariance` y `cci_shades_of_gray` para completar la ablación.
2. Ajustar los hiperparámetros propios de cci, en particular la tasa de aprendizaje de $g_\phi$ y $\vartheta$, con el mismo presupuesto que los demás modelos.
3. Evaluar la predicción 1 en el rango confirmatorio (0,5 a 1 sin saturación), con las 5 corridas.
4. Ejecutar la evaluación externa en PAD-UFES-20, Derm7pt y BCN20000, donde el desplazamiento de equipo es mayor y la invarianza podría pesar más que en HAM10000.
5. Aumentar el número de semillas para alcanzar la potencia del estándar.
6. Estudiar modelos de color más ricos que la ganancia diagonal (afín por canal o matriz completa) y su invarianza.
7. Calcular los mapas de pesos espaciales y la sonda lineal de la fuente (predicción 4).

## Declaración de uso de herramientas de IA

En este proyecto se utilizaron asistentes de IA generativa: Claude (Anthropic) para apoyo en programación, redacción y revisión, y ChatGPT (OpenAI) para revisión metodológica, planificación y apoyo documental, formulación de consultas bibliográficas, búsqueda por citaciones y comparación de antecedentes, preparación de formatos de verificación y actualización de documentación. La asistencia no constituye autoría ni sustituye las búsquedas y valoraciones independientes del evaluador. Las decisiones de diseño, el protocolo, la interpretación y la revisión final son responsabilidad del autor.

Luis Cabarcas, \<29/11/2026>

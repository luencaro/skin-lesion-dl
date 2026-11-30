---
title: "Búsqueda por citaciones y antecedentes del mecanismo CCI"
---


**Fecha de consulta:** 29 de noviembre de 2026.  
**Proyecto:** Skin Lesion Deep Learning.  
**Alcance:** revisión complementaria dirigida de una generación de citaciones, asistida por ChatGPT y pendiente de validación editorial por el autor. No constituye una revisión sistemática exhaustiva ni una exportación de Scopus.

## Objetivo y criterios de selección

La búsqueda por citaciones complementa las consultas por palabras clave del capítulo 23. Se seleccionaron cinco trabajos de partida: las dos fuentes del mecanismo transferido, el antecedente dermatoscópico, el antecedente de constancia de color con agregación aprendible y el artículo guía. Se siguieron referencias retrospectivas (backward) y citaciones posteriores (forward). Para aceptar un vínculo se exigió que el trabajo citante incluyera al citado en su bibliografía o que el vínculo apareciera en un índice bibliográfico identificable.

Se priorizaron trabajos sobre estimación del iluminante, medias de Minkowski, agregación espacial aprendible, representaciones invariantes, variación entre sensores y corrección cromática en clasificación cutánea. Se revisaron los títulos y resúmenes de los registros seleccionados, así como las secciones metodológicas o el código cuando estuvieron disponibles. Se excluyeron de la matriz comparativa los trabajos que solamente aportaban contexto clínico o arquitecturas de clasificación sin un mecanismo cromático comparable. Los registros repetidos se conservaron como vínculos de citación, no como publicaciones únicas adicionales.

## Trabajos de partida

| ID | Trabajo | DOI | Motivo |
|---|---|---|---|
| S1 | Finlayson y Trezzi (2004), *Shades of Gray and Colour Constancy* | [10.2352/CIC.2004.12.1.art00008](https://doi.org/10.2352/CIC.2004.12.1.art00008) | Fuente de la media de Minkowski para estimación del iluminante. |
| S2 | Hu et al. (2017), *FC4: Fully Convolutional Color Constancy With Confidence-Weighted Pooling* | [10.1109/CVPR.2017.43](https://doi.org/10.1109/CVPR.2017.43) | Fuente de la ponderación espacial de confianza. |
| S3 | Barata et al. (2015), *Improving Dermoscopy Image Classification Using Color Constancy* | [10.1109/JBHI.2014.2336473](https://doi.org/10.1109/JBHI.2014.2336473) | Antecedente directo en dermatoscopia. |
| S4 | Buzzelli y Bianco (2025; publicación electrónica en 2024), *A Convolutional Framework for Color Constancy* | [10.1109/TNNLS.2024.3454484](https://doi.org/10.1109/TNNLS.2024.3454484) | Antecedente de agregación Lp entrenable. |
| S5 | Pınar et al. (2026), *A Reproducible and Explainable Deep Learning Framework for Dermoscopic Image Analysis in Skin Cancer* | [10.3390/jcm15197422](https://doi.org/10.3390/jcm15197422) | Artículo guía. |

## Procedimiento y matriz de búsqueda

Se consultaron bibliografías editoriales, PubMed, OpenAlex, CVF Open Access y repositorios de código. Para la dirección forward se combinaron búsquedas por título exacto y DOI con la comprobación del vínculo en la bibliografía del trabajo posterior. No se contabilizaron como citaciones verificadas las coincidencias temáticas sin enlace bibliográfico comprobado. Los conteos de universo provienen de las fuentes indicadas, no de una descarga completa ni de un cribado exhaustivo; las cifras de vínculos se refieren exclusivamente al registro que aparece en la sección siguiente.

| Semilla | Dirección | Universo visible (fuente) | Vínculos examinados y documentados | Relevantes para el mecanismo o su procedencia |
|---|---|---|---:|---:|
| S1 | Backward | 11 entradas numeradas (incluye recursos web) en el [original](https://library.imaging.org/admin/apis/public/api/ist/website/downloadArticle/cic/12/1/art00008) | 1 | 1 |
| S1 | Forward | 788 citantes en la ficha indexada de [OpenAlex](https://openalex.org/works/W1534426948); conteo dinámico no exportado | 7 | 7 |
| S2 | Backward | 43 referencias numeradas en el [original](https://openaccess.thecvf.com/content_cvpr_2017/papers/Hu_FC4_Fully_Convolutional_CVPR_2017_paper.pdf) | 4 | 4 |
| S2 | Forward | No se recuperó un listado completo | 2 | 2 |
| S3 | Backward | 37 referencias numeradas en el [original](https://vislab.isr.tecnico.ulisboa.pt/wp-content/uploads/2016/02/15_JBHI_2.pdf) | 4 | 4 |
| S3 | Forward | 198 citantes de Scopus reportados por el [portal institucional](https://researchportal.ulisboa.pt/en/publications/improving-dermoscopy-image-classification-using-color-constancy/); no es consulta directa en Scopus | 2 | 2 |
| S4 | Backward | 76 referencias indexadas en [OpenAlex](https://openalex.org/works/W4402570201) | 3 | 3 |
| S4 | Forward | 9 citantes en la ficha de OpenAlex consultada; el listado completo no se abrió | 2 | 2 |
| S5 | Backward | 91 entradas numeradas en el [artículo](https://www.mdpi.com/2077-0383/15/19/7422) | 4 | 1 |
| S5 | Forward | Búsqueda por título y DOI; sin citantes verificables recuperados, universo desconocido | 0 | 0 |
| **Total** | | No sumable por solapamiento y cobertura desigual | **29** | **26** |

Los números de referencias indexadas y de citaciones pueden variar por fecha y fuente. En S4, una vista indexada anterior mostraba seis citantes, frente a nueve en la ficha más reciente recuperada. No se interpreta la ausencia de citantes recuperados de S5 como un conteo bibliométrico de cero. El artículo se publicó el 24 de septiembre de 2026; la ventana para acumular citaciones es corta.

## Registro de vínculos comprobados

Las flechas conceptuales se interpretan respecto de la semilla: backward = la semilla cita al registro; forward = el registro cita a la semilla. Los identificadores S1–S5 corresponden a las semillas ya descritas. Los registros A1–A9 se desarrollan abajo; E1–E3 son exclusiones justificadas.

| Semilla | Dirección | Registro examinado | Evidencia del vínculo |
|---|---|---|---|
| S1 | Backward | A1 Buchsbaum (1980) | S1, referencia 3 |
| S1 | Forward | S2 Hu et al. (2017) | S2, referencia 19 |
| S1 | Forward | S3 Barata et al. (2015) | S3, referencia 15 |
| S1 | Forward | S4 Buzzelli y Bianco (2025) | OpenAlex W4402570201 referencia W1534426948 |
| S1 | Forward | A5 red regional multiescala (2022) | Comparación y bibliografía del artículo |
| S1 | Forward | A6 Santos et al. (2024) | Referencia 20 |
| S1 | Forward | A7 Li et al. (2026) | Referencia 14 |
| S1 | Forward | A9 Tahar et al. (2026) | Bibliografía en PubMed |
| S2 | Backward | S1 Finlayson y Trezzi (2004) | Referencia 19 |
| S2 | Backward | A2 van de Weijer et al. (2007) | Referencia 42 |
| S2 | Backward | A3 Gijsenij et al. (2011) | Referencia 23 |
| S2 | Backward | A4 Barron (2015) | Referencia 5 |
| S2 | Forward | A5 red regional multiescala (2022) | Comparación explícita con FC4 y bibliografía |
| S2 | Forward | A7 Li et al. (2026) | Referencia 17 |
| S3 | Backward | A1 Buchsbaum (1980) | Referencia 13 |
| S3 | Backward | S1 Finlayson y Trezzi (2004) | Referencia 15 |
| S3 | Backward | A2 van de Weijer et al. (2007) | Referencia 16 |
| S3 | Backward | A3 Gijsenij et al. (2011) | Referencia 12 |
| S3 | Forward | S5 Pınar et al. (2026) | Referencia 12 |
| S3 | Forward | A9 Tahar et al. (2026) | Bibliografía en PubMed |
| S4 | Backward | S1 Finlayson y Trezzi (2004) | OpenAlex W1534426948 |
| S4 | Backward | A2 van de Weijer et al. (2007) | OpenAlex W1966855663; además se cita en el README oficial |
| S4 | Backward | A3 Gijsenij et al. (2011) | OpenAlex W2100001370 |
| S4 | Forward | A7 Li et al. (2026) | Referencia 22 |
| S4 | Forward | A8 Debnath (2026) | Referencia 43 |
| S5 | Backward | S3 Barata et al. (2015) | Referencia 12 |
| S5 | Backward | E1 Jayaseeli et al. (2025) | Referencia 9 |
| S5 | Backward | E2 Gulmirzaeva et al. (2026) | Referencia 10 |
| S5 | Backward | E3 Deepa y Madhavan (2025) | Referencia 11 |

Los 29 vínculos corresponden a 17 publicaciones distintas examinadas como destinos (5 semillas, 9 antecedentes y 3 exclusiones). Los vínculos recíprocos entre dos semillas se muestran en ambas direcciones de la búsqueda, sin contarlos como dos publicaciones diferentes.

## Matriz de antecedentes y diferencias con CCI

El criterio comparativo es la formulación de CCI del [capítulo de diseño](24-modelo-original-diseno.md): una media de Minkowski por canal de orden global aprendible, pesos espaciales comunes a los canales obtenidos de log-intensidades centradas por canal, división por el estadístico estimado y optimización conjunta con la pérdida de clasificación. Se distingue la invarianza algebraica bajo ganancias diagonales positivas de la robustez empírica ante cambios de cámara o iluminación.

| Registro | Aporte previo | Diferencia con CCI | Clase de diferencia | Nivel de revisión |
|---|---|---|---|---|
| S1 Finlayson y Trezzi | Media Lp por canal; comparación experimental de órdenes fijos. | CCI aprende el orden y pesos espaciales mediante la tarea final; la homogeneidad de la media de Minkowski no es nueva. | Mecanismo y entrenamiento | Original y bibliografía |
| S2 Hu et al. | Agrega estimaciones locales del iluminante con confianza aprendida. | CCI agrega intensidades elevadas a un orden aprendible, con pesos calculados sobre una entrada invariante. | Mecanismo y entrenamiento | Original y bibliografía |
| S3 Barata et al. | Corrección cromática convencional antes de la clasificación de imágenes dermatoscópicas. | CCI convierte la corrección en capa entrenable conjuntamente con el clasificador. | Mecanismo y entrenamiento | Original y bibliografía |
| S4 Buzzelli y Bianco | Generaliza métodos estadísticos de constancia de color a una arquitectura aprendible; incluye agregación Lp con parámetro entrenable. | El orden aprendible no es una novedad aislada de CCI. La diferencia propuesta está en los pesos espaciales invariantes y en la pérdida de clasificación sin iluminante anotado. | Mecanismo y entrenamiento | Resumen, índice y código público; texto editorial completo no disponible |
| S5 Pınar et al. | Preprocesamiento Shades of Gray con p=6, comparación de arquitecturas, calibración y validación externa. | CCI incorpora una capa entrenable en lugar de fijar la corrección antes de la red. | Mecanismo y entrenamiento | Texto y bibliografía |
| A1 Buchsbaum (1980), [A spatial processor model for object colour perception](https://doi.org/10.1016/0016-0032(80)90058-7) | Fundamento clásico de constancia cromática mediante estadísticas de escena. | No propone la combinación neuronal de CCI. | Mecanismo | Ficha y contexto en S1/S3 |
| A2 van de Weijer et al. (2007), [Edge-based color constancy](https://doi.org/10.1109/TIP.2007.901808) | Extiende la estimación a estadísticas de derivadas de imagen. | CCI estima a partir de intensidades y pesos aprendidos, no del supuesto estadístico de bordes como objetivo de estimación. | Mecanismo | Resumen y referencias |
| A3 Gijsenij et al. (2011), [Computational color constancy: survey and experiments](https://doi.org/10.1109/TIP.2011.2118224) | Organiza y compara familias de estimadores cromáticos. | Es una fuente de antecedentes y no una capa CCI entrenada con clasificación. | Contextual; no prueba R1 por sí sola | Resumen y referencias |
| A4 Barron (2015), [Convolutional Color Constancy](https://openaccess.thecvf.com/content_iccv_2015/html/Barron_Convolutional_Color_Constancy_ICCV_2015_paper.html) | Localiza el iluminante mediante aprendizaje en espacio log-cromático. | La representación logarítmica no es nueva; CCI centra cada canal espacialmente y usa esta representación para calcular pesos invariantes. | Mecanismo y entrenamiento | Resumen |
| A5 (2022), [Color Constancy via Multi-Scale Region-Weighed Network Guided by Semantics](https://doi.org/10.3389/fnbot.2022.841426) | Utiliza regiones, escalas y semántica para estimar el iluminante y su ponderación. | No se identificó en la descripción metodológica la media ponderada con orden aprendido y pesos invariantes de CCI. | Mecanismo y entrenamiento | Texto y tablas de comparación |
| A6 Santos et al. (2024), [Aspects of Lighting and Color in Classifying Malignant Skin Cancer with Deep Learning](https://doi.org/10.3390/app14083297) | Evalúa corrección cromática y de iluminación con métodos de deep learning antes de clasificar lesiones. | Los métodos de corrección evaluados como preprocesamiento no equivalen a la capa CCI optimizada con la pérdida final. | Mecanismo y entrenamiento | Texto y referencias |
| A7 Li et al. (2026), [Physically-Constrained Diagonal Manifolds for Cross-Sensor Color Constancy](https://doi.org/10.1002/col.70137) | Emplea el modelo diagonal de von Kries como restricción dinámica del entrenamiento para generalizar entre sensores. | La robustez se induce mediante variaciones estructuradas de entrenamiento; CCI busca igualdad algebraica de la salida mediante el cálculo de pesos invariantes y la normalización por canal. | Mecanismo y entrenamiento | Resumen y referencias; texto completo no verificado |
| A8 Debnath (2026), [ChromaTokenNet: Log-Chromaticity Token Transformer With Confidence Pooling for Robust Camera Color Constancy](https://doi.org/10.1002/col.70138) | Integra tokens log-cromáticos, semántica, regresión del iluminante y ponderación por confianza. | Es un precedente cercano de combinar log-cromaticidad y confianza aprendida. En el resumen no se identifica la media Lp ponderada ni la garantía exacta propuesta por CCI; predice el iluminante en lugar de optimizar la clasificación. | Mecanismo y entrenamiento, comparación provisional | Resumen y referencias; texto completo no verificado |
| A9 Tahar et al. (2026), [A Survey of Computational Color Constancy: Approaches and Emerging Applications in Medical Imaging](https://doi.org/10.1007/s10278-026-02408-x) | Revisión reciente de métodos convencionales, aprendibles y aplicaciones médicas. | Confirma la existencia de antecedentes en el dominio; no es una propuesta de CCI ni una demostración de ausencia de equivalentes. | Contextual | Resumen y bibliografía en PubMed |

### Exclusiones del análisis de novedad

| Registro | Motivo |
|---|---|
| E1 Jayaseeli et al. (2025), [An intelligent framework for skin cancer detection and classification](https://doi.org/10.1038/s41598-025-92293-1) | Usa CLAHE y filtrado Wiener antes de la clasificación; el aporte principal no es un estimador cromático invariante aprendible. |
| E2 Gulmirzaeva et al. (2026), [An Optimal Deep Hybrid Framework with Selective Kernel U-Net for Skin Lesion Detection and Classification](https://doi.org/10.3390/bioengineering13040427) | Segmentación, selección de características y clasificación híbrida; no se identificó un estimador CCI en la descripción examinada. |
| E3 Deepa y Madhavan (2025), [An advanced skin lesion segmentation and classification framework using deep learning strategies](https://doi.org/10.1038/s41598-025-08255-0) | El preprocesamiento descrito usa filtrado mediano y CLAHE; el aporte se centra en segmentación y clasificación. |

## Revisión complementaria del código

- [MarcoBauzz/color-constancy-framework](https://github.com/MarcoBauzz/color-constancy-framework): implementación oficial de S4. En [`ColorModules.py`](https://github.com/MarcoBauzz/color-constancy-framework/blob/main/ColorModules.py) se comprobó que existen módulos que declaran `norm_type` como parámetro entrenable de PyTorch. No debe atribuirse a CCI la invención del orden de Minkowski aprendible. El repositorio describe experimentos con datos de estimación del iluminante. Esta inspección es parcial; no se ejecutaron sus experimentos.
- [FC4, publicación y material suplementario](https://openaccess.thecvf.com/content_cvpr_2017/html/Hu_FC4_Fully_Convolutional_CVPR_2017_paper.html): la formulación original confirma el antecedente de pesos de confianza aprendidos. No se certifica una auditoría de todas sus implementaciones.
- [whoee-arc/Physically-Constrained-for-Cross-Sensor-Color-Constancy](https://github.com/whoee-arc/Physically-Constrained-for-Cross-Sensor-Color-Constancy): repositorio enlazado por A7 en su declaración de disponibilidad. Se identificó, pero no se verificó su implementación completa.

## Declaración de novedad actualizada (propuesta)

Al mejor de nuestro conocimiento, y dentro del alcance de las búsquedas por palabras clave y citaciones documentadas, no se identificó una formulación equivalente a CCI en los trabajos examinados. La contribución candidata no es el uso de constancia de color en dermatoscopia, ni la media de Minkowski, ni el aprendizaje de su orden, ni los pesos de confianza, ni el uso de logaritmos por separado. Consiste en la construcción de una media de Minkowski ponderada cuyo orden se aprende y cuyos pesos espaciales se obtienen de una representación de log-intensidades centradas por canal, invariante a ganancias diagonales positivas, junto con la normalización y el entrenamiento mediante la pérdida de clasificación.

La diferencia con Shades of Gray se encuentra en la agregación aprendible; con FC4, en la cantidad agregada y la construcción invariante de los pesos; con Buzzelli y Bianco, en la combinación de ponderación invariante y objetivo final; con los trabajos recientes de Li y Debnath, en la garantía algebraica y la formulación específica descrita. La homogeneidad de los estimadores clásicos con pesos fijos ya puede producir invarianza por división: la contribución que se pretende defender es conservar esa propiedad al introducir pesos dependientes de la imagen y aprendibles, no descubrir la invarianza a ganancias diagonales en sí misma.

La garantía está condicionada por el modelo diagonal de ganancias positivas, sin saturación ni activación de la cota numérica inferior. No implica invariancia ante cualquier cambio de dispositivo, ni superioridad empírica. El resultado negativo del benchmark no queda alterado por esta revisión.

## Limitaciones y trazabilidad

Esta revisión cubre las cinco semillas y ambas direcciones de búsqueda, pero es dirigida, no exhaustiva. No se dispone de las exportaciones completas de Scopus; los conteos de OpenAlex y del portal institucional se registran como información contextual. No fue posible recuperar la lista completa de referencias/citantes de S4 ni confirmar citaciones posteriores de S5. Para A7 y A8 se consultaron resúmenes y bibliografías, pero no se verificó la totalidad del texto y código. Por tanto, no se puede descartar equivalencia con todos los trabajos no examinados. Esta evidencia no sustituye el concepto independiente ni permite afirmar que R1 esté garantizado. El concepto independiente disponible permanece no concluyente hasta que el evaluador decida actualizarlo. La revisión fue asistida por IA y debe ser comprobada por el autor antes de incorporarla como definitiva.

---
title: Revisión de literatura y novedad
---

El modelo original es una capa de constancia de color aprendible e invariante a las ganancias de canal (CCI), antepuesta al backbone y entrenada con la pérdida de clasificación. La contribución candidata se delimita frente a antecedentes de estimación del iluminante, agregación aprendible y corrección cromática en dermatoscopia.

## Búsqueda y criterios

La consulta inicial del 26 de noviembre de 2026 se amplió el 29 de noviembre de 2026, antes de la entrega, a seis cadenas en tres bases (Scopus, arXiv y PubMed), además de GitHub como fuente de implementaciones. Se combinaron sinónimos en inglés y español, el problema de aplicación y búsquedas del mecanismo en otros dominios. Se priorizaron los trabajos que comparten componentes del mecanismo, no únicamente la aplicación. Se cribaron títulos y metadatos de las exportaciones disponibles, y se examinó el resumen, texto o código de los trabajos cercanos cuando fue accesible; la profundidad de revisión no fue uniforme.

| ID | Base | Fecha | Resultados | Revisados | Relevantes / observación |
|---|---|---|---|---|---|
| C1 | Scopus | 26/11 | 40 | 10, los más citados | 5 según revisión inicial |
| C2 | arXiv | 29/11 | 2 | 2 títulos | 2 antecedentes de constancia aprendida; Afifi y Brown (2019), Oh y Kim (2017) |
| C3 | Scopus | 29/11 | 0 | 0 | La ausencia de resultados no prueba inexistencia |
| C4 | Scopus | 29/11 | 21 registros exportados, atribución provisional | 21 títulos por el tercero; 4 fuentes consultadas | Buzzelli, FC4, Xu y Wang; captura de la consulta pendiente de cotejo |
| C5 | Scopus | 29/11 | 13 registros exportados, atribución provisional | 13 títulos y metadatos cribados | FC4 y Banić y Lončarić destacados; incluye actas y aplicaciones ajenas |
| C6 | PubMed | 29/11 | 10 registros exportados | 10 títulos | 5 antecedentes destacados: Barata, Tang, Salvi, Branciforti y Desale |
| Complementaria | GitHub | 26–29/11 | No registrado | Repositorios seleccionados | Implementaciones de constancia de color y revisión del código de Buzzelli y Bianco |

Los 86 resultados son la suma bruta de los conteos informados y los registros exportados; no representan 86 trabajos únicos. FC4 aparece en ambos CSV de Scopus. Los CSV no contienen las cadenas ni resúmenes; la asignación C4/C5 se conserva como provisional por la ausencia de captura que las vincule inequívocamente. No se afirma haber reejecutado C1 con la cadena idéntica el 29/11: se amplió la búsqueda y se realizó la búsqueda por citaciones en esa fecha.

### Cadenas exactas registradas

**C1 — Scopus (2026-11-26)**

```text
TITLE-ABS-KEY ( ( "color constancy" OR "colour constancy" OR "constancia de color" OR "shades of gray" OR "shades of grey" OR "illuminant estimation" ) AND ( dermoscop* OR dermatoscop* OR "skin lesion*" OR "skin cancer" OR melanoma OR HAM10000 OR ISIC ) )
```

**C2 — arXiv (2026-11-29)**

```text
Title: "color constancy" AND Title: "deep learning"; Computer Science (cs), include cross-listed, all dates
```

**C3 — Scopus (2026-11-29)**

```text
TITLE-ABS-KEY ( ( "color invariance" OR "colour invariance" OR "illumination invariance" OR "illuminant invariance" OR "invarianza cromática" ) AND ( dermoscop* OR dermatoscop* OR "skin lesion*" OR melanoma ) )
```

**C4 — Scopus (2026-11-29)**

```text
TITLE-ABS-KEY ( ("color constancy" OR "colour constancy" OR "illuminant estimation" OR "constancia de color") AND ("end-to-end" OR learnable OR differentiable OR "joint learning" OR "joint optimization") AND ("deep learning" OR "neural network*" OR "image classification") )
```

**C5 — Scopus (2026-11-29)**

```text
TITLE-ABS-KEY ( ("Shades of Gray" OR "Shades of Grey" OR "Minkowski pooling" OR "Minkowski norm" OR "confidence-weighted pooling") AND ("color constancy" OR "colour constancy" OR "illuminant estimation") AND (learn* OR adapt* OR neural OR differentiable OR attention) )
```

**C6 — PubMed (2026-11-29)**

```text
("color constancy"[tiab] OR "colour constancy"[tiab] OR "color normalization"[tiab] OR "colour normalization"[tiab] OR "illumination invariance"[tiab] OR "illuminant estimation"[tiab]) AND (dermoscop*[tiab] OR dermatoscop*[tiab] OR "skin lesion"[tiab] OR "skin lesions"[tiab] OR melanoma[tiab])
```


En GitHub se buscó `"color constancy" skin lesion` en repositorios y se examinó adicionalmente [color-constancy-framework](https://github.com/MarcoBauzz/color-constancy-framework). Las exportaciones disponibles y su inventario se conservan en [el directorio de literatura](https://github.com/luencaro/skin-lesion-dl/tree/main/data/literatura). Las capturas y actas originales se conservan como respaldo de la entrega.

## Matriz de novedad

Solo las diferencias de mecanismo, pérdida o entrenamiento sustentan R1. El nivel de evidencia de los antecedentes por citación se detalla en el [anexo de snowballing](snowballing-cci.md).

| Trabajo | Aporte anterior | Diferencia específica de CCI | Clase |
|---|---|---|---|
| @finlayson2004 | Media de Minkowski de orden fijo | Orden y pesos aprendibles; la homogeneidad clásica no es nueva | Mecanismo |
| @hu2017 | Pooling de estimaciones locales con confianza aprendida y supervisión de iluminantes | Agrega intensidades por canal con pesos obtenidos de log-intensidades centradas; usa pérdida de clasificación | Mecanismo y entrenamiento |
| @barata2015 y @barata2014icip | Constancia de color fija antes del clasificador | Capa diferenciable optimizada junto al clasificador | Mecanismo y entrenamiento |
| @salvi2022 | Normalización cromática mediante GAN entrenada separadamente | Normalización algebraica, sin GAN, optimizada con la tarea final | Mecanismo y entrenamiento |
| @ng2019 | Corrección fija para segmentación | Capa aprendible; la diferencia de tarea no basta para R1 | Mecanismo |
| @tang2020 | Transformaciones fijas como diversidad de ensamble | Normalización aprendible dentro de un modelo | Mecanismo |
| @desale2024 | ViT con preprocesamiento cromático | Capa aprendible e invariante bajo los supuestos de la formulación | Mecanismo |
| @buzzelli2025 | Marco convolucional de constancia de color con orden Lp entrenable, corroborado en código | CCI conserva homogeneidad mediante pesos dependientes de la imagen que son invariantes y se entrena sin iluminantes etiquetados | Mecanismo y entrenamiento |
| @xu2020color | Estimación del iluminante de extremo a extremo con aprendizaje métrico | Agregación Lp ponderada invariante y pérdida de clasificación | Mecanismo y entrenamiento |
| @wang2022color | Estimación espacial con supervisión multiescala | Un estadístico por canal, pesos invariantes y objetivo de clasificación | Mecanismo y entrenamiento |
| @banic2018 | Aprendizaje no supervisado de estadísticas de constancia de color | Parámetros y pesos optimizados conjuntamente con la clasificación | Mecanismo y entrenamiento (comparación por título/resumen) |
| @radenovic2019 | Media generalizada con exponente entrenable para recuperación de imágenes | Normalización de intensidades por canal y pesos invariantes; distinto objetivo | Mecanismo y entrenamiento |
| @branciforti2023 | Evaluación de impacto de corrección cromática en dermatoscopia | CCI se optimiza con la pérdida del clasificador; no se atribuye novedad a la aplicación | Mecanismo y entrenamiento |
| @barron2015color | Estimación de iluminante en espacio log-cromático | Centrado espacial por canal y pesos invariantes para agregación Lp | Mecanismo |
| @li2026color | Modelo diagonal de von Kries como restricción de entrenamiento | CCI busca igualdad algebraica de salida por construcción, no solo generalización inducida por entrenamiento | Mecanismo y entrenamiento; comparación limitada por acceso |
| @debnath2026 | Tokens log-cromáticos y confianza aprendible para estimar iluminante | No se identificó en el resumen la misma media Lp ponderada ni la misma garantía algebraica; objetivo de clasificación en CCI | Mecanismo y entrenamiento; provisional |
| @tahar2026 | Revisión de constancia de color y aplicaciones médicas | Antecedente contextual, no evidencia de novedad por sí solo | Contextual |
| @pinar2026 | Paper guía: clasificación, corrección Shades of Gray fija, partición por lesión | Normalización entrenable en lugar de corrección fija previa | Mecanismo y entrenamiento |

## Búsqueda por citaciones y código

El [anexo de snowballing](snowballing-cci.md) registra una búsqueda dirigida de una generación, con cinco semillas (Finlayson, Hu, Barata, Buzzelli y Pınar), 29 vínculos examinados, 17 publicaciones distintas y 14 antecedentes relevantes distintos. Se consultaron fuentes editoriales, OpenAlex, PubMed, CVF y GitHub; no se recuperaron todas las listas completas ni todos los textos. No se confirmaron citaciones posteriores del paper guía. Se revisó el código de Buzzelli y Bianco, que confirma que el orden aprendible tiene precedentes. No se ejecutaron implementaciones ajenas.

## Verificación por un tercero

El [concepto independiente firmado del 29/11/2026](anexo-verificacion-novedad.md) examinó C3, los 21 registros atribuidos a C4 y siete antecedentes. No identificó una combinación equivalente en las fuentes revisadas, pero su conclusión es **evidencia insuficiente para determinar la novedad**. La ejecución directa de C4 y su conteo en la interfaz no constan en el acta; por ello la repetición independiente de dos cadenas no se certifica como completamente cumplida.

## Declaración de novedad

Al mejor de nuestro conocimiento y dentro del alcance de la búsqueda documentada, no se identificó una formulación equivalente a CCI para clasificación de lesiones dermatoscópicas. La contribución candidata consiste en conservar la invarianza a ganancias diagonales positivas al introducir pesos espaciales dependientes de la imagen: estos se calculan a partir de log-intensidades centradas por canal, se combinan con una media de Minkowski de orden aprendible y se normaliza cada canal por ese estadístico. La capa se optimiza con la pérdida de clasificación, sin iluminantes etiquetados.

El orden aprendible, la ponderación por confianza, la log-cromaticidad, la constancia de color en dermatoscopia y la invarianza diagonal por normalización no son novedades aisladas. La diferencia con @finlayson2004, @hu2017 y @buzzelli2025 se encuentra en la combinación y construcción invariante descrita; con @li2026color y @debnath2026, la comparación es provisional por el alcance de acceso a los textos. La garantía matemática del [capítulo 24](24-modelo-original-diseno.md) supone intensidades positivas sin recorte ni activación de la cota inferior.

La búsqueda dirigida y el concepto independiente no concluyente respaldan una declaración acotada, no una prueba exhaustiva de originalidad ni una certificación de R1. La no superioridad empírica de CCI permanece sin cambios. Esta ampliación bibliográfica y documental contó con asistencia de ChatGPT y requiere la revisión final del autor.

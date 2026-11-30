---
title: Concepto independiente de verificación de novedad
---

**Proyecto:** Skin Lesion Deep Learning  
**Evaluador:** José Manuel Menco Galván  
**Formación:** Científico de datos  
**Fecha:** 29 de noviembre de 2026

*Transcripción editorial del concepto firmado; no se reproduce la firma manuscrita. Se mantiene el alcance y la conclusión originales.*

## Declaración de independencia

Declaro que no participé en el diseño, desarrollo ni implementación del modelo de Constancia de Color Invariante (CCI) del proyecto Skin Lesion Deep Learning.

## Mecanismo objeto de verificación

La propuesta describe una capa neuronal con media de Minkowski de orden aprendible y ponderación espacial aprendible. Plantea invarianza frente a ganancias multiplicativas por canal RGB y entrenamiento de la capa de extremo a extremo con un clasificador de lesiones dermatoscópicas.

## Resultados de la búsqueda

Se revisaron la captura de la búsqueda avanzada de Scopus para C3 y el archivo CSV atribuido a C4. El cribado del CSV se hizo por título y datos bibliográficos. Se consultaron fuentes de cuatro trabajos seleccionados por su relación con la constancia de color aprendible.

| Consulta | Resultados | Revisados | Relevantes |
|---|---:|---|---|
| C3. Invarianza cromática en dermatoscopia | 0 | 0 | 0 |
| C4. Constancia de color aprendible | 21 registros en el CSV | 21 por título; 4 trabajos revisados en fuentes | 4 antecedentes técnicos |

El CSV no muestra la cadena de búsqueda ni el total que reportó la interfaz de Scopus. La atribución a C4 y la exhaustividad de la exportación quedan pendientes de cotejo con la captura.

Cadena visible en la captura C3:

```text
TITLE-ABS-KEY ( ( "color invariance" OR "colour invariance" OR "illumination invariance" OR "illuminant invariance" OR "invarianza cromática" ) AND ( dermoscop* OR dermatoscop* OR "skin lesion*" OR melanoma ) )
```

## Trabajos similares identificados

Los cuatro primeros aparecen en el CSV; los tres últimos se localizaron mediante búsqueda complementaria.

| Trabajo | DOI | Similitudes | Diferencias |
|---|---|---|---|
| Buzzelli y Bianco (2025) | [10.1109/TNNLS.2024.3454484](https://doi.org/10.1109/TNNLS.2024.3454484) | Orden de Minkowski aprendible, confirmado en código | Estima iluminante; agregación Lp espacial uniforme |
| Hu et al. (2017), FC4 | [10.1109/CVPR.2017.43](https://doi.org/10.1109/CVPR.2017.43) | Pesos espaciales de confianza | Suma ponderada de estimaciones locales de iluminante |
| Xu et al. (2020) | [10.1109/CVPR42600.2020.00367](https://doi.org/10.1109/CVPR42600.2020.00367) | Extremo a extremo e histograma aprendible | Estimación de iluminante con aprendizaje métrico |
| Wang et al. (2022) | [10.3389/fninf.2022.953235](https://doi.org/10.3389/fninf.2022.953235) | Constancia de color con variación espacial | Predice mapa de iluminantes con supervisión multiescala |
| Barata et al. (2015) | [10.1109/JBHI.2014.2336473](https://doi.org/10.1109/JBHI.2014.2336473) | Shades of Gray en clasificación dermatoscópica | Preprocesamiento antes del clasificador |
| Finlayson y Trezzi (2004) | [10.2352/CIC.2004.12.1.art00008](https://doi.org/10.2352/CIC.2004.12.1.art00008) | Norma de Minkowski para iluminante | Exponente seleccionado experimentalmente y pesos uniformes |
| Radenović et al. (2019) | [10.1109/TPAMI.2018.2846566](https://doi.org/10.1109/TPAMI.2018.2846566) | Media generalizada con exponente aprendible | Agrega características para recuperación de imágenes |

[Código complementario de Buzzelli y Bianco](https://github.com/MarcoBauzz/color-constancy-framework).

## Concepto independiente

- [ ] Respalda la declaración de novedad.
- [ ] Contradice la declaración de novedad.
- [x] Es insuficiente para determinar la novedad.

Los trabajos revisados documentan precedentes de constancia de color aplicada a la clasificación dermatoscópica, de agregación Minkowski con orden aprendible y de ponderación espacial entrenable. Entre las fuentes revisadas no se identificó un mecanismo que reúna los cuatro elementos descritos para CCI. Para valorar esa combinación hace falta cotejar la formulación y la implementación de la capa, en particular cómo se conserva la invarianza ante ganancias RGB con los pesos aprendidos, y reproducir la consulta C4 a partir de su cadena exacta.

## Evidencias y validación

C3: captura aportada con cero resultados. C4: CSV aportado con 21 registros, sin captura que permita cotejar la cadena y el total.

El acta original contiene la declaración de validación y firma manuscrita del evaluador, de fecha 29/11/2026. Se conserva por separado para entrega al asesor. Este anexo no modifica su conclusión ni certifica actividades adicionales.

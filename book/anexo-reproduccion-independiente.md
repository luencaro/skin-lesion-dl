---
title: Concepto independiente de reproducción de resultados
---

**Proyecto:** Skin Lesion Deep Learning (`skin-lesion-dl`)  
**Nombre del evaluador:** José Manuel Menco Galván  
**Formación académica:** Científico de datos  
**Fecha de verificación:** 29 de noviembre de 2026

## 1. Declaración de independencia

Declaro que no participé en el diseño, desarrollo ni implementación del código experimental del proyecto. La verificación consignada en este documento refleja las comprobaciones que realicé de manera independiente.

## 2. Alcance y entorno de reproducción

- **Repositorio:** [luencaro/skin-lesion-dl](https://github.com/luencaro/skin-lesion-dl).
- **Commit verificado:** [`6875531b786ebcb4c8ecdd7336ce65582758f4b5`](https://github.com/luencaro/skin-lesion-dl/commit/6875531b786ebcb4c8ecdd7336ce65582758f4b5).
- **Sistema y Python:** Windows 11 24H2 (26100.7623), CPython 3.11.5.
- **Entorno:** Python local en CPU. NumPy 2.2.4, pandas 2.2.3, SciPy 1.15.2 y scikit-learn 1.6.1.
- **Procesador:** AMD Ryzen 5 4600H. GPU: sin uso.
- **Insumos:** `outputs/runs/` y `data/splits.csv` del ZIP del commit. Referencias: `outputs/benchmark_e2/` y `outputs/reproduce/`.
- **Comandos ejecutados:** `uv sync --frozen` (falló), `py -3.11 reproducir_cpu.py` y `py -3.11 comparar_resultados.py`.

Los comandos completos y el entorno constan en `reproduccion.log` y `comparacion.log`.

**Modalidad de verificación:**

- [ ] Reproducción completa desde cero en el contenedor, incluido el entrenamiento.
- [x] Regeneración de tablas y análisis a partir de resultados guardados, sin reentrenamiento.
- [ ] Otra comprobación parcial.

## 3. Resultados de la reproducción

Comparé cinco archivos de `outputs/reproduce/` y la tabla maestra de `outputs/benchmark_e2/` con sus versiones regeneradas.

| Archivo / resultado | Estado | Valores comparados (n) | Discrepancia absoluta máxima | Observaciones |
|---|---|---:|---:|---|
| `e2_tabla_principal_larga.csv` | Coincide | 570 | 3,553e-15 | 110 filas; IC t de `log_loss` |
| `e2_rq1_contrastes.csv` | Coincide | 130 | 3,331e-16 | 5 filas; p de Nadeau–Bengio ajustado |
| `e2_rq2_contrastes.csv` | Coincide | 208 | 2,000e-16 | 8 filas; límite inferior del IC NB |
| `e2_global_friedman.csv` | Coincide | 9 | 6,617e-24 | 2 filas; p de Iman–Davenport |
| `e2_temperatura.csv` | Coincide | 180 | 1,535e-12 | 10 filas; temperatura media T |
| `tabla_maestra.csv` (E2 y E3) | Coincide | 741 | 3,553e-15 | 143 filas; IC t de `log_loss` |

## 4. Discrepancias y limitaciones

**Tabla principal del benchmark regenerada:** Sí. 143 filas y 741 valores numéricos.

**Discrepancia máxima de la tabla maestra:** 3,553 × 10⁻¹⁵ en el límite superior del IC t del `log_loss` de MobileNetV2 (adimensional).

**Mayor diferencia numérica entre las tablas:** 1,535 × 10⁻¹² en la temperatura media T de ViT-B/16 (factor adimensional).

**Criterio:** alineación por claves, igualdad de valores ausentes y tolerancia absoluta de 10⁻⁸ con tolerancia relativa cero.

Coincidieron filas, columnas, rótulos y posiciones de valores ausentes en las seis tablas. Se compararon 1.838 valores numéricos.

`uv sync --frozen` falló por un paquete CUDA exclusivo de Linux. Al omitir los paquetes CUDA, la red impidió descargar dependencias. Se usó Python local con un adaptador de importaciones.

## 5. Concepto independiente

- [ ] Reproducción completa verificada satisfactoriamente.
- [x] Reproducción parcial del análisis verificada satisfactoriamente.
- [ ] Reproducción con discrepancias o limitaciones relevantes.
- [ ] No fue posible reproducir los resultados.

**Justificación del concepto:**

Regeneré la tabla maestra de E2 y E3 con 13 modelos y 65 corridas definitivas, cinco por modelo. Para las cinco tablas de E2 usé 10 modelos y 50 de esas corridas.

La regeneración ejecutó las funciones estadísticas originales con las predicciones y métricas guardadas. Las seis tablas coincidieron dentro de la tolerancia.

La comprobación se hizo sin entrenamiento, inferencia ni descarga de pesos o imágenes. El código, `uv.lock` y las tablas originales se conservaron intactos.

## 6. Evidencias adjuntas

- [x] Registro de ejecución (log o captura de terminal con comandos y resultados).
- [x] Archivos CSV regenerados y, si se produjo, `indice.csv`.
- [x] Registro de comparación con los archivos originales, incluidas discrepancias.
- [x] Identificación de la versión del código y del entorno utilizado.

**Archivos adjuntos:** `commit_verificado.txt`, `reproduccion.log`, `comparacion.log` y `outputs/verificacion_independiente/`.

## 7. Validación

Declaro que los resultados y las evidencias consignados corresponden a las comprobaciones que efectivamente realicé. Las actividades no ejecutadas se identifican expresamente y no se certifican como reproducidas.

**Nombre del evaluador:** José Manuel Menco Galván  
**Firma:** Consta en el acta original firmada (`Acta_reproduccion_independiente_diligenciada.docx`).  
**Fecha:** 29 de noviembre de 2026.

---

*Referencia: Entregable 3, sección 14.5.7 (Reproducibilidad). Una regeneración desde resultados guardados constituye evidencia parcial y no equivale a una reproducción completa desde cero dentro del contenedor.*

*Nota editorial: esta versión Markdown transcribe el acta diligenciada para su incorporación al libro. No reproduce la firma manuscrita. Los archivos de respaldo se encuentran en `Evidencias_reproduccion_Windows_CPU.zip`, que incluye también los scripts `reproducir_cpu.py` y `comparar_resultados.py`.*

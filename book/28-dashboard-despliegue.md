---
title: Dashboard y despliegue
---

Este capítulo describe el dashboard del proyecto (Cromia), la exportación de los modelos a ONNX que lo alimenta, la ficha del modelo y cómo desplegarlo. El dashboard es una herramienta académica de demostración: no es un dispositivo médico ni sustituye el diagnóstico de un dermatólogo.

## Arquitectura

El dashboard vive en `dashboard/` y es una aplicación Dash con Plotly y una hoja de estilos propia (`assets/cromia.css`). No importa TensorFlow ni `src/`: solo lee `dashboard/data/`, que el pipeline genera con `python -m src.export_dashboard` a partir de `outputs/` y `artifacts/`. Así, ninguna cifra de la interfaz se escribe a mano: si falta un archivo o una clave, la interfaz muestra un marcador visible en lugar de fallar (`dashboard/README.md`, «De dónde salen los datos»).

:::{table} Módulos del dashboard (`dashboard/README.md`, «Estructura»).
:label: tbl-dashboard-modulos

| Módulo | Función |
|---|---|
| `app.py` | Layout raíz, barra de navegación, tema claro u oscuro y rutas |
| `core/config.py` | Rutas, límites de carga (10 MB por imagen), clases, colores y modelos |
| `core/data.py` | Lectura de `dashboard/data/` y cifras derivadas |
| `core/inference.py` | Inferencia con ONNX Runtime, mapa de activación de clase, conjunto conforme y aviso fuera de distribución |
| `pages/` | Inicio (`/`), Demo en vivo (`/demo`), Modelos (`/modelos`), Explora los datos (`/datos`) y página 404 |
| `smoke_test.py` | Prueba de humo en proceso o contra una URL desplegada |
:::

La [](#tbl-dashboard-modulos) resume los módulos. En la Demo en vivo, la imagen se decodifica en memoria a RGB, se redimensiona a 224 × 224 (bilineal) y se pasa en float32 en $[0, 255]$ a ONNX Runtime en CPU. La normalización de cada backbone y, en el modelo original, la capa CCI están dentro del grafo. La salida se calibra con la temperatura de la corrida exportada y se acompaña del conjunto de predicción conforme LAC con $1 - \alpha = 90\,\%$. En los modelos con cabeza de pooling global seguida de una capa lineal se muestra además un mapa de activación de clase, $\mathrm{CAM}_k = \sum_c A_{\cdot,c} W_{c,k}$. Por último, el modelo avisa cuando la imagen queda fuera de distribución, lo que se mide como la distancia coseno media a los $k$ vecinos de train en el espacio de embeddings, comparada con el umbral fijado en validación (`artifacts/<modelo>/ood_reference.npz`). La imagen cargada no se escribe en disco, y la prueba de humo lo comprueba.

## Exportación a ONNX

`python -m src.export --model <modelo>` reconstruye el modelo en float32 con los pesos de la corrida `export.run` = `[0, 0]` (semilla 0, pliegue 0; `configs/export.yaml`) y lo convierte con tf2onnx 1.17.0 a ONNX, con opset 17. El grafo exportado tiene una entrada, `image` (N × 224 × 224 × 3, float32 RGB en $[0, 255]$), y estas salidas:

- `logits` y `probabilities`;
- `embedding`, la entrada de la capa densa final;
- en los modelos con cabeza GAP, `feature_map` y `head_weights`.

Cada exportación se verifica con una prueba de ida y vuelta sobre 32 imágenes de validación: el error absoluto máximo en las probabilidades entre Keras y ONNX Runtime debe ser menor que $10^{-4}$ (`export.roundtrip.atol`), y la clase predicha debe coincidir en todas las imágenes.

Para que todos los modelos del benchmark se exportaran sin cambiar su arquitectura, sus pesos ni su preprocesamiento, `src/export.py` incorpora cinco ajustes. Solo afectan al trazado del grafo o a la referencia de la prueba de ida y vuelta:

1. **Erfc.** La GELU exacta de TensorFlow, presente en ConvNeXt y ViT, se escribe como $0{,}5\,x\,\operatorname{erfc}(-x/\sqrt{2})$, y ONNX no tiene `Erfc`. Un manejador propio de tf2onnx reescribe cada nodo como $1 - \operatorname{Erf}(x)$.
2. **Convoluciones agrupadas.** Keras 3 ejecuta las convoluciones con `groups` > 1 (las depthwise de ConvNeXt) dentro de un `tf.function(jit_compile=True)`, que tf2onnx no expande y deja como `StatefulPartitionedCall`, una operación que ONNX Runtime no ejecuta. Durante el trazado se llama a la misma `tf.nn.convolution` sin ese envoltorio, y tf2onnx la convierte en un `Conv` con `group`.
3. **Constantes de `Normalization`.** La media y la varianza de ImageNet que EfficientNet y ConvNeXt guardan en su capa `Normalization` son tensores eager que tf2onnx dejaba como entradas del grafo sin alimentar. Durante el trazado se sustituyen por copias NumPy con la misma forma y el mismo tipo, que quedan como constantes.
4. **Entradas capturadas.** Por la misma razón, las entradas que el `tf.function` captura de tensores eager (por ejemplo, el tensor de posiciones de la incrustación de posición de ViT en keras_hub) se convierten en initializers con su valor capturado (commit `4c57fac`).
5. **Referencia en float32.** En GPU Ampere o posteriores, TensorFlow usa TF32 por defecto en matmul y convoluciones, y `model.predict` se alejaba unos $10^{-3}$ de ONNX Runtime en CPU (ConvNeXt-Tiny: $7 \times 10^{-4}$ con TF32 y $1{,}3 \times 10^{-6}$ sin él). La exportación desactiva TF32 para que la referencia de la prueba sea float32. La tolerancia no cambió.

Los modelos cuyo archivo servible supera `export.max_size_mb` = 95 MB se marcan `live: false` y el dashboard muestra para ellos resultados precalculados (`dashboard/data/models/<modelo>/precomputed.json`) en lugar de inferencia en vivo. El límite deja margen frente a los 100 MB por archivo de GitHub y a los 512 MB de memoria del plan gratuito de Render. Cuando la versión FP16 es equivalente, se sirve esa. La equivalencia se comprueba con un TOST por bootstrap de lesiones sobre la validación completa del pliegue, con margen $\pm\delta$. La [](#tbl-onnx-live) muestra el resultado para cada modelo.

:::{table} Exportación de cada modelo (`artifacts/<modelo>/metadata.json`): tamaño del ONNX en float32, si la versión FP16 se generó y pasó el TOST, archivo servido y su tamaño, latencia mediana en CPU con 2 hilos (100 repeticiones de una imagen, del archivo servido), error máximo de la prueba de ida y vuelta y modo en el dashboard.
:label: tbl-onnx-live

| Modelo | ONNX float32 (MB) | FP16 equivalente | Archivo servido | Latencia mediana (ms) | Ida y vuelta (máx. error abs.) | Dashboard |
|---|---|---|---|---|---|---|
| mobilenetv2 | 8,5 | sí | `model_fp16.onnx` (4,3 MB) | 4,7 | 4,65e-06 | en vivo |
| resnet50 | 89,9 | sí | `model_fp16.onnx` (45,0 MB) | 33,5 | 8,34e-07 | en vivo |
| vgg16 | 512,3 | no generado | `model.onnx` (512,3 MB) | 148,6 | 6,56e-07 | precalculado |
| densenet201 | 69,2 | sí | `model_fp16.onnx` (34,7 MB) | 46,1 | 4,77e-07 | en vivo |
| inceptionv3 | 83,1 | sí | `model_fp16.onnx` (41,6 MB) | 24,5 | 6,85e-07 | en vivo |
| convnext_tiny | 106,4 | sí | `model_fp16.onnx` (53,4 MB) | 62,5 | 1,31e-06 | en vivo |
| vit_b16 | 327,6 | no generado | `model.onnx` (327,6 MB) | 206,7 | 9,54e-07 | precalculado |
| efficientnetb0 | 15,3 | sí | `model_fp16.onnx` (7,7 MB) | 7,5 | 1,67e-06 | en vivo |
| cci | 327,6 | no generado | `model.onnx` (327,6 MB) | 209,8 | 9,54e-07 | precalculado |
| cci_fixed_p | 327,6 | no generado | `model.onnx` (327,6 MB) | 209,5 | 1,25e-06 | precalculado |
| cci_uniform_weights | 327,6 | no generado | `model.onnx` (327,6 MB) | 208,2 | 2,35e-06 | precalculado |
:::

Los once modelos pasan la prueba de ida y vuelta, con errores entre $4{,}8 \times 10^{-7}$ y $4{,}7 \times 10^{-6}$. Siete quedan en vivo, todos con su versión FP16. Los cuatro modelos con backbone ViT-B/16 (vit_b16 y las tres variantes de cci) y VGG-16 quedan precalculados. La conversión de ViT-B/16 con tf2onnx necesitaba unos 10 GB de RAM, más de lo que tenía el equipo de desarrollo, así que estos cinco modelos se exportaron en otra máquina y sin la versión FP16 (`fp16.enabled: false` en su `metadata.json`). Aunque se generara, la versión FP16 ocuparía aproximadamente la mitad del float32 (unos 164 MB para ViT-B/16 y 256 MB para VGG-16), que sigue por encima del límite de 95 MB. Los baselines (trivial y regresión logística) no se exportan a ONNX. Por todo esto, **el modelo original no está disponible para inferencia en vivo en el dashboard**: se muestran sus resultados precalculados.

Los `.onnx` de `artifacts/` no se versionan en Git (`.gitignore`); las copias servibles están en `dashboard/data/models/`.

## Ficha del modelo

La ficha del modelo está en [`MODEL_CARD.md`](../MODEL_CARD.md), en la raíz del repositorio, y el dashboard sirve una copia (`dashboard/data/content/MODEL_CARD.md`). Sus secciones son: detalles del modelo, uso previsto, usos no recomendados, datos, entrenamiento, métricas, incertidumbre y explicaciones, limitaciones, y riesgos y consideraciones éticas. La declaración de los datos está en `DATA_STATEMENT.md`.

## Guía de despliegue

El despliegue usa solo las dependencias de inferencia (`dashboard/requirements.txt`, sin TensorFlow). El entorno de entrenamiento, exportación y pruebas es el contenedor del `Dockerfile` (capítulo 30).

1. **Generar los datos del dashboard** desde la raíz del repositorio, con las corridas definitivas ya terminadas:
   ```bash
   python -m src.export --model <modelo> --fp16     # un modelo por proceso; artifacts/<modelo>/
   python -m src.export_dashboard                   # copia y resume todo en dashboard/data/
   ```
2. **Probar en local**:
   ```bash
   pip install -r dashboard/requirements.txt
   cd dashboard && python smoke_test.py             # prueba de humo en proceso
   cd dashboard && gunicorn app:server --workers 1 --threads 2 --timeout 120
   ```
3. **Desplegar en Render** con `render.yaml`, que define un servicio web Python en el plan gratuito con raíz en `dashboard/`. El servicio instala con `pip install -r requirements.txt` y arranca con `gunicorn app:server --workers 1 --threads 2 --timeout 120`. La comprobación de salud se hace en `/`, el despliegue es automático y las variables son `PYTHON_VERSION` = 3.11.18 y `ORT_THREADS` = 2. Con un solo worker, la caché de sesiones ONNX (2 modelos) es por proceso y cabe en los 512 MB del plan. Basta con conectar el repositorio en Render como Blueprint.
4. **Probar el despliegue**: `python dashboard/smoke_test.py --url https://skin-lesion-dashboard.onrender.com`.

## Prueba de humo

`dashboard/smoke_test.py` hace estas comprobaciones, en proceso con el cliente de pruebas de Flask o por HTTP contra una URL:

- visita cada página y renderiza su layout;
- ejecuta los filtros, el orden de la tabla y las gráficas de dispersión, calibración y matriz de confusión en los dos temas;
- lanza, para cada modelo en vivo, una predicción con una imagen de ejemplo, otra con una imagen cargada y otra con una foto no dermatoscópica (que debe activar el aviso fuera de distribución);
- prueba una carga inválida;
- comprueba que ninguna imagen se escribe en disco.

Las pruebas `tests/test_dashboard.py` cubren además los modelos ONNX sintéticos.

La prueba de humo completa del servicio público aún no tiene un registro versionado en `outputs/`. El informe `outputs/tests/junit.xml` registra 96 pruebas unitarias sin fallos (29/11/2026); no sustituye la prueba HTTP del despliegue.

## URL pública

El dashboard Cromia está desplegado en [https://skin-lesion-dashboard.onrender.com](https://skin-lesion-dashboard.onrender.com). El archivo citable del proyecto está disponible en [Zenodo](https://doi.org/10.5281/zenodo.24664240).

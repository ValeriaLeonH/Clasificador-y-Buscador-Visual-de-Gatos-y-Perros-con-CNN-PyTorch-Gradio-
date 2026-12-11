# Clasificador Visual de Gatos y Perros con CNN

Este proyecto consiste en el desarrollo de un pipeline completo de visión por computadora para la clasificación binaria de mascotas. El sistema utiliza una Red Neuronal Convolucional (CNN) implementada en PyTorch y entrenada con el dataset **Cats and Dogs**, incluyendo técnicas de preprocesamiento, aumento de datos (*data augmentation*) y evaluación de rendimiento mediante métricas como precisión (*accuracy*) y *F1-score*,  orientado a la clasificación binaria de imágenes, el análisis experimental de regularización/arquitectura y la búsqueda visual por similitud (*content-based image retrieval*) mediante *embeddings* y similitud coseno.

## Dataset
El conjunto de datos utilizado para el entrenamiento y validación del modelo está disponible en el siguiente enlace:
* **Dataset Cats and Dogs:** [Descargar desde Google Drive](https://drive.google.com/drive/folders/189Z0UfFIzMjYR97nFiD0l4oEHoSJuB3G?usp=sharing)


##  Resumen del Proyecto

El flujo abarca desde la auditoría y limpieza del dataset hasta la evaluación final en prueba y una interfaz interactiva en **Gradio**:

1. **Auditoría y limpieza de datos:** detección de archivos corruptos, vacíos o no legibles, eliminación de copias exactas por hash MD5, descarte de etiquetas contradictorias, conversión a RGB, división estratificada (70% *train*, 15% *val*, 15% *test*) y redimensionamiento a `128x128` mediante recorte central
2. **Normalización y aumentaciones:** estandarización por canal calculada exclusivamente sobre el conjunto de entrenamiento y aumentaciones suaves en *train* (`RandomHorizontalFlip`, `RandomCrop` con relleno reflejado y `ColorJitter` de brillo)
3. **Líneas base y arquitectura CNN:** comparación frente a clase mayoritaria (50,0% en validación) y un perceptrón multicapa sobre píxeles aplanados (61,0% en validación), seguida de una CNN con bloques `Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d` y *global average pooling*
4. **Experimentación controlada:** evaluación de aumentaciones, *dropout*, *weight decay*, tasa de aprendizaje, cantidad de bloques y tamaño de kernel seleccionando el modelo por pérdida de validación.
5. **Búsqueda visual y demo:** comparación entre el *embedding* del clasificador (256-D) y una proyección entrenada con pérdida contrastiva NT-Xent (128-D), integrada en una interfaz interactiva con Gradio y modo de inferencia rápida en CPU (`ENTRENAR = False`).

##  Resultados Principales

* **Validación:** la clase mayoritaria obtuvo **50,0%**, el MLP **61,0%**, la CNN base **87,18%** y la variante con aumentaciones alcanzó **92,44%** en la época 11
* **Conjunto de prueba (3.745 imágenes):** exactitud de **91,21%** y **AUC ROC de 0,9725** (F1 de **0,9095** en gatos y **0,9146** en perros)
* **Búsqueda visual (Top-5 sin filtro):** **87,49%** de coincidencia de especie con el *embedding* de 256 dimensiones del clasificador frente a **75,12%** con la proyección contrastiva de 128 dimensiones

## 🛠️ Stack Tecnológico

* **Lenguaje y cómputo:** Python, PyTorch, `torchvision`, NumPy, Pandas[cite: 1]
* **Evaluación y visualización:** scikit-learn, Matplotlib, Pillow
* **Interfaz:** Gradio

## ▶️ Uso

* **Modo demo en CPU (`ENTRENAR = False`):** carga los artefactos y pesos guardados para probar la clasificación y la búsqueda de imágenes similares de forma ágil
* **Entrenamiento completo (`ENTRENAR = True`):** ejecuta descarga, auditoría, preprocesamiento, líneas base, experimentos, evaluación en *test*, entrenamiento de la proyección y demo

## Pipeline de Entrenamiento y Metodología

El notebook implementa un flujo completo en PyTorch para clasificación binaria (**Gato vs. Perro**) y búsqueda visual por similitud sobre el dataset *Cats and Dogs* de Microsoft, controlado mediante la bandera `ENTRENAR` (`True` para ejecutar todo el pipeline y `False` para cargar artefactos guardados y abrir la demo en CPU):

1. **Preparación de datos y auditoría (Sección 2):**
   * Descarga y extrae `PetImages` (`Cat` y `Dog`) y fija semillas aleatorias (`SEMILLA = 42`) para reproducibilidad
   * Audita cada archivo por integridad, formato, dimensiones, modo de color y hash MD5; descarta archivos ilegibles, duplicados exactos y fotos con etiquetas contradictorias, dejando **24,966 imágenes válidas**
   * Realiza una división estratificada en **70 % entrenamiento**, **15 % validación** y **15 % prueba**, redimensiona las imágenes a **128×128 px** mediante recorte central (`Resize` + `CenterCrop`) guardando el caché en `.npz`, y normaliza por canal usando media y desviación calculadas **únicamente sobre `train`**
   * Define aumentaciones en memoria para entrenamiento (`RandomHorizontalFlip`, `RandomCrop` con relleno reflectante y `ColorJitter` en brillo) y organiza los datos en `Dataset` y `DataLoader` con mini-lotes (`TAMANO_LOTE = 64`)

2. **Ciclo de entrenamiento y líneas base (Sección 3):**
   * Implementa el ciclo por mini-lotes con `Adam`, pérdida `BCEWithLogitsLoss`, alternancia entre `model.train()` y `model.eval()`, guardado del mejor *checkpoint* según validación y parada temprana (`PACIENCIA = 4`)
   * Establece dos líneas base evaluadas en validación: **clase mayoritaria** (50.0 %) y un **MLP sobre píxeles** reducidos a 32×32 con 16 neuronas ocultas (61.0 %)

3. **Arquitectura CNN, prueba de cordura y modelo base (Sección 4):**
   * Construye `CNNGatosPerros` con bloques apilados de `Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)`, promedio global por canal (*embedding* de 256 dimensiones) y capa lineal de salida
   * Verifica el ciclo memorizando 200 imágenes (100 por clase), mide el tiempo por época y entrena la CNN base sin aumentaciones ni *dropout*, alcanzando **87.18 %** de exactitud en validación (mejor época: 9)

4. **Experimentación y ajuste de hiperparámetros (Sección 5):**
   * Evalúa de forma controlada variantes frente a la base (12 épocas cada una): **aumentaciones**, **dropout (0.30)**, **weight decay (`1e-4`)**, **tasa de aprendizaje (`3e-4`)**, **tres bloques** `(32, 64, 128)` y **kernel 5×5**, seleccionando el modelo final por menor pérdida en validación
   * La variante con **aumentaciones** obtuvo el mejor rendimiento en validación con **92.44 %** en la época 11 (+5.26 puntos frente a la base)

5. **Evaluación final en prueba (Sección 6):**
   * Evalúa el modelo seleccionado una sola vez sobre las **3,745 imágenes de `test`**, logrando **91.21 %** de exactitud, **0.9725** de AUC-ROC y puntajes F1 de **0.9095** (Gato) y **0.9146** (Perro), además de inspeccionar matriz de confusión, curva ROC, errores de mayor confianza, filtros convolucionales y mapas de activación

6. **Extensión de búsqueda visual y demo (Secciones 7 y 8):**
   * Entrena `CNNConProyeccion` (128 dimensiones normalizadas en L2) mediante pérdida contrastiva **NT-Xent** sobre pares de vistas aumentadas, compara su recuperación *top-5* (75.12 %) frente al *embedding* de 256 dimensiones del clasificador (87.49 %), calibra un umbral heurístico de similitud y expone una interfaz interactiva en **Gradio**


# Clasificador y buscador visual de gatos y perros

## Interfaz para subir una foto y ver la clase predicha y las imágenes más parecidas.


   ![Clsificador de gatos y perros ](image.png)
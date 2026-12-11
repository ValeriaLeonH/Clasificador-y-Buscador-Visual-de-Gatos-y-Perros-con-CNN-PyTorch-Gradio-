# Clasificador Visual de Gatos y Perros con CNN

Este proyecto consiste en el desarrollo de un pipeline completo de visión por computadora para la clasificación binaria de mascotas. El sistema utiliza una Red Neuronal Convolucional (CNN) implementada en PyTorch y entrenada con el dataset **Cats and Dogs**, incluyendo técnicas de preprocesamiento, aumento de datos (*data augmentation*) y evaluación de rendimiento mediante métricas como precisión (*accuracy*) y *F1-score*,  orientado a la clasificación binaria de imágenes, el análisis experimental de regularización/arquitectura y la búsqueda visual por similitud (*content-based image retrieval*) mediante *embeddings* y similitud coseno.

## Dataset
El conjunto de datos utilizado para el entrenamiento y validación del modelo está disponible en el siguiente enlace:
* **Dataset Cats and Dogs:** [Descargar desde Google Drive](https://drive.google.com/drive/folders/189Z0UfFIzMjYR97nFiD0l4oEHoSJuB3G?usp=sharing)


##  Resumen del Proyecto

El flujo abarca desde la auditoría y limpieza del dataset hasta la evaluación final en prueba y una interfaz interactiva en **Gradio**:

1. **Auditoría y limpieza de datos:** detección de archivos corruptos, vacíos o no legibles, eliminación de copias exactas por hash MD5, descarte de etiquetas contradictorias, conversión a RGB, división estratificada (70% *train*, 15% *val*, 15% *test*) y redimensionamiento a `128x128` mediante recorte central[cite: 1].
2. **Normalización y aumentaciones:** estandarización por canal calculada exclusivamente sobre el conjunto de entrenamiento y aumentaciones suaves en *train* (`RandomHorizontalFlip`, `RandomCrop` con relleno reflejado y `ColorJitter` de brillo)[cite: 1].
3. **Líneas base y arquitectura CNN:** comparación frente a clase mayoritaria (50,0% en validación) y un perceptrón multicapa sobre píxeles aplanados (61,0% en validación), seguida de una CNN con bloques `Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d` y *global average pooling*[cite: 1].
4. **Experimentación controlada:** evaluación de aumentaciones, *dropout*, *weight decay*, tasa de aprendizaje, cantidad de bloques y tamaño de kernel seleccionando el modelo por pérdida de validación.
5. **Búsqueda visual y demo:** comparación entre el *embedding* del clasificador (256-D) y una proyección entrenada con pérdida contrastiva NT-Xent (128-D), integrada en una interfaz interactiva con Gradio y modo de inferencia rápida en CPU (`ENTRENAR = False`).

##  Resultados Principales

* **Validación:** la clase mayoritaria obtuvo **50,0%**, el MLP **61,0%**, la CNN base **87,18%** y la variante con aumentaciones alcanzó **92,44%** en la época 11[cite: 1].
* **Conjunto de prueba (3.745 imágenes):** exactitud de **91,21%** y **AUC ROC de 0,9725** (F1 de **0,9095** en gatos y **0,9146** en perros)[cite: 1].
* **Búsqueda visual (Top-5 sin filtro):** **87,49%** de coincidencia de especie con el *embedding* de 256 dimensiones del clasificador frente a **75,12%** con la proyección contrastiva de 128 dimensiones[cite: 1].

## 🛠️ Stack Tecnológico

* **Lenguaje y cómputo:** Python, PyTorch, `torchvision`, NumPy, Pandas[cite: 1]
* **Evaluación y visualización:** scikit-learn, Matplotlib, Pillow[cite: 1]
* **Interfaz:** Gradio[cite: 1]

## ▶️ Uso

* **Modo demo en CPU (`ENTRENAR = False`):** carga los artefactos y pesos guardados para probar la clasificación y la búsqueda de imágenes similares de forma ágil[cite: 1].
* **Entrenamiento completo (`ENTRENAR = True`):** ejecuta descarga, auditoría, preprocesamiento, líneas base, experimentos, evaluación en *test*, entrenamiento de la proyección y demo[cite: 1].
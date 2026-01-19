# 🎯 Reconocimiento Facial con CNN

Sistema de reconocimiento facial para identificar integrantes de un grupo usando **Transfer Learning** con **MobileNetV2**.

## 📋 Descripción

Este proyecto implementa un sistema de reconocimiento facial utilizando Redes Neuronales Convolucionales (CNN). Está diseñado para identificar a los integrantes de un grupo de trabajo a partir de fotografías, utilizando técnicas de Transfer Learning para obtener buenos resultados incluso con pocas imágenes de entrenamiento.

### Características principales:
- 🚀 **Transfer Learning** con MobileNetV2 pre-entrenado en ImageNet
- 📈 **Data Augmentation** agresivo para maximizar el aprendizaje con pocas fotos
- 📊 **Métricas completas**: Accuracy, matriz de confusión, reporte de clasificación
- 📷 **Webcam en tiempo real** para reconocimiento instantáneo
- 🎯 **Fácil de usar** con scripts simples y bien documentados

---

## 🛠️ Requisitos

- Python 3.8 o superior
- Webcam (opcional, para captura en tiempo real)

### Instalación de dependencias

```bash
pip install -r requirements.txt
```

---

## 📁 Estructura del Proyecto

```
CNN/
├── dataset/                    # Carpeta con fotos de entrenamiento
│   ├── Juan_Perez/            # Carpeta para Juan (mín. 10 fotos)
│   │   ├── foto1.jpg
│   │   ├── foto2.jpg
│   │   └── ...
│   ├── Maria_Lopez/           # Carpeta para María
│   │   └── ...
│   └── Pedro_Garcia/          # Carpeta para Pedro
│       └── ...
├── models/                     # Modelos entrenados (se genera automáticamente)
│   ├── face_recognition_model.keras
│   └── class_labels.json
├── test_images/               # Imágenes para probar predicciones
├── train.py                   # Script de entrenamiento
├── predict.py                 # Script de predicción
├── utils.py                   # Funciones auxiliares
├── requirements.txt           # Dependencias
└── README.md                  # Este archivo
```

---

## 📸 Preparar el Dataset

### Opción 1: Agregar fotos manualmente

1. Crea una carpeta dentro de `dataset/` para cada persona
2. El nombre de la carpeta será el nombre de la persona (ej: `Juan_Perez`)
3. Agrega al menos **10-20 fotos** de cada persona
4. Las fotos deben mostrar el rostro claramente

**Consejos para mejores resultados:**
- ✅ Incluir fotos con diferentes ángulos
- ✅ Variar la iluminación
- ✅ Usar fotos con y sin lentes
- ✅ Diferentes expresiones faciales
- ❌ Evitar fotos borrosas o muy oscuras

### Opción 2: Capturar fotos con webcam

```bash
# Capturar 20 fotos de Juan
python predict.py --capture Juan_Perez

# Capturar 30 fotos de María
python predict.py --capture Maria_Lopez --num_photos 30
```

---

## 🎓 Entrenar el Modelo

Una vez que tengas las fotos organizadas en el dataset:

```bash
# Entrenamiento básico
python train.py

# Personalizar parámetros
python train.py --epochs 30 --batch_size 8
```

### Parámetros disponibles:

| Parámetro | Descripción | Default |
|-----------|-------------|---------|
| `--epochs` | Número máximo de épocas | 50 |
| `--batch_size` | Tamaño del batch | 16 |
| `--dataset` | Directorio del dataset | `dataset` |

### Salida del entrenamiento:

- `models/face_recognition_model.keras` - Modelo entrenado
- `models/class_labels.json` - Mapeo de clases
- `models/training_history.png` - Gráfica de entrenamiento
- `models/confusion_matrix.png` - Matriz de confusión

---

## 🔍 Hacer Predicciones

### Predecir una imagen:

```bash
python predict.py imagen.jpg
```

### Predecir múltiples imágenes:

```bash
python predict.py foto1.jpg foto2.jpg foto3.jpg
```

### Predecir una carpeta completa:

```bash
python predict.py --folder test_images/
```

### Reconocimiento en tiempo real (webcam):

```bash
python predict.py --webcam
```

**Controles del modo webcam:**
- `Q` - Salir
- `S` - Guardar captura de pantalla

---

## 📊 Métricas y Visualizaciones

Durante el entrenamiento se generan automáticamente:

### 1. Gráfica de Entrenamiento
![Training History](models/training_history.png)

Muestra la evolución del accuracy y loss durante el entrenamiento.

### 2. Matriz de Confusión
![Confusion Matrix](models/confusion_matrix.png)

Muestra qué tan bien el modelo distingue entre cada persona.

### 3. Reporte de Clasificación
Se muestra en consola con métricas por clase:
- **Precision**: De las predicciones como X, ¿cuántas fueron correctas?
- **Recall**: De las fotos de X, ¿cuántas se identificaron correctamente?
- **F1-Score**: Media armónica de precision y recall

---

## 🧪 Ejemplo Completo

```bash
# 1. Capturar fotos del equipo
python predict.py --capture Juan
python predict.py --capture Maria
python predict.py --capture Pedro

# 2. Entrenar el modelo
python train.py

# 3. Probar con nuevas imágenes
python predict.py nueva_foto.jpg

# 4. Probar en tiempo real
python predict.py --webcam
```

---

## 🔧 Arquitectura del Modelo

```
MobileNetV2 (Pre-entrenado en ImageNet)
         ↓
GlobalAveragePooling2D
         ↓
Dense(256) + BatchNorm + Dropout(0.5)
         ↓
Dense(128) + BatchNorm + Dropout(0.3)
         ↓
Dense(num_personas, softmax)
```

### ¿Por qué MobileNetV2?
- ✅ Ligero y rápido (ideal para CPU)
- ✅ Excelente precisión para su tamaño
- ✅ Pre-entrenado en millones de imágenes
- ✅ Perfecto para Transfer Learning

---

## 📈 Mejoras Futuras

- [ ] Agregar detección de rostros antes de clasificar
- [ ] Implementar verificación facial (¿es esta persona?)
- [ ] Soporte para múltiples rostros en una imagen
- [ ] Interfaz gráfica con Tkinter o PyQt
- [ ] Exportar modelo para dispositivos móviles

---

## 👥 Autores

Proyecto de Investigación - Introducción a Inteligencia Artificial

---

## 📝 Licencia

Este proyecto es para fines educativos.

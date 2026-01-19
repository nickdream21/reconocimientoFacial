"""
==============================================================================
UTILS.PY - Funciones Auxiliares para Reconocimiento Facial
==============================================================================
Módulo con funciones de preprocesamiento, visualización y utilidades
para el proyecto de reconocimiento facial con CNN.

Autor: Proyecto de Investigación - Introducción a IA
==============================================================================
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from sklearn.metrics import confusion_matrix, classification_report
import cv2

# ==============================================================================
# CONFIGURACIÓN GLOBAL
# ==============================================================================

# Tamaño de imagen para el modelo (MobileNetV2 usa 224x224)
IMG_SIZE = (224, 224)

# Tamaño del batch para entrenamiento
BATCH_SIZE = 16

# Rutas por defecto
DATASET_DIR = 'dataset'
MODELS_DIR = 'models'
MODEL_PATH = os.path.join(MODELS_DIR, 'face_recognition_model.keras')
LABELS_PATH = os.path.join(MODELS_DIR, 'class_labels.json')


# ==============================================================================
# FUNCIONES DE PREPROCESAMIENTO
# ==============================================================================

def create_data_generators(dataset_dir=DATASET_DIR, img_size=IMG_SIZE, 
                           batch_size=BATCH_SIZE, validation_split=0.2):
    """
    Crea generadores de datos con data augmentation para entrenamiento y validación.
    
    El data augmentation es especialmente útil cuando tenemos pocas fotos por persona,
    ya que genera variaciones de las imágenes existentes.
    
    Args:
        dataset_dir: Directorio con las carpetas de cada persona
        img_size: Tupla (alto, ancho) para redimensionar imágenes
        batch_size: Número de imágenes por batch
        validation_split: Proporción de datos para validación
    
    Returns:
        train_generator: Generador de datos de entrenamiento
        val_generator: Generador de datos de validación
    """
    # Data augmentation agresivo para compensar pocas fotos
    train_datagen = ImageDataGenerator(
        rescale=1./255,                    # Normalizar pixeles a [0, 1]
        rotation_range=30,                  # Rotación aleatoria hasta ±30°
        width_shift_range=0.2,              # Desplazamiento horizontal
        height_shift_range=0.2,             # Desplazamiento vertical
        shear_range=0.2,                    # Transformación de corte
        zoom_range=0.3,                     # Zoom aleatorio
        horizontal_flip=True,               # Volteo horizontal
        brightness_range=[0.8, 1.2],        # Variación de brillo
        fill_mode='nearest',                # Relleno de pixeles nuevos
        validation_split=validation_split   # Separar datos de validación
    )
    
    # Para validación solo normalizamos (sin augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    # Generador de entrenamiento
    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    # Generador de validación
    val_generator = val_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    return train_generator, val_generator


def load_and_preprocess_image(image_path, img_size=IMG_SIZE):
    """
    Carga y preprocesa una imagen para predicción.
    
    Args:
        image_path: Ruta a la imagen
        img_size: Tupla (alto, ancho) para redimensionar
    
    Returns:
        Imagen preprocesada lista para el modelo (batch de 1)
    """
    # Cargar imagen
    img = load_img(image_path, target_size=img_size)
    
    # Convertir a array numpy
    img_array = img_to_array(img)
    
    # Normalizar a [0, 1]
    img_array = img_array / 255.0
    
    # Agregar dimensión de batch (el modelo espera batches)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def preprocess_frame(frame, img_size=IMG_SIZE):
    """
    Preprocesa un frame de webcam para predicción.
    
    Args:
        frame: Frame de OpenCV (BGR)
        img_size: Tupla (alto, ancho) para redimensionar
    
    Returns:
        Frame preprocesado listo para el modelo
    """
    # Convertir de BGR (OpenCV) a RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Redimensionar
    frame_resized = cv2.resize(frame_rgb, img_size)
    
    # Normalizar
    frame_normalized = frame_resized / 255.0
    
    # Agregar dimensión de batch
    frame_batch = np.expand_dims(frame_normalized, axis=0)
    
    return frame_batch


# ==============================================================================
# FUNCIONES DE VISUALIZACIÓN
# ==============================================================================

def plot_training_history(history, save_path=None):
    """
    Grafica el historial de entrenamiento (accuracy y loss).
    
    Args:
        history: Objeto History retornado por model.fit()
        save_path: Ruta para guardar la gráfica (opcional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gráfica de Accuracy
    axes[0].plot(history.history['accuracy'], label='Entrenamiento', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validación', linewidth=2)
    axes[0].set_title('Accuracy del Modelo', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])
    
    # Gráfica de Loss
    axes[1].plot(history.history['loss'], label='Entrenamiento', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validación', linewidth=2)
    axes[1].set_title('Pérdida del Modelo', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('Loss')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Gráfica guardada en: {save_path}")
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    Genera y muestra la matriz de confusión.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        class_names: Lista de nombres de clases
        save_path: Ruta para guardar la gráfica (opcional)
    """
    # Calcular matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    
    # Crear figura
    plt.figure(figsize=(10, 8))
    
    # Usar seaborn para mejor visualización
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Cantidad'})
    
    plt.title('Matriz de Confusión', fontsize=14, fontweight='bold')
    plt.xlabel('Predicción', fontsize=12)
    plt.ylabel('Real', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Matriz de confusión guardada en: {save_path}")
    
    plt.show()


def plot_predictions(images, predictions, class_names, true_labels=None, 
                    num_images=9, save_path=None):
    """
    Visualiza predicciones con las imágenes correspondientes.
    
    Args:
        images: Array de imágenes
        predictions: Predicciones del modelo (probabilidades)
        class_names: Lista de nombres de clases
        true_labels: Etiquetas verdaderas (opcional)
        num_images: Número de imágenes a mostrar
        save_path: Ruta para guardar la gráfica (opcional)
    """
    num_images = min(num_images, len(images))
    cols = 3
    rows = (num_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = axes.flatten() if num_images > 1 else [axes]
    
    for i in range(num_images):
        ax = axes[i]
        
        # Mostrar imagen
        ax.imshow(images[i])
        ax.axis('off')
        
        # Obtener predicción
        pred_idx = np.argmax(predictions[i])
        pred_name = class_names[pred_idx]
        confidence = predictions[i][pred_idx] * 100
        
        # Título con predicción
        title = f'Predicción: {pred_name}\nConfianza: {confidence:.1f}%'
        
        # Agregar etiqueta real si está disponible
        if true_labels is not None:
            true_name = class_names[true_labels[i]]
            is_correct = pred_idx == true_labels[i]
            color = 'green' if is_correct else 'red'
            title = f'Real: {true_name}\n' + title
            ax.set_title(title, fontsize=10, color=color)
        else:
            ax.set_title(title, fontsize=10)
    
    # Ocultar ejes vacíos
    for i in range(num_images, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Resultados de Predicción', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Predicciones guardadas en: {save_path}")
    
    plt.show()


def plot_sample_augmentation(image_path, num_samples=9):
    """
    Muestra ejemplos de data augmentation aplicado a una imagen.
    
    Args:
        image_path: Ruta a la imagen original
        num_samples: Número de variaciones a mostrar
    """
    # Cargar imagen
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Crear generador con augmentation
    datagen = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # Mostrar imagen original y variaciones
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    axes = axes.flatten()
    
    # Imagen original
    axes[0].imshow(img)
    axes[0].set_title('Original', fontweight='bold')
    axes[0].axis('off')
    
    # Generar variaciones
    for i, batch in enumerate(datagen.flow(img_array, batch_size=1)):
        if i >= num_samples - 1:
            break
        axes[i+1].imshow(batch[0].astype('uint8'))
        axes[i+1].set_title(f'Augmentation {i+1}')
        axes[i+1].axis('off')
    
    plt.suptitle('Ejemplos de Data Augmentation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ==============================================================================
# FUNCIONES DE UTILIDAD
# ==============================================================================

def save_class_labels(class_indices, save_path=LABELS_PATH):
    """
    Guarda el mapeo de índices a nombres de clase.
    
    Args:
        class_indices: Diccionario {nombre_clase: índice}
        save_path: Ruta donde guardar el archivo JSON
    """
    # Invertir el diccionario para tener índice -> nombre
    labels = {v: k for k, v in class_indices.items()}
    
    # Asegurar que el directorio existe
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Labels guardados en: {save_path}")


def load_class_labels(load_path=LABELS_PATH):
    """
    Carga el mapeo de índices a nombres de clase.
    
    Args:
        load_path: Ruta del archivo JSON
    
    Returns:
        Diccionario {índice: nombre_clase}
    """
    with open(load_path, 'r', encoding='utf-8') as f:
        labels = json.load(f)
    
    # Las claves de JSON son strings, convertir a int
    labels = {int(k): v for k, v in labels.items()}
    
    return labels


def count_dataset_images(dataset_dir=DATASET_DIR):
    """
    Cuenta las imágenes en el dataset y muestra estadísticas.
    
    Args:
        dataset_dir: Directorio del dataset
    
    Returns:
        Diccionario con conteo por clase
    """
    stats = {}
    total = 0
    
    print("\n" + "="*50)
    print("📊 ESTADÍSTICAS DEL DATASET")
    print("="*50)
    
    for class_name in sorted(os.listdir(dataset_dir)):
        class_path = os.path.join(dataset_dir, class_name)
        if os.path.isdir(class_path):
            # Contar solo archivos de imagen
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))]
            count = len(images)
            stats[class_name] = count
            total += count
            print(f"  👤 {class_name}: {count} imágenes")
    
    print("-"*50)
    print(f"  📁 Total de clases: {len(stats)}")
    print(f"  🖼️  Total de imágenes: {total}")
    print("="*50 + "\n")
    
    return stats


def print_classification_report(y_true, y_pred, class_names):
    """
    Imprime un reporte de clasificación detallado.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        class_names: Lista de nombres de clases
    """
    print("\n" + "="*60)
    print("📋 REPORTE DE CLASIFICACIÓN")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("="*60 + "\n")


def detect_face_opencv(image):
    """
    Detecta rostros en una imagen usando OpenCV (Haar Cascades).
    Útil para recortar solo el rostro antes de la predicción.
    
    Args:
        image: Imagen en formato OpenCV (BGR)
    
    Returns:
        Lista de coordenadas (x, y, w, h) de rostros detectados
    """
    # Cargar clasificador de rostros
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Convertir a escala de grises
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detectar rostros
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    return faces


# ==============================================================================
# TEST DEL MÓDULO
# ==============================================================================

if __name__ == "__main__":
    print("="*60)
    print("🧪 TEST DEL MÓDULO UTILS")
    print("="*60)
    
    # Verificar si existe el dataset
    if os.path.exists(DATASET_DIR):
        stats = count_dataset_images()
        if not stats:
            print("⚠️  El directorio dataset/ está vacío.")
            print("   Agrega carpetas con fotos para cada persona.")
    else:
        print("⚠️  No se encontró el directorio 'dataset/'")
        print("   Créalo y agrega carpetas con fotos de cada persona.")
    
    print("\n✅ Módulo utils.py cargado correctamente")
    print("   Funciones disponibles:")
    print("   - create_data_generators()")
    print("   - load_and_preprocess_image()")
    print("   - plot_training_history()")
    print("   - plot_confusion_matrix()")
    print("   - plot_predictions()")
    print("   - Y más...")

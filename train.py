"""
==============================================================================
TRAIN.PY - Entrenamiento del Modelo de Reconocimiento Facial
==============================================================================
Script para entrenar una CNN usando Transfer Learning con MobileNetV2
para identificar a los integrantes del grupo.

Uso:
    python train.py
    python train.py --epochs 30 --batch_size 16

Autor: Proyecto de Investigación - Introducción a IA
==============================================================================
"""

import os
import argparse
import numpy as np
from datetime import datetime

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

# Importar funciones de utilidad
from utils import (
    create_data_generators, save_class_labels, count_dataset_images,
    plot_training_history, plot_confusion_matrix, print_classification_report,
    IMG_SIZE, BATCH_SIZE, DATASET_DIR, MODELS_DIR, MODEL_PATH, LABELS_PATH
)


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

# Semilla para reproducibilidad
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def build_model(num_classes, img_size=IMG_SIZE):
    """
    Construye el modelo de reconocimiento facial usando Transfer Learning.
    
    Arquitectura:
    - Base: MobileNetV2 pre-entrenado en ImageNet (sin la capa superior)
    - GlobalAveragePooling2D para reducir dimensiones
    - Capas densas personalizadas para clasificación
    
    Args:
        num_classes: Número de personas a identificar
        img_size: Tamaño de las imágenes de entrada
    
    Returns:
        Modelo de Keras compilado
    """
    print("\n" + "="*60)
    print("🏗️  CONSTRUYENDO MODELO")
    print("="*60)
    
    # Cargar MobileNetV2 pre-entrenado (sin incluir la parte de clasificación)
    base_model = MobileNetV2(
        weights='imagenet',           # Usar pesos pre-entrenados
        include_top=False,            # Excluir capas de clasificación
        input_shape=(*img_size, 3)    # (224, 224, 3)
    )
    
    print(f"✅ MobileNetV2 cargado ({len(base_model.layers)} capas)")
    
    # Congelar las primeras capas del modelo base
    # Esto preserva las características aprendidas en ImageNet
    for layer in base_model.layers[:-20]:  # Descongelar las últimas 20 capas
        layer.trainable = False
    
    # Contar capas entrenables
    trainable_layers = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"📊 Capas entrenables en base: {trainable_layers}")
    
    # Construir la parte superior del modelo (clasificación)
    x = base_model.output
    
    # Global Average Pooling reduce el tensor a un vector
    x = GlobalAveragePooling2D()(x)
    
    # Primera capa densa
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)  # Regularización para evitar overfitting
    
    # Segunda capa densa
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Capa de salida (softmax para clasificación multiclase)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Crear el modelo final
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compilar con optimizador Adam
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Resumen del modelo
    total_params = model.count_params()
    trainable_params = sum(
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    )
    
    print(f"\n📊 Resumen del modelo:")
    print(f"   - Total de parámetros: {total_params:,}")
    print(f"   - Parámetros entrenables: {trainable_params:,}")
    print(f"   - Clases de salida: {num_classes}")
    print("="*60 + "\n")
    
    return model


def train_model(model, train_gen, val_gen, epochs=50):
    """
    Entrena el modelo con los datos proporcionados.
    
    Args:
        model: Modelo de Keras a entrenar
        train_gen: Generador de datos de entrenamiento
        val_gen: Generador de datos de validación
        epochs: Número máximo de épocas
    
    Returns:
        history: Historial de entrenamiento
    """
    print("\n" + "="*60)
    print("🚀 INICIANDO ENTRENAMIENTO")
    print("="*60)
    print(f"   Épocas máximas: {epochs}")
    print(f"   Imágenes de entrenamiento: {train_gen.samples}")
    print(f"   Imágenes de validación: {val_gen.samples}")
    print("="*60 + "\n")
    
    # Asegurar que el directorio de modelos existe
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Callbacks para mejorar el entrenamiento
    callbacks = [
        # Detener si no mejora la validación
        EarlyStopping(
            monitor='val_loss',
            patience=10,              # Esperar 10 épocas sin mejora
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reducir learning rate si se estanca
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,               # Reducir LR a la mitad
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Guardar el mejor modelo
        ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Entrenar el modelo
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\n" + "="*60)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("="*60)
    print(f"   Mejor accuracy de validación: {max(history.history['val_accuracy']):.4f}")
    print(f"   Épocas ejecutadas: {len(history.history['loss'])}")
    print(f"   Modelo guardado en: {MODEL_PATH}")
    print("="*60 + "\n")
    
    return history


def evaluate_model(model, val_gen, class_names):
    """
    Evalúa el modelo y genera métricas y visualizaciones.
    
    Args:
        model: Modelo entrenado
        val_gen: Generador de datos de validación
        class_names: Lista de nombres de clases
    """
    print("\n" + "="*60)
    print("📊 EVALUANDO MODELO")
    print("="*60)
    
    # Evaluar en datos de validación
    val_gen.reset()
    loss, accuracy = model.evaluate(val_gen, verbose=0)
    
    print(f"   Loss: {loss:.4f}")
    print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    
    # Obtener predicciones
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_gen.classes
    
    # Reporte de clasificación
    print_classification_report(y_true, y_pred, class_names)
    
    # Matriz de confusión
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        save_path=os.path.join(MODELS_DIR, 'confusion_matrix.png')
    )
    
    return y_true, y_pred


def main():
    """Función principal de entrenamiento."""
    
    # Parser de argumentos
    parser = argparse.ArgumentParser(
        description='Entrenar modelo de reconocimiento facial'
    )
    parser.add_argument(
        '--epochs', type=int, default=50,
        help='Número máximo de épocas (default: 50)'
    )
    parser.add_argument(
        '--batch_size', type=int, default=BATCH_SIZE,
        help=f'Tamaño del batch (default: {BATCH_SIZE})'
    )
    parser.add_argument(
        '--dataset', type=str, default=DATASET_DIR,
        help=f'Directorio del dataset (default: {DATASET_DIR})'
    )
    
    args = parser.parse_args()
    
    # Banner
    print("\n" + "="*60)
    print("🎯 RECONOCIMIENTO FACIAL CON CNN - ENTRENAMIENTO")
    print("="*60)
    print(f"   Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   TensorFlow: {tf.__version__}")
    print(f"   GPU disponible: {len(tf.config.list_physical_devices('GPU')) > 0}")
    print("="*60)
    
    # Verificar dataset
    if not os.path.exists(args.dataset):
        print(f"\n❌ ERROR: No se encontró el directorio '{args.dataset}'")
        print("   Por favor, crea el directorio y agrega las fotos.")
        print("\n   Estructura esperada:")
        print("   dataset/")
        print("   ├── persona1_nombre/")
        print("   │   ├── foto1.jpg")
        print("   │   └── foto2.jpg")
        print("   └── persona2_nombre/")
        print("       └── foto1.jpg")
        return
    
    # Mostrar estadísticas del dataset
    stats = count_dataset_images(args.dataset)
    
    if len(stats) < 2:
        print("\n❌ ERROR: Se necesitan al menos 2 personas en el dataset")
        return
    
    # Verificar que hay suficientes imágenes
    min_images = min(stats.values())
    if min_images < 3:
        print(f"\n⚠️  ADVERTENCIA: Algunas clases tienen muy pocas imágenes ({min_images})")
        print("   Se recomienda al menos 10-20 imágenes por persona para mejores resultados.")
        print("   El data augmentation ayudará, pero más imágenes son mejores.\n")
    
    # Crear generadores de datos
    print("📂 Cargando dataset con data augmentation...")
    train_gen, val_gen = create_data_generators(
        dataset_dir=args.dataset,
        batch_size=args.batch_size
    )
    
    # Obtener nombres de clases
    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    
    print(f"\n👥 Personas detectadas: {class_names}")
    
    # Guardar mapeo de clases
    save_class_labels(train_gen.class_indices)
    
    # Construir modelo
    model = build_model(num_classes)
    
    # Entrenar modelo
    history = train_model(model, train_gen, val_gen, epochs=args.epochs)
    
    # Visualizar historial de entrenamiento
    plot_training_history(
        history,
        save_path=os.path.join(MODELS_DIR, 'training_history.png')
    )
    
    # Evaluar modelo
    evaluate_model(model, val_gen, class_names)
    
    # Mensaje final
    print("\n" + "="*60)
    print("🎉 ¡ENTRENAMIENTO EXITOSO!")
    print("="*60)
    print(f"   Modelo guardado en: {MODEL_PATH}")
    print(f"   Labels guardados en: {LABELS_PATH}")
    print("\n   Próximos pasos:")
    print("   1. Prueba el modelo con: python predict.py imagen.jpg")
    print("   2. Usa la webcam con: python predict.py --webcam")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

"""
==============================================================================
PREDICT.PY - Predicción e Identificación de Personas
==============================================================================
Script para hacer predicciones con el modelo entrenado.
Soporta predicción de imágenes individuales, múltiples y webcam en tiempo real.

Uso:
    python predict.py imagen.jpg                    # Una imagen
    python predict.py imagen1.jpg imagen2.jpg      # Múltiples imágenes
    python predict.py --folder test_images/        # Carpeta de imágenes
    python predict.py --webcam                     # Webcam en tiempo real
    python predict.py --capture Juan               # Capturar fotos para dataset

Autor: Proyecto de Investigación - Introducción a IA
==============================================================================
"""

import os
import sys
import argparse
import numpy as np
import cv2
from datetime import datetime

# TensorFlow
import tensorflow as tf
from tensorflow.keras.models import load_model

# Importar funciones de utilidad
from utils import (
    load_and_preprocess_image, preprocess_frame, load_class_labels,
    detect_face_opencv, IMG_SIZE, MODEL_PATH, LABELS_PATH, DATASET_DIR
)


# ==============================================================================
# FUNCIONES DE PREDICCIÓN
# ==============================================================================

def predict_image(model, image_path, class_labels, show_image=True):
    """
    Predice la identidad de una persona en una imagen.
    
    Args:
        model: Modelo cargado
        image_path: Ruta a la imagen
        class_labels: Diccionario {índice: nombre}
        show_image: Si mostrar la imagen con resultado
    
    Returns:
        Tupla (nombre_predicho, confianza)
    """
    # Verificar que existe la imagen
    if not os.path.exists(image_path):
        print(f"❌ No se encontró la imagen: {image_path}")
        return None, 0
    
    # Preprocesar imagen
    img = load_and_preprocess_image(image_path)
    
    # Hacer predicción
    predictions = model.predict(img, verbose=0)
    
    # Obtener clase con mayor probabilidad
    pred_idx = np.argmax(predictions[0])
    confidence = predictions[0][pred_idx]
    pred_name = class_labels[pred_idx]
    
    # Mostrar resultado
    print(f"\n🔍 Imagen: {os.path.basename(image_path)}")
    print(f"   👤 Predicción: {pred_name}")
    print(f"   📊 Confianza: {confidence*100:.1f}%")
    
    # Mostrar otras probabilidades si hay pocas clases
    if len(class_labels) <= 5:
        print("\n   Probabilidades:")
        for idx, prob in enumerate(predictions[0]):
            indicator = "→" if idx == pred_idx else " "
            print(f"   {indicator} {class_labels[idx]}: {prob*100:.1f}%")
    
    # Mostrar imagen con resultado
    if show_image:
        import matplotlib.pyplot as plt
        from tensorflow.keras.preprocessing.image import load_img
        
        img_display = load_img(image_path, target_size=IMG_SIZE)
        
        plt.figure(figsize=(8, 8))
        plt.imshow(img_display)
        plt.axis('off')
        
        # Color según confianza
        color = 'green' if confidence > 0.7 else 'orange' if confidence > 0.4 else 'red'
        
        plt.title(
            f'Predicción: {pred_name}\nConfianza: {confidence*100:.1f}%',
            fontsize=16, fontweight='bold', color=color
        )
        plt.tight_layout()
        plt.show()
    
    return pred_name, confidence


def predict_folder(model, folder_path, class_labels):
    """
    Predice todas las imágenes en una carpeta.
    
    Args:
        model: Modelo cargado
        folder_path: Ruta a la carpeta
        class_labels: Diccionario {índice: nombre}
    """
    # Extensiones de imagen válidas
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    
    # Obtener lista de imágenes
    images = [f for f in os.listdir(folder_path) 
              if f.lower().endswith(valid_extensions)]
    
    if not images:
        print(f"❌ No se encontraron imágenes en: {folder_path}")
        return
    
    print(f"\n📁 Procesando {len(images)} imágenes de: {folder_path}")
    print("="*60)
    
    results = []
    
    for image_name in images:
        image_path = os.path.join(folder_path, image_name)
        pred_name, confidence = predict_image(
            model, image_path, class_labels, show_image=False
        )
        results.append((image_name, pred_name, confidence))
    
    # Resumen de resultados
    print("\n" + "="*60)
    print("📋 RESUMEN DE PREDICCIONES")
    print("="*60)
    print(f"{'Imagen':<30} {'Predicción':<20} {'Confianza':>10}")
    print("-"*60)
    
    for image_name, pred_name, confidence in results:
        conf_str = f"{confidence*100:.1f}%"
        print(f"{image_name:<30} {pred_name:<20} {conf_str:>10}")
    
    print("="*60)


def run_webcam(model, class_labels):
    """
    Ejecuta reconocimiento facial en tiempo real usando la webcam.
    
    Args:
        model: Modelo cargado
        class_labels: Diccionario {índice: nombre}
    """
    print("\n" + "="*60)
    print("📷 MODO WEBCAM - Reconocimiento en Tiempo Real")
    print("="*60)
    print("   Presiona 'q' para salir")
    print("   Presiona 's' para guardar captura")
    print("="*60 + "\n")
    
    # Abrir webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ No se pudo abrir la webcam")
        return
    
    # Configurar resolución
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Cargar detector de rostros
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    frame_count = 0
    prediction_interval = 5  # Predecir cada N frames
    current_prediction = ""
    current_confidence = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Voltear horizontalmente para efecto espejo
        frame = cv2.flip(frame, 1)
        
        # Detectar rostros
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
        
        # Dibujar rectángulos en rostros detectados
        for (x, y, w, h) in faces:
            # Hacer predicción cada N frames
            if frame_count % prediction_interval == 0:
                # Extraer rostro
                face_roi = frame[y:y+h, x:x+w]
                
                # Preprocesar
                face_processed = preprocess_frame(face_roi)
                
                # Predecir
                predictions = model.predict(face_processed, verbose=0)
                pred_idx = np.argmax(predictions[0])
                current_prediction = class_labels[pred_idx]
                current_confidence = predictions[0][pred_idx]
            
            # Color según confianza
            if current_confidence > 0.7:
                color = (0, 255, 0)  # Verde
            elif current_confidence > 0.4:
                color = (0, 165, 255)  # Naranja
            else:
                color = (0, 0, 255)  # Rojo
            
            # Dibujar rectángulo
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Mostrar predicción
            label = f"{current_prediction}: {current_confidence*100:.1f}%"
            
            # Fondo para el texto
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(frame, (x, y-30), (x+text_width+10, y), color, -1)
            
            # Texto
            cv2.putText(frame, label, (x+5, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Mostrar instrucciones
        cv2.putText(frame, "Presiona 'q' para salir, 's' para captura",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Mostrar frame
        cv2.imshow('Reconocimiento Facial - CNN', frame)
        
        # Manejar teclas
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Guardar captura
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'captura_{timestamp}.jpg'
            cv2.imwrite(filename, frame)
            print(f"✅ Captura guardada: {filename}")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Webcam cerrada")


def capture_photos(person_name, num_photos=20):
    """
    Captura fotos de una persona para el dataset.
    
    Args:
        person_name: Nombre de la persona (será el nombre de la carpeta)
        num_photos: Número de fotos a capturar
    """
    print("\n" + "="*60)
    print(f"📸 CAPTURA DE FOTOS PARA: {person_name}")
    print("="*60)
    print(f"   Se capturarán {num_photos} fotos")
    print("   Presiona ESPACIO para capturar")
    print("   Presiona 'q' para terminar")
    print("   Mueve la cabeza en diferentes ángulos")
    print("="*60 + "\n")
    
    # Crear directorio para la persona
    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)
    
    # Abrir webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ No se pudo abrir la webcam")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Cargar detector de rostros
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    photos_taken = 0
    
    while photos_taken < num_photos:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Detectar rostros
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
        
        # Dibujar rectángulos
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Mostrar contador
        cv2.putText(frame, f"Fotos: {photos_taken}/{num_photos}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "ESPACIO: capturar | Q: salir",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow(f'Capturando fotos de {person_name}', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Espacio para capturar
            if len(faces) > 0:
                # Guardar el rostro detectado
                x, y, w, h = faces[0]
                
                # Agregar margen
                margin = 30
                y1 = max(0, y - margin)
                y2 = min(frame.shape[0], y + h + margin)
                x1 = max(0, x - margin)
                x2 = min(frame.shape[1], x + w + margin)
                
                face_img = frame[y1:y2, x1:x2]
                
                # Guardar
                filename = f"{person_name}_{photos_taken+1:03d}.jpg"
                filepath = os.path.join(person_dir, filename)
                cv2.imwrite(filepath, face_img)
                
                photos_taken += 1
                print(f"✅ Foto {photos_taken}/{num_photos} guardada")
                
                # Efecto visual de captura
                cv2.rectangle(frame, (0, 0), (640, 480), (0, 255, 0), 10)
                cv2.imshow(f'Capturando fotos de {person_name}', frame)
                cv2.waitKey(200)
            else:
                print("⚠️  No se detectó rostro. Intenta de nuevo.")
        
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print(f"✅ Captura completada: {photos_taken} fotos")
    print(f"   Guardadas en: {person_dir}")
    print("="*60 + "\n")


def load_trained_model():
    """Carga el modelo entrenado y las etiquetas."""
    
    # Verificar que existe el modelo
    if not os.path.exists(MODEL_PATH):
        print(f"❌ No se encontró el modelo en: {MODEL_PATH}")
        print("   Primero entrena el modelo con: python train.py")
        sys.exit(1)
    
    # Verificar que existen las etiquetas
    if not os.path.exists(LABELS_PATH):
        print(f"❌ No se encontraron las etiquetas en: {LABELS_PATH}")
        print("   Primero entrena el modelo con: python train.py")
        sys.exit(1)
    
    # Cargar modelo
    print(f"📂 Cargando modelo desde: {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    
    # Cargar etiquetas
    class_labels = load_class_labels()
    print(f"✅ Modelo cargado. Clases: {list(class_labels.values())}")
    
    return model, class_labels


def main():
    """Función principal."""
    
    parser = argparse.ArgumentParser(
        description='Predicción de reconocimiento facial',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python predict.py imagen.jpg              Predecir una imagen
  python predict.py img1.jpg img2.jpg       Predecir múltiples imágenes
  python predict.py --folder test_images/   Predecir carpeta completa
  python predict.py --webcam                Modo webcam tiempo real
  python predict.py --capture Juan          Capturar fotos para dataset
        """
    )
    
    parser.add_argument(
        'images', nargs='*',
        help='Rutas a las imágenes a predecir'
    )
    parser.add_argument(
        '--folder', type=str,
        help='Carpeta con imágenes a predecir'
    )
    parser.add_argument(
        '--webcam', action='store_true',
        help='Activar reconocimiento con webcam'
    )
    parser.add_argument(
        '--capture', type=str, metavar='NOMBRE',
        help='Capturar fotos de una persona para el dataset'
    )
    parser.add_argument(
        '--num_photos', type=int, default=20,
        help='Número de fotos a capturar (default: 20)'
    )
    
    args = parser.parse_args()
    
    # Banner
    print("\n" + "="*60)
    print("🎯 RECONOCIMIENTO FACIAL CON CNN - PREDICCIÓN")
    print("="*60)
    
    # Modo captura (no necesita modelo)
    if args.capture:
        capture_photos(args.capture, args.num_photos)
        return
    
    # Para los demás modos, cargar el modelo
    model, class_labels = load_trained_model()
    
    # Modo webcam
    if args.webcam:
        run_webcam(model, class_labels)
        return
    
    # Modo carpeta
    if args.folder:
        if not os.path.isdir(args.folder):
            print(f"❌ No se encontró la carpeta: {args.folder}")
            return
        predict_folder(model, args.folder, class_labels)
        return
    
    # Modo imágenes individuales
    if args.images:
        for image_path in args.images:
            predict_image(model, image_path, class_labels)
        return
    
    # Si no se especificó nada, mostrar ayuda
    parser.print_help()


if __name__ == "__main__":
    main()

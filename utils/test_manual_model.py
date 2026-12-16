import numpy as np
import argparse
import pickle
import pywt
import os
import json
from keras.models import load_model

# --- CONFIGURACIÓN OBLIGATORIA ---
WAVELET = "haar" 

MODEL_PATH = f"model/{WAVELET}_model/model_FDM-{WAVELET}-108-(keras).keras" 

SCALERS_DIR = f"data_pre/{WAVELET}_scaler" 

IMAGE_SIZE = (300, 300)

def load_categories():
    path = 'data_pre/categories_dataset.json'
    with open(path, 'r') as f:
        categories = json.load(f)
        return categories
    
CLASS_NAMES =  load_categories()

def get_dwt_input_from_image(img_array_2d, level, WAVELET, scaler):
    # 1. Aplicar DWT
    coeffs = pywt.wavedec2(img_array_2d, WAVELET, level=level)
    
    # 2. Extraer cA (coeficiente de aproximación)
    cA = coeffs[0]
    
    # 3. Aplanar para el scaler (el scaler espera 2D: (n_samples, n_features))
    original_shape = cA.shape
    cA_flat = cA.reshape(1, -1) # 1 muestra, N*M features
    
    # 4. Transformar (usar el scaler ya ajustado)
    cA_scaled_flat = scaler.transform(cA_flat)
    
    # 5. Regresar a la forma de imagen (H, W)
    cA_scaled = cA_scaled_flat.reshape(original_shape)
    
    # 6. Añadir dimensión de canal (H, W, 1)
    dwt_input = np.expand_dims(cA_scaled, axis=-1)
    
    # 7. Añadir dimensión de batch (1, H, W, 1)
    dwt_input = np.expand_dims(dwt_input, axis=0)
    
    return dwt_input

def preprocess_for_prediction(image_path, scalers_dict):
    # --- Cargar y procesar imagen base ---
    try:
        # Carga en escala de grises y redimensiona
        img = image.load_img(image_path, target_size=IMAGE_SIZE, color_mode="grayscale")
        img_array = image.img_to_array(img) # Shape (300, 300, 1)
    except Exception as e:
        print(f"Error cargando la imagen {image_path}: {e}")
        return None

    # --- 1. Preparar Input_Raw (InputA) ---
    # ¡IMPORTANTE! Asume normalización 0-1. 
    # Si usaste un scaler para 'Input_Raw', debes cargarlo y usarlo aquí.
    input_raw = img_array
    input_raw = np.expand_dims(input_raw, axis=0) # Shape (1, 300, 300, 1)

    # --- 2. Preparar Inputs DWT (InputB, C, D) ---
    # pywt.wavedec2 necesita un array 2D (sin canal)
    img_array_2d = img_array.squeeze(axis=-1) # Shape (300, 300)
    
    try:
        # InputB (Nivel 1)
        input_l1 = get_dwt_input_from_image(img_array_2d, 1, WAVELET, scalers_dict['L1'])
        
        # InputC (Nivel 2)
        input_l2 = get_dwt_input_from_image(img_array_2d, 2, WAVELET, scalers_dict['L2'])
        
        # InputD (Nivel 3)
        input_l3 = get_dwt_input_from_image(img_array_2d, 3, WAVELET, scalers_dict['L3'])
    
    except Exception as e:
        print(f"Error durante la transformación DWT o escalado: {e}")
        return None

    # Devolver los 4 inputs listos para el modelo
    return input_raw, input_l1, input_l2, input_l3

def interpret_prediction(prediction, class_names):
    predicted_index = np.argmax(prediction[0])
    predicted_class = class_names[predicted_index]
    confidence = np.max(prediction[0]) * 100
    return predicted_class, confidence

def main():
    parser = argparse.ArgumentParser(description="Clasificador de texturas (Multi-Input DWT)")
    parser.add_argument("image_path", help="Ruta de la imagen a clasificar")
    args = parser.parse_args()
    
    # --- PASO 1: Cargar Modelo y Scalers ---
    print(f"Cargando modelo: {MODEL_PATH}")
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        print(f"Error crítico cargando el modelo: {e}")
        return

    print(f"Cargando scalers para la WAVELET: {WAVELET}")
    
    # Construir nombres de archivo dinámicamente
    scaler_l1_path = os.path.join(SCALERS_DIR, f"scaler_{WAVELET}_L1.pkl")
    scaler_l2_path = os.path.join(SCALERS_DIR, f"scaler_{WAVELET}_L2.pkl")
    scaler_l3_path = os.path.join(SCALERS_DIR, f"scaler_{WAVELET}_L3.pkl")

    try:
        scalers = {
            'L1': pickle.load(open(scaler_l1_path, 'rb')),
            'L2': pickle.load(open(scaler_l2_path, 'rb')),
            'L3': pickle.load(open(scaler_l3_path, 'rb')),
        }
    except FileNotFoundError as e:
        print(f"Error crítico: No se encontró un archivo scaler: {e}")
        print("Asegúrate que los archivos .pkl existen y la variable SCALERS_DIR es correcta.")
        return
    
    print("Modelo y scalers cargados.")

    # --- PASO 2: Preprocesar la imagen de entrada ---
    print(f"Procesando imagen: {args.image_path}")
    
    inputs = preprocess_for_prediction(args.image_path, scalers)
    
    if inputs is None:
        print("Fallo el preprocesamiento de la imagen.")
        return
        
    (input_raw, input_l1, input_l2, input_l3) = inputs

    # --- PASO 3: Realizar la predicción ---
    # El modelo funcional espera una lista de inputs
    # en el mismo orden en que fue definido (A, B, C, D)
    print("Realizando predicción...")
    prediction_raw = model.predict([input_raw, input_l1, input_l2, input_l3])
    
    # --- PASO 4: Interpretar la predicción ---
    clase, confianza = interpret_prediction(prediction_raw, CLASS_NAMES)
    
    print("\n--- ¡Predicción Lista! ---")
    print(f"Textura detectada: {clase}")
    print(f"Confianza: {confianza:.2f}%")

if __name__ == "__main__":
    main()

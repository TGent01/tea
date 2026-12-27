# Configuración centralizada de hiperparámetros para el entrenamiento del
# modelo CNN-LSTM (detección de patrones de motricidad en TEA).
#
# Ajustar los valores acá en vez de editarlos sueltos dentro de los scripts de
# preprocesamiento/, modelo/ y entrenamiento/. Cada corrida con una
# configuración distinta queda documentada simplemente guardando una copia de
# este archivo (por ejemplo config_v1.py, config_v2.py...), lo cual sirve
# como registro del ajuste de hiperparámetros para la sección de resultados.
#
# Todas las rutas relativas se resuelven desde la raíz del proyecto (la carpeta
# que contiene configuracion/), así los scripts funcionan sin importar desde
# dónde se ejecuten.

import os

RAIZ_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ruta_proyecto(*partes):
    """Ruta absoluta dentro del proyecto (las rutas absolutas se respetan tal cual)."""
    return os.path.join(RAIZ_PROYECTO, *partes)


CONFIG = {
    # --- Videos de entrada ---
    # Estructura esperada (una subcarpeta por clase, con los videos adentro):
    #   Dataset_TEA/
    #       ArmFlapping/   video1.mp4, video2.mp4, ...
    #       HeadBanging/   ...
    #       Spinning/      ...
    # Se usa el video completo: ya no hace falta labels_TEA.csv.
    'input_dir': ruta_proyecto(os.environ.get('INPUT_DIR', 'Dataset_TEA')),

    # Clases a usar = nombres de las subcarpetas de 'input_dir'.
    #   None -> se usan todas las subcarpetas que existan, en orden alfabético.
    #   Lista -> solo esas clases y en ese orden (el orden define el índice de
    #            cada clase en la salida de la red), por ejemplo:
    #            'clases': ['ArmFlapping', 'HeadBanging', 'Spinning'],
    # Si se cambian las clases hay que volver a correr extraer_frame y construir_dataset.
    'clases': ['Aleteo','Balanceo','Giro'],
    'extensiones_video': ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.mpg', '.mpeg', '.wmv'),

    # --- Datos ---
    # Carpeta con X_train.npy, X_test.npy, y_train.npy, y_test.npy y clases.txt.
    # Para probar otro dataset (ej. UCF101) sin tocar este archivo:
    #   Windows (cmd):  set DATASET_DIR=dataset_ucf101      Linux/Mac: export DATASET_DIR=dataset_ucf101
    'dataset_dir': ruta_proyecto(os.environ.get('DATASET_DIR', 'dataset_listo')),
    'sequence_length': 40,       # frames por video
    'image_size': 64,            # alto/ancho de cada frame en píxeles
    'test_split': 0.25,          # proporción de videos reservada para test (construir_dataset)
    'test_size': 0.2,            # proporción de validación dentro del set de entrenamiento
    'seed': 42,                  # semilla fija, para que una misma corrida sea reproducible

    # --- Salidas (modelos .keras y resultados .json) ---
    'resultados_dir': ruta_proyecto(os.environ.get('RESULTADOS_DIR', 'resultados')),

    # --- Entrenamiento ---
    'batch_size': 8,
    'learning_rate': 5e-4,
    'clipnorm': 1.0,             # recorte de gradiente, protección extra con este learning rate
    'epochs': 500,
    'early_stopping_patience': 15,

    # --- Búsqueda de semillas (entrenar_multiples_semillas*.py) ---
    # Entrena una semilla por vez, de 'semilla_inicio' a 'semilla_fin' (ambas
    # incluidas), y se detiene en cuanto una alcanza 'umbral_accuracy' en test.
    # También se pueden pasar por consola:
    #   python -m entrenamiento.entrenar_multiples_semillas 0 10
    'semilla_inicio': 0,
    'semilla_fin': 10,
    'umbral_accuracy': 0.6,

    # --- Validación cruzada (validacion_cruzada.py / validacion_cruzada_resnet.py) ---
    # Usa todos los videos juntos (train + test) repartidos en 'kfold_splits' folds
    # estratificados por clase; cada video se evalúa exactamente una vez por repetición.
    'kfold_splits': 5,
    'kfold_repeticiones': 3,     # >1 repite el k-fold con otro reparto (más estable, más lento)

    # --- Preprocesamiento de frames (extraer_frame.py / preprocesamiento.py) ---
    # Si cambiás estos valores hay que volver a correr extraer_frame,
    # construir_dataset (y extraer_features_resnet para ResNet).
    'frames_dir': ruta_proyecto(os.environ.get('FRAMES_DIR','Frames_TEA')),  # carpeta de salida de los frames; usar
                                                          # 'Frames_TEA' si ambos filtros están desactivados
    'usar_yolo': False,           # recortar un cuadrado centrado en la persona detectada
    'yolo_modelo': 'yolov8n-pose.pt',  # modelo de pose: amplía la caja a muñecas y manos para
                                 # no cortarlas (con 'yolov8n.pt' se usa solo la caja de persona);
                                 # yolov8s/m-pose más precisos y lentos
    'yolo_conf': 0.25,           # confianza mínima de detección
    'yolo_kp_conf': 0.3,         # confianza mínima de un punto clave (muñeca, codo...) para usarlo
    'yolo_rellenar': True,       # si el recorte no entra en el video, completar con negro en vez
                                 # de achicarlo (achicarlo corta los brazos abiertos a los costados)
    'yolo_modo': 'fijo',         # 'fijo': un recorte por video que abarca todos los movimientos
                                 #         del niño (nunca lo corta);
                                 # 'seguimiento': el recorte sigue al niño frame a frame
    'yolo_margen': 0.3,          # margen extra alrededor de la caja (0.3 = 30 %); subirlo si se corta
    'yolo_suavizado': 0.6,       # solo modo 'seguimiento': 0 = sin suavizado; más alto = más estable
    'usar_clahe': True,          # mejora de contraste local (CLAHE sobre canal L de LAB)
    'clahe_clip_limit': 2.0,
    'clahe_tile_grid': 8,

    # --- Augmentation ---
    # Solo espejo horizontal por ahora (ver entrenar_modelo.py). Si se agregan
    # más tipos de aumento (brillo, rotación), sus parámetros van acá.
    'augmentation_multiplier': 2,   # 2 = original + espejo horizontal
    'horizontal_flip': True,

    # --- Regularización (arquitectura) ---
    # Configuración "liviana": la que dio mejores resultados empíricos con
    # este dataset (comparada contra la versión con BatchNormalization).
    'usar_batch_norm': False,
    'dropout_cnn': 0.3,
    'dropout_lstm': 0.3,
    'l2_reg': 0.0,                # 0.0 = sin regularización L2
}

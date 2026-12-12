"""Junta los frames extraídos por extraer_frame.py en arrays listos para entrenar.

Lee <frames_dir>/<clase>/<video>/frame_XX.jpg (mismas clases y mismo orden que
'clases' en configuracion/config.py) y guarda en 'dataset_dir':
    X_train.npy, X_test.npy, y_train.npy, y_test.npy, clases.txt

Uso (desde la raíz del proyecto):
    python -m preprocesamiento.construir_dataset
"""
import os

import cv2
import numpy as np
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from tea.configuracion import CONFIG
from tea.preprocesamiento.recorrido import listar_clases

FRAMES_DIR = CONFIG['frames_dir']   # misma carpeta que escribe extraer_frame.py
DATASET_DIR = CONFIG['dataset_dir']
SEQUENCE_LENGTH = CONFIG['sequence_length']
IMAGE_HEIGHT = IMAGE_WIDTH = CONFIG['image_size']


def cargar_secuencia(ruta_video_frames):
    """Carga los SEQUENCE_LENGTH frames de una carpeta de video como un array
    (SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3) normalizado en [0, 1]."""
    archivos = sorted(
        a for a in os.listdir(ruta_video_frames) if a.lower().endswith(".jpg")
    )  # frame_00.jpg, frame_01.jpg, ...
    frames = []
    for archivo in archivos:
        img = cv2.imread(os.path.join(ruta_video_frames, archivo))
        if img is None:
            continue
        if img.shape[:2] != (IMAGE_HEIGHT, IMAGE_WIDTH):
            # Frames de una extracción con otro image_size: no mezclar tamaños.
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img.astype(np.float32) / 255.0)

    if len(frames) != SEQUENCE_LENGTH:
        # Video con menos frames de los esperados (video ilegible, error de
        # extracción, etc.). Se descarta para no romper la forma del tensor.
        return None

    return np.array(frames, dtype=np.float32)


def construir_dataset(clases):
    features = []
    labels = []
    videos_descartados = []

    for idx_clase, categoria in enumerate(clases):
        ruta_categoria = os.path.join(FRAMES_DIR, categoria)
        for video in sorted(os.listdir(ruta_categoria)):
            ruta_video_frames = os.path.join(ruta_categoria, video)
            if not os.path.isdir(ruta_video_frames):
                continue

            secuencia = cargar_secuencia(ruta_video_frames)
            if secuencia is None:
                videos_descartados.append(f"{categoria}/{video}")
                continue

            features.append(secuencia)
            labels.append(idx_clase)

    if videos_descartados:
        print(f"\nAVISO: se descartaron {len(videos_descartados)} videos "
              f"por no tener {SEQUENCE_LENGTH} frames de {IMAGE_HEIGHT}x{IMAGE_WIDTH}:")
        for v in videos_descartados:
            print(f"  - {v}")

    if not features:
        raise SystemExit(f"No hay ningún video válido en '{FRAMES_DIR}'. "
                         f"¿Se corrió python -m preprocesamiento.extraer_frame?")

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    print(f"\nDataset construido: X={X.shape}, y={y.shape}")
    for idx_clase, categoria in enumerate(clases):
        print(f"  {categoria}: {(y == idx_clase).sum()} videos")

    return X, y


def main():
    clases = listar_clases(FRAMES_DIR)
    print(f"Clases: {clases}")
    X, y = construir_dataset(clases)

    vacias = [c for i, c in enumerate(clases) if (y == i).sum() < 2]
    if vacias:
        raise SystemExit(f"Las clases {vacias} tienen menos de 2 videos válidos: "
                         f"no se pueden repartir entre train y test.")

    y_onehot = to_categorical(y, num_classes=len(clases))

    # stratify=y (no y_onehot) para mantener la proporción de clases en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_onehot,
        test_size=CONFIG['test_split'],
        random_state=CONFIG['seed'],
        stratify=y,
        shuffle=True,
    )

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    os.makedirs(DATASET_DIR, exist_ok=True)
    np.save(os.path.join(DATASET_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(DATASET_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(DATASET_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(DATASET_DIR, "y_test.npy"), y_test)
    with open(os.path.join(DATASET_DIR, "clases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(clases))

    print(f"\nGuardado en {DATASET_DIR} (X_train.npy, X_test.npy, y_train.npy, "
          "y_test.npy, clases.txt)")


if __name__ == "__main__":
    main()

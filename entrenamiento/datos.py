"""Carga del dataset preparado por preprocesamiento/ y rutas de salida, compartidas por los scripts de entrenamiento."""
import os

import numpy as np

from tea.configuracion import CONFIG


def _ruta_dataset(nombre):
    ruta = os.path.join(CONFIG['dataset_dir'], nombre)
    if not os.path.exists(ruta):
        raise SystemExit(f"Falta {ruta}. Correr antes python -m preprocesamiento.construir_dataset "
                         f"(y python -m preprocesamiento.extraer_features_resnet para ResNet).")
    return ruta


def cargar_clases():
    with open(_ruta_dataset("clases.txt"), encoding="utf-8") as f:
        return f.read().splitlines()


def cargar_split(split, sufijo=""):
    """Devuelve (X, y) de 'train' o 'test'.

    sufijo: "" para los frames, "_resnet_features" o "_resnet_features_espejo"
    para las características precalculadas de ResNet50.
    """
    X = np.load(_ruta_dataset(f"X_{split}{sufijo}.npy"))
    y = np.load(_ruta_dataset(f"y_{split}.npy"))
    return X, y


def ruta_resultado(nombre_archivo):
    """Ruta dentro de CONFIG['resultados_dir'] (la crea si no existe)."""
    os.makedirs(CONFIG['resultados_dir'], exist_ok=True)
    return os.path.join(CONFIG['resultados_dir'], nombre_archivo)

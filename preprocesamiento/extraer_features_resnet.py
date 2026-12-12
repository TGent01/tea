"""Precalcula las características de ResNet50 (congelado) para cada video del dataset.

Lee X_train.npy / X_test.npy de 'dataset_dir' y guarda, para cada uno, las
características del original y de su espejo horizontal:
    X_{train,test}_resnet_features.npy, X_{train,test}_resnet_features_espejo.npy

Uso (desde la raíz del proyecto):
    python -m preprocesamiento.extraer_features_resnet
"""
import os

import numpy as np

from tea.configuracion import CONFIG
from tea.modelo.resnet_extractor import crear_extractor_resnet_congelado


def _vigente(ruta_features, ruta_fuente):
    """True si las características ya existen y son más nuevas que el dataset del que salen."""
    return os.path.exists(ruta_features) and os.path.getmtime(ruta_features) >= os.path.getmtime(ruta_fuente)


def main():
    extractor = None  # se carga recién si hay algo que calcular

    for split in ["train", "test"]:
        ruta_X = os.path.join(CONFIG['dataset_dir'], f"X_{split}.npy")
        X = None

        # Para cada split se calculan las características del original y de su versión
        # espejada horizontalmente (aumento de datos). El espejo del split 'test' no se usa
        # en los entrenamientos con split fijo, pero la validación cruzada lo necesita:
        # cualquier video puede caer en el entrenamiento de algún fold.
        # Solo se recalcula lo que falta o quedó viejo respecto de X_{split}.npy.
        for sufijo, espejar in [("", False), ("_espejo", True)]:
            salida = os.path.join(CONFIG['dataset_dir'], f"X_{split}_resnet_features{sufijo}.npy")
            if _vigente(salida, ruta_X):
                print(f"[{split}{sufijo}] ya está calculado y vigente: {salida} (se omite)")
                continue

            if extractor is None:
                print("Cargando ResNet50 preentrenado (puede tardar la primera vez, descarga los pesos)...")
                extractor = crear_extractor_resnet_congelado()
            if X is None:
                X = np.load(ruta_X)

            print(f"\nProcesando '{split}'{' (espejo)' if espejar else ''}: entrada {X.shape}")
            entrada = np.flip(X, axis=3) if espejar else X  # eje 3 = ancho del frame (N,T,H,W,C)
            features = _extraer_en_lotes(extractor, entrada)
            np.save(salida, features)
            print(f"  Guardado {salida}: {features.shape}")

    print(f"\nListo. Características disponibles en {CONFIG['dataset_dir']}/:")
    print("  X_train_resnet_features.npy, X_train_resnet_features_espejo.npy")
    print("  X_test_resnet_features.npy,  X_test_resnet_features_espejo.npy")
    print("(las etiquetas y_train.npy / y_test.npy / clases.txt son las mismas de siempre)")


def _extraer_en_lotes(extractor, X, lote=4):
    features = []
    for i in range(0, len(X), lote):
        feats = extractor.predict(X[i:i + lote], verbose=0)
        features.append(feats)
        print(f"    {min(i + lote, len(X))}/{len(X)} videos procesados")
    return np.concatenate(features, axis=0)


if __name__ == "__main__":
    main()

import numpy as np
from keras.models import Model
from keras.layers import Input, TimeDistributed, Resizing, Rescaling, Lambda
from keras.applications import ResNet50
from keras.applications.resnet50 import preprocess_input

from config import CONFIG

SEQUENCE_LENGTH = CONFIG['sequence_length']
IMAGE_HEIGHT = IMAGE_WIDTH = CONFIG['image_size']
CANALES = 3
RESNET_INPUT_SIZE = 224


def crear_extractor_resnet_congelado():
    """Solo la parte SIN pesos entrenables: resize + preprocesamiento +
    ResNet50 congelado. No incluye la capa de proyección (esa sí tiene
    pesos entrenables y se entrena después, rápido, sobre estas
    características ya calculadas)."""
    entrada = Input(shape=(SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, CANALES))
    x = TimeDistributed(Resizing(RESNET_INPUT_SIZE, RESNET_INPUT_SIZE))(entrada)
    x = TimeDistributed(Rescaling(255.0))(x)
    x = Lambda(preprocess_input, output_shape=lambda s: s)(x)

    resnet_base = ResNet50(include_top=False, weights="imagenet", pooling="avg")
    resnet_base.trainable = False

    salida = TimeDistributed(resnet_base)(x)  # (SEQUENCE_LENGTH, 2048)
    return Model(inputs=entrada, outputs=salida, name="ResNet50_congelado")


def main():
    print("Cargando ResNet50 preentrenado (puede tardar la primera vez, descarga los pesos)...")
    extractor = crear_extractor_resnet_congelado()

    for split in ["train", "test"]:
        print(f"\nProcesando split '{split}'...")
        X = np.load(f"dataset_listo/X_{split}.npy")
        print(f"  Entrada: {X.shape}")

        features = _extraer_en_lotes(extractor, X)
        print(f"  Salida: {features.shape}")
        np.save(f"dataset_listo/X_{split}_resnet_features.npy", features)

        # Solo para 'train': también extraemos las características de la
        # versión espejada horizontalmente, para poder aplicar el mismo
        # aumento de datos que usa el pipeline de la CNN propia. No se hace
        # para 'test' porque el test nunca debe aumentarse.
        if split == "train":
            print("  Procesando versión espejada (para aumento de datos)...")
            X_espejo = np.flip(X, axis=3)  # eje 3 = ancho del frame (formato N,T,H,W,C)
            features_espejo = _extraer_en_lotes(extractor, X_espejo)
            np.save("dataset_listo/X_train_resnet_features_espejo.npy", features_espejo)
            print(f"  Salida (espejo): {features_espejo.shape}")

    print("\nListo. Características guardadas como:")
    print("  dataset_listo/X_train_resnet_features.npy")
    print("  dataset_listo/X_train_resnet_features_espejo.npy")
    print("  dataset_listo/X_test_resnet_features.npy")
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

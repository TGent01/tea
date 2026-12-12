from keras.models import Model
from keras.layers import Input, TimeDistributed, Resizing, Rescaling, Lambda
from keras.applications import ResNet50
from keras.applications.resnet50 import preprocess_input

from tea.configuracion import CONFIG

SEQUENCE_LENGTH = CONFIG['sequence_length']
IMAGE_HEIGHT = IMAGE_WIDTH = CONFIG['image_size']
CANALES = 3
RESNET_INPUT_SIZE = 224
RESNET_FEATURE_DIM = 2048  # salida de ResNet50 con pooling="avg"


def crear_extractor_resnet_congelado():
    """Solo la parte SIN pesos entrenables: resize + preprocesamiento +
    ResNet50 congelado. No incluye la capa de proyección (esa sí tiene
    pesos entrenables y se entrena después, rápido, sobre estas
    características ya calculadas -- ver modelo_resnet_lstm.py)."""
    entrada = Input(shape=(SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, CANALES))
    x = TimeDistributed(Resizing(RESNET_INPUT_SIZE, RESNET_INPUT_SIZE))(entrada)
    x = TimeDistributed(Rescaling(255.0))(x)
    x = Lambda(preprocess_input, output_shape=lambda s: s)(x)

    resnet_base = ResNet50(include_top=False, weights="imagenet", pooling="avg")
    resnet_base.trainable = False

    salida = TimeDistributed(resnet_base)(x)  # (SEQUENCE_LENGTH, 2048)
    return Model(inputs=entrada, outputs=salida, name="ResNet50_congelado")

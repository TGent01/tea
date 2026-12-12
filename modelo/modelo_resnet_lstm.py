from keras.models import Model
from keras.layers import Input, TimeDistributed, Dense

from tea.configuracion import CONFIG
from tea.modelo.modelo_lstm import crear_lstm_clasificador, FEATURE_DIM
from tea.modelo.resnet_extractor import RESNET_FEATURE_DIM

SEQUENCE_LENGTH = CONFIG['sequence_length']


def crear_modelo_resnet_lstm(num_clases, feature_dim=RESNET_FEATURE_DIM, dropout_lstm=0.3, l2_reg=0.0):
    """Clasificador sobre características de ResNet50 ya precalculadas
    (preprocesamiento/extraer_features_resnet.py).

    Una proyección entrenable lleva cada vector de 2048 a FEATURE_DIM (64, el
    mismo tamaño que produce la CNN propia) y después se usa exactamente el
    mismo LSTM, para comparar ambos extractores en igualdad de condiciones.
    """
    entrada = Input(shape=(SEQUENCE_LENGTH, feature_dim), name="features_resnet")
    x = TimeDistributed(Dense(FEATURE_DIM, activation="relu"), name=f"proyeccion_{FEATURE_DIM}")(entrada)

    clasificador = crear_lstm_clasificador(num_clases, dropout=dropout_lstm, l2_reg=l2_reg)
    return Model(inputs=entrada, outputs=clasificador(x), name="ResNet_LSTM_TEA")


if __name__ == "__main__":
    crear_modelo_resnet_lstm(num_clases=3).summary()

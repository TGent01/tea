import numpy as np
import keras
from keras.models import Model
from keras.layers import Input, TimeDistributed, Dense
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from modelo_lstm import crear_lstm_clasificador
from config import CONFIG

SEMILLAS = [0, 1, 2, 3, 4]
FEATURE_DIM_PROYECCION = 64

# --- Cargar las características ya precalculadas (una sola vez) ---
X_train_full = np.load("dataset_listo/X_train_resnet_features.npy")
X_train_full_espejo = np.load("dataset_listo/X_train_resnet_features_espejo.npy")
X_test = np.load("dataset_listo/X_test_resnet_features.npy")
y_train_full = np.load("dataset_listo/y_train.npy")
y_test = np.load("dataset_listo/y_test.npy")

with open("dataset_listo/clases.txt", encoding="utf-8") as f:
    CLASES = f.read().splitlines()

y_real = np.argmax(y_test, axis=1)
etiquetas_enteras = np.argmax(y_train_full, axis=1)
indices = np.arange(len(X_train_full))

accuracies = []

for semilla in SEMILLAS:
    print(f"\n{'=' * 60}\nResNet50 + LSTM — semilla {semilla}\n{'=' * 60}")
    keras.utils.set_random_seed(semilla)

    # Mismo random_state en el split de datos (no es la semilla del modelo)
    # para que todas las corridas usen la misma partición.
    idx_tr, idx_val = train_test_split(
        indices,
        test_size=CONFIG['test_size'],
        random_state=CONFIG['seed'],
        stratify=etiquetas_enteras,
        shuffle=True,
    )
    X_val, y_val = X_train_full[idx_val], y_train_full[idx_val]

    if CONFIG['horizontal_flip']:
        X_tr = np.concatenate([X_train_full[idx_tr], X_train_full_espejo[idx_tr]], axis=0)
        y_tr = np.concatenate([y_train_full[idx_tr], y_train_full[idx_tr]], axis=0)
        idx_mezcla = np.random.permutation(len(X_tr))
        X_tr, y_tr = X_tr[idx_mezcla], y_tr[idx_mezcla]
    else:
        X_tr, y_tr = X_train_full[idx_tr], y_train_full[idx_tr]

    entrada = Input(shape=(CONFIG['sequence_length'], 2048))
    x = TimeDistributed(Dense(FEATURE_DIM_PROYECCION, activation="relu"))(entrada)
    clasificador = crear_lstm_clasificador(
        num_clases=len(CLASES),
        dropout=CONFIG['dropout_lstm'],
        l2_reg=CONFIG['l2_reg'],
    )
    salida = clasificador(x)
    modelo = Model(inputs=entrada, outputs=salida)

    modelo.compile(
        optimizer=Adam(learning_rate=CONFIG['learning_rate'], clipnorm=CONFIG['clipnorm']),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stopping = EarlyStopping(monitor="val_loss", patience=CONFIG['early_stopping_patience'], restore_best_weights=True)

    modelo.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        callbacks=[early_stopping],
        verbose=0,
    )

    y_pred = np.argmax(modelo.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_real, y_pred)
    accuracies.append(acc)
    print(f"Semilla {semilla}: accuracy en test = {acc:.4f}")
    print(classification_report(y_real, y_pred, target_names=CLASES, zero_division=0))

accuracies = np.array(accuracies)
print(f"\n{'=' * 60}\nRESUMEN — ResNet50 + LSTM ({len(SEMILLAS)} semillas)\n{'=' * 60}")
for semilla, acc in zip(SEMILLAS, accuracies):
    print(f"  Semilla {semilla}: {acc:.4f}")
print(f"\nAccuracy promedio: {accuracies.mean():.4f} ± {accuracies.std():.4f}")
print(f"Mínimo: {accuracies.min():.4f}  Máximo: {accuracies.max():.4f}")
print("\nCompará este resultado contra el de 'liviana' en entrenar_multiples_semillas.py")
print("(misma cantidad de semillas, mismo split de datos, mismo LSTM) para una comparación justa.")

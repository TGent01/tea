import numpy as np
import keras
from keras.models import Model
from keras.layers import Input, TimeDistributed, Dense
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from modelo_lstm import crear_lstm_clasificador
from config import CONFIG

keras.utils.set_random_seed(CONFIG['seed'])
print(f"Configuración usada en esta corrida:\n{CONFIG}\n")

FEATURE_DIM_PROYECCION = 64  # mismo tamaño que usa la CNN propia, para comparar en igualdad de condiciones

# --- Cargar las características ya precalculadas por extraer_features_resnet.py ---
X_train_full = np.load("dataset_listo/X_train_resnet_features.npy")         # (n, 40, 2048)
X_train_full_espejo = np.load("dataset_listo/X_train_resnet_features_espejo.npy")
X_test = np.load("dataset_listo/X_test_resnet_features.npy")
y_train_full = np.load("dataset_listo/y_train.npy")
y_test = np.load("dataset_listo/y_test.npy")

with open("dataset_listo/clases.txt", encoding="utf-8") as f:
    CLASES = f.read().splitlines()

print(f"Clases: {CLASES}")
print(f"Train (total): {X_train_full.shape}, Test: {X_test.shape}")

# --- Split estratificado train/validación, usando índices explícitos ---
# (para poder aplicar el espejo SOLO a los índices de entrenamiento, sin
# tocar los de validación -- igual que en entrenar_modelo.py)
etiquetas_enteras = np.argmax(y_train_full, axis=1)
indices = np.arange(len(X_train_full))
idx_tr, idx_val = train_test_split(
    indices,
    test_size=CONFIG['test_size'],
    random_state=CONFIG['seed'],
    stratify=etiquetas_enteras,
    shuffle=True,
)

X_val, y_val = X_train_full[idx_val], y_train_full[idx_val]

# Aumento de datos: características del video original + su espejo horizontal
# (ya precalculadas por extraer_features_resnet.py), SOLO para entrenamiento.
if CONFIG['horizontal_flip']:
    X_tr = np.concatenate([X_train_full[idx_tr], X_train_full_espejo[idx_tr]], axis=0)
    y_tr = np.concatenate([y_train_full[idx_tr], y_train_full[idx_tr]], axis=0)
    idx_mezcla = np.random.permutation(len(X_tr))
    X_tr, y_tr = X_tr[idx_mezcla], y_tr[idx_mezcla]
else:
    X_tr, y_tr = X_train_full[idx_tr], y_train_full[idx_tr]

print(f"Entrenamiento: {X_tr.shape}, Validación: {X_val.shape}")
for i, c in enumerate(CLASES):
    print(f"  {c}: {sum(np.argmax(y_tr, axis=1) == i)} train, "
          f"{sum(np.argmax(y_val, axis=1) == i)} val")

# --- Construir el modelo: proyección (entrenable) + LSTM (sin cambios) ---
entrada = Input(shape=(CONFIG['sequence_length'], 2048), name="features_resnet")
x = TimeDistributed(Dense(FEATURE_DIM_PROYECCION, activation="relu"), name="proyeccion_64")(entrada)

clasificador = crear_lstm_clasificador(
    num_clases=len(CLASES),
    dropout=CONFIG['dropout_lstm'],
    l2_reg=CONFIG['l2_reg'],
)  # mismo LSTM y misma regularización que la CNN propia
salida = clasificador(x)

modelo = Model(inputs=entrada, outputs=salida, name="ResNet_LSTM_TEA")
modelo.compile(
    optimizer=Adam(learning_rate=CONFIG['learning_rate'], clipnorm=CONFIG['clipnorm']),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
modelo.summary()

early_stopping = EarlyStopping(monitor="val_loss", patience=CONFIG['early_stopping_patience'], restore_best_weights=True)

historial = modelo.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=CONFIG['epochs'],
    batch_size=CONFIG['batch_size'],
    shuffle=True,
    callbacks=[early_stopping],
)

y_pred = np.argmax(modelo.predict(X_test, verbose=0), axis=1)
y_real = np.argmax(y_test, axis=1)

print("\n=== Reporte de clasificación (ResNet50 + LSTM) ===")
print(classification_report(y_real, y_pred, target_names=CLASES, zero_division=0))
print("=== Matriz de confusión ===")
print(confusion_matrix(y_real, y_pred))

modelo.save("modelo_resnet_lstm_TEA.keras")
print("\nModelo guardado como modelo_resnet_lstm_TEA.keras")

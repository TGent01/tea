"""Entrena ResNet50 (congelado) + LSTM con un split fijo, sobre características precalculadas.

Requiere haber corrido antes python -m preprocesamiento.extraer_features_resnet.

Uso (desde la raíz del proyecto):
    python -m entrenamiento.entrenar_modelo_resnet
"""
import numpy as np
import keras
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tea.configuracion import CONFIG
from tea.entrenamiento.datos import cargar_clases, cargar_split, ruta_resultado
from tea.modelo.modelo_resnet_lstm import crear_modelo_resnet_lstm

keras.utils.set_random_seed(CONFIG['seed'])
print(f"Configuración usada en esta corrida:\n{CONFIG}\n")

# --- Cargar las características ya precalculadas por extraer_features_resnet.py ---
X_train_full, y_train_full = cargar_split("train", "_resnet_features")          # (n, 40, 2048)
X_train_full_espejo, _ = cargar_split("train", "_resnet_features_espejo")
X_test, y_test = cargar_split("test", "_resnet_features")
CLASES = cargar_clases()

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

# --- Construir el modelo: proyección (entrenable) + LSTM (mismo que la CNN propia) ---
modelo = crear_modelo_resnet_lstm(
    num_clases=len(CLASES),
    feature_dim=X_train_full.shape[-1],
    dropout_lstm=CONFIG['dropout_lstm'],
    l2_reg=CONFIG['l2_reg'],
)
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

ruta_modelo = ruta_resultado("modelo_resnet_lstm_TEA.keras")
modelo.save(ruta_modelo)
print(f"\nModelo guardado como {ruta_modelo}")

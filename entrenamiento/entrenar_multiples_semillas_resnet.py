"""Entrena ResNet50 + LSTM con varias semillas, para comparar contra entrenar_multiples_semillas.py.

Usa el mismo rango de semillas ('semilla_inicio' a 'semilla_fin' de config.py)
y el mismo split train/validación que la CNN-LSTM, pero recorre el rango
completo (sin parar en el umbral) para reportar promedio y desvío.

Uso (desde la raíz del proyecto):
    python -m entrenamiento.entrenar_multiples_semillas_resnet         # rango definido en config.py
    python -m entrenamiento.entrenar_multiples_semillas_resnet 0 10    # semillas 0 a 10
"""
import sys

import numpy as np
import keras
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from tea.configuracion import CONFIG
from tea.entrenamiento.datos import cargar_clases, cargar_split
from tea.modelo.modelo_resnet_lstm import crear_modelo_resnet_lstm

semilla_inicio = CONFIG['semilla_inicio']
semilla_fin = CONFIG['semilla_fin']
if len(sys.argv) == 3:
    semilla_inicio, semilla_fin = int(sys.argv[1]), int(sys.argv[2])
elif len(sys.argv) != 1:
    raise SystemExit(__doc__)
if semilla_fin < semilla_inicio:
    raise SystemExit("La semilla final debe ser mayor o igual a la inicial.")
SEMILLAS = list(range(semilla_inicio, semilla_fin + 1))

# --- Cargar las características ya precalculadas (una sola vez) ---
X_train_full, y_train_full = cargar_split("train", "_resnet_features")
X_train_full_espejo, _ = cargar_split("train", "_resnet_features_espejo")
X_test, y_test = cargar_split("test", "_resnet_features")
CLASES = cargar_clases()

y_real = np.argmax(y_test, axis=1)
etiquetas_enteras = np.argmax(y_train_full, axis=1)

# Mismo split train/validación en todas las semillas (random_state de config.py):
# lo único que cambia entre corridas es la inicialización y el Dropout de la red.
idx_tr, idx_val = train_test_split(
    np.arange(len(X_train_full)),
    test_size=CONFIG['test_size'],
    random_state=CONFIG['seed'],
    stratify=etiquetas_enteras,
    shuffle=True,
)
X_val, y_val = X_train_full[idx_val], y_train_full[idx_val]

accuracies = []

for semilla in SEMILLAS:
    print(f"\n{'=' * 60}\nResNet50 + LSTM — semilla {semilla}\n{'=' * 60}")
    keras.utils.set_random_seed(semilla)

    if CONFIG['horizontal_flip']:
        X_tr = np.concatenate([X_train_full[idx_tr], X_train_full_espejo[idx_tr]], axis=0)
        y_tr = np.concatenate([y_train_full[idx_tr], y_train_full[idx_tr]], axis=0)
        idx_mezcla = np.random.permutation(len(X_tr))
        X_tr, y_tr = X_tr[idx_mezcla], y_tr[idx_mezcla]
    else:
        X_tr, y_tr = X_train_full[idx_tr], y_train_full[idx_tr]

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
print("\nCompará este resultado contra entrenar_multiples_semillas.py con el mismo rango de")
print("semillas (mismo split de datos, mismo LSTM) para una comparación justa.")

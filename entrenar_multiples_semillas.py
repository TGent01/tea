"""Búsqueda de semillas para la CNN-LSTM, usando SOLO la configuración de config.py.

Entrena una semilla por vez, de 'semilla_inicio' a 'semilla_fin' (ambas incluidas),
y se detiene en cuanto una semilla alcanza o supera 'umbral_accuracy' en test.
Guarda el MODELO ENTRENADO de mejor accuracy (no solo la semilla), porque volver a
entrenar con la misma semilla no garantiza el mismo resultado.

Uso:
    python entrenar_multiples_semillas.py            # rango definido en config.py
    python entrenar_multiples_semillas.py 0 10       # semillas 0 a 10, ignora config.py
"""
import json
import sys

import numpy as np
import keras
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from modelo_cnn_lstm import crear_modelo
from config import CONFIG

ARCHIVO_MODELO = "mejor_modelo_semillas.keras"
ARCHIVO_INFO = "mejor_modelo_semillas.json"

semilla_inicio = CONFIG['semilla_inicio']
semilla_fin = CONFIG['semilla_fin']
if len(sys.argv) == 3:
    semilla_inicio, semilla_fin = int(sys.argv[1]), int(sys.argv[2])
elif len(sys.argv) != 1:
    raise SystemExit(__doc__)
if semilla_fin < semilla_inicio:
    raise SystemExit("La semilla final debe ser mayor o igual a la inicial.")
UMBRAL = CONFIG['umbral_accuracy']

print(f"Configuración usada (config.py):\n{CONFIG}\n")
print(f"Semillas {semilla_inicio} a {semilla_fin} | umbral de parada: accuracy >= {UMBRAL}\n")

# --- Cargar el dataset una sola vez ---
X_train_full = np.load("dataset_listo/X_train.npy")
X_test = np.load("dataset_listo/X_test.npy")
y_train_full = np.load("dataset_listo/y_train.npy")
y_test = np.load("dataset_listo/y_test.npy")

with open("dataset_listo/clases.txt", encoding="utf-8") as f:
    CLASES = f.read().splitlines()

y_real = np.argmax(y_test, axis=1)
etiquetas_enteras = np.argmax(y_train_full, axis=1)

# Mismo split train/validación en todas las semillas (random_state de config.py):
# lo único que cambia entre corridas es la inicialización y el Dropout de la red.
X_tr_base, X_val, y_tr_base, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=CONFIG['test_size'],
    random_state=CONFIG['seed'],
    stratify=etiquetas_enteras,
    shuffle=True,
)


def entrenar_semilla(semilla):
    keras.utils.set_random_seed(semilla)

    X_tr, y_tr = X_tr_base, y_tr_base
    if CONFIG['horizontal_flip']:
        X_tr = np.concatenate([X_tr, np.flip(X_tr, axis=3)], axis=0)
        y_tr = np.concatenate([y_tr, y_tr], axis=0)
        idx = np.random.permutation(len(X_tr))
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    modelo = crear_modelo(
        num_clases=len(CLASES),
        usar_bn=CONFIG['usar_batch_norm'],
        dropout_cnn=CONFIG['dropout_cnn'],
        dropout_lstm=CONFIG['dropout_lstm'],
        l2_reg=CONFIG['l2_reg'],
    )
    modelo.compile(
        optimizer=Adam(learning_rate=CONFIG['learning_rate'], clipnorm=CONFIG['clipnorm']),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    modelo.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        callbacks=[EarlyStopping(monitor="val_loss",
                                 patience=CONFIG['early_stopping_patience'],
                                 restore_best_weights=True)],
        verbose=0,
    )
    y_pred = np.argmax(modelo.predict(X_test, verbose=0), axis=1)
    acc_test = accuracy_score(y_real, y_pred)
    acc_val = modelo.evaluate(X_val, y_val, verbose=0)[1]
    return modelo, y_pred, acc_test, acc_val


resultados = []  # (semilla, acc_test, acc_val)
mejor = {"acc": -1.0, "semilla": None, "modelo": None, "y_pred": None}
umbral_alcanzado = False

for semilla in range(semilla_inicio, semilla_fin + 1):
    modelo, y_pred, acc_test, acc_val = entrenar_semilla(semilla)
    resultados.append((semilla, acc_test, acc_val))
    print(f"Semilla {semilla}: test={acc_test:.4f} | val={acc_val:.4f}")

    if acc_test > mejor["acc"]:
        mejor = {"acc": acc_test, "semilla": semilla, "modelo": modelo, "y_pred": y_pred}

    if acc_test >= UMBRAL:
        umbral_alcanzado = True
        print(f"\n>>> Umbral {UMBRAL} alcanzado con la semilla {semilla}. Se detiene la búsqueda.")
        break

# --- Guardar el mejor modelo entrenado ---
mejor["modelo"].save(ARCHIVO_MODELO)
with open(ARCHIVO_INFO, "w", encoding="utf-8") as f:
    json.dump({
        "semilla": mejor["semilla"],
        "accuracy_test": round(float(mejor["acc"]), 4),
        "umbral_alcanzado": umbral_alcanzado,
        "rango_semillas": [semilla_inicio, semilla_fin],
        "config": CONFIG,
    }, f, indent=2, ensure_ascii=False)

# --- Resultado final ---
accs = np.array([r[1] for r in resultados])
print(f"\n{'#' * 70}\n# RESULTADO FINAL\n{'#' * 70}")
print(f"{'Semilla':>8} {'test':>8} {'val':>8}")
for semilla, acc_test, acc_val in resultados:
    marca = "  <-- mejor" if semilla == mejor["semilla"] else ""
    print(f"{semilla:>8} {acc_test:>8.4f} {acc_val:>8.4f}{marca}")

print(f"\nSemillas entrenadas: {len(resultados)} de {semilla_fin - semilla_inicio + 1}")
print(f"Accuracy en test: promedio {accs.mean():.4f} ± {accs.std():.4f} "
      f"(mín {accs.min():.4f}, máx {accs.max():.4f})")
estado = "SÍ" if umbral_alcanzado else "NO (se recorrió todo el rango)"
print(f"Umbral {UMBRAL} alcanzado: {estado}")
print(f"Mejor semilla: {mejor['semilla']} (accuracy en test {mejor['acc']:.4f})")

print("\n=== Reporte de clasificación del mejor modelo ===")
print(classification_report(y_real, mejor["y_pred"], target_names=CLASES, zero_division=0))
print("=== Matriz de confusión del mejor modelo ===")
print(confusion_matrix(y_real, mejor["y_pred"]))
print(f"\nModelo guardado en {ARCHIVO_MODELO} (datos en {ARCHIVO_INFO})")

"""Validación cruzada estratificada (k-fold) de ResNet50 + LSTM, con la configuración de config.py.

Mismo procedimiento, mismos folds (misma semilla y mismas etiquetas) y mismo LSTM que
validacion_cruzada.py, para que la comparación contra la CNN propia sea justa.
Usa las características de ResNet50 ya calculadas por extraer_features_resnet.py,
incluida la versión espejada de TODOS los videos (train y test), porque cualquier
video puede caer en el entrenamiento de algún fold.

Uso (desde la raíz del proyecto):
    python -m entrenamiento.validacion_cruzada_resnet
"""
import numpy as np
import keras
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam

from configuracion import CONFIG
from entrenamiento.cv_comun import cargar_grupos, dividir_validacion, generar_folds, reportar
from entrenamiento.datos import cargar_clases, cargar_split
from modelo.modelo_resnet_lstm import crear_modelo_resnet_lstm

print(f"Configuración usada (config.py):\n{CONFIG}\n")

X = np.concatenate([cargar_split(s, "_resnet_features")[0] for s in ("train", "test")], axis=0)
X_espejo = np.concatenate([cargar_split(s, "_resnet_features_espejo")[0] for s in ("train", "test")], axis=0)
y = np.concatenate([cargar_split(s, "_resnet_features")[1] for s in ("train", "test")], axis=0)
CLASES = cargar_clases()

y_int = np.argmax(y, axis=1)
grupos = cargar_grupos(len(X))
if grupos is not None:
    print(f"Se usan grupos (grupos.npy): {len(set(grupos))} grupos, ninguno se reparte entre train y test.")
print(f"Videos totales: {len(X)} | clases: {CLASES} | "
      f"{CONFIG['kfold_splits']} folds x {CONFIG['kfold_repeticiones']} repetición(es)\n")

resultados = []
y_real_todo, y_pred_todo = [], []

for rep, fold, idx_tr_full, idx_te in generar_folds(y_int, grupos):
    semilla = CONFIG['seed'] + rep * CONFIG['kfold_splits'] + fold
    keras.utils.set_random_seed(semilla)

    # Validación (para EarlyStopping) tomada del entrenamiento del fold
    idx_tr, idx_val = dividir_validacion(idx_tr_full, y_int, grupos, semilla)
    X_tr, y_tr = X[idx_tr], y[idx_tr]
    if CONFIG['horizontal_flip']:
        X_tr = np.concatenate([X_tr, X_espejo[idx_tr]], axis=0)
        y_tr = np.concatenate([y_tr, y_tr], axis=0)
        orden = np.random.permutation(len(X_tr))
        X_tr, y_tr = X_tr[orden], y_tr[orden]

    modelo = crear_modelo_resnet_lstm(
        num_clases=len(CLASES),
        feature_dim=X.shape[-1],
        dropout_lstm=CONFIG['dropout_lstm'],
        l2_reg=CONFIG['l2_reg'],
    )
    modelo.compile(
        optimizer=Adam(learning_rate=CONFIG['learning_rate'], clipnorm=CONFIG['clipnorm']),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    historial = modelo.fit(
        X_tr, y_tr,
        validation_data=(X[idx_val], y[idx_val]),
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        callbacks=[EarlyStopping(monitor="val_loss",
                                 patience=CONFIG['early_stopping_patience'],
                                 restore_best_weights=True)],
        verbose=0,
    )

    y_pred = np.argmax(modelo.predict(X[idx_te], verbose=0), axis=1)
    acc = float(np.mean(y_pred == y_int[idx_te]))
    acc_val = float(modelo.evaluate(X[idx_val], y[idx_val], verbose=0)[1])
    resultados.append({"repeticion": rep, "fold": fold, "accuracy": acc,
                       "val_accuracy": acc_val, "epocas": len(historial.history["loss"])})
    y_real_todo.extend(y_int[idx_te])
    y_pred_todo.extend(y_pred)
    print(f"Rep {rep + 1} | Fold {fold + 1}/{CONFIG['kfold_splits']}: "
          f"test={acc:.4f} (n={len(idx_te)}) | val={acc_val:.4f} | "
          f"épocas={resultados[-1]['epocas']}")

reportar("ResNet50 + LSTM", resultados, y_real_todo, y_pred_todo, CLASES,
         n_videos=len(X), archivo_json="resultados_cv_resnet.json")

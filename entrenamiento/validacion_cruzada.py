"""Validación cruzada estratificada (k-fold) de la CNN-LSTM, con la configuración de config.py.

Con tan pocos videos, un único split train/test (15 videos) da resultados muy
inestables. Acá se juntan TODOS los videos (train + test de la carpeta dataset_dir) y se
reparten en k folds estratificados por clase: cada video se evalúa una vez, con un
modelo que nunca lo vio en entrenamiento. Dentro de cada fold, parte del
entrenamiento se reserva como validación para el EarlyStopping, y el espejo
horizontal se aplica solo al entrenamiento.

Uso (desde la raíz del proyecto):
    python -m entrenamiento.validacion_cruzada
"""
import numpy as np
import keras
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam

from tea.configuracion import CONFIG
from tea.entrenamiento.cv_comun import cargar_grupos, dividir_validacion, generar_folds, reportar
from tea.entrenamiento.datos import cargar_clases, cargar_split
from tea.modelo.modelo_cnn_lstm import crear_modelo

print(f"Configuración usada (config.py):\n{CONFIG}\n")

X_train, y_train = cargar_split("train")
X_test, y_test = cargar_split("test")
X = np.concatenate([X_train, X_test], axis=0)
y = np.concatenate([y_train, y_test], axis=0)
del X_train, X_test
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
        X_tr = np.concatenate([X_tr, np.flip(X_tr, axis=3)], axis=0)
        y_tr = np.concatenate([y_tr, y_tr], axis=0)
        orden = np.random.permutation(len(X_tr))
        X_tr, y_tr = X_tr[orden], y_tr[orden]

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

reportar("CNN-LSTM propia", resultados, y_real_todo, y_pred_todo, CLASES,
         n_videos=len(X), archivo_json="resultados_cv_cnn.json")

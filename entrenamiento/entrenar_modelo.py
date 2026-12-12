"""Entrena la CNN-LSTM con un split fijo train/validación/test y la configuración de config.py.

Uso (desde la raíz del proyecto):
    python -m entrenamiento.entrenar_modelo
"""
import numpy as np
import keras
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tea.configuracion import CONFIG
from tea.entrenamiento.datos import cargar_clases, cargar_split, ruta_resultado
from tea.modelo.modelo_cnn_lstm import crear_modelo

# --- Semilla fija para reproducibilidad ---
# Sin esto, cada corrida inicializa los pesos de la red y aplica Dropout de
# forma distinta, lo que en un dataset tan chico puede producir resultados
# muy distintos entre corridas (incluso con el mismo código). Fijar la
# semilla no elimina la sensibilidad del modelo a la inicialización, pero sí
# hace que una misma corrida sea repetible, para poder comparar cambios de
# forma confiable.
keras.utils.set_random_seed(CONFIG['seed'])

print(f"Configuración usada en esta corrida:\n{CONFIG}\n")

# --- Cargar el dataset ya preparado por preprocesamiento/construir_dataset.py ---
X_train_full, y_train_full = cargar_split("train")
X_test, y_test = cargar_split("test")
CLASES = cargar_clases()

print(f"Clases: {CLASES}")
print(f"Train (total): {X_train_full.shape}, Test: {X_test.shape}")

# --- Split explícito y estratificado de entrenamiento/validación ---
# (en vez de validation_split, que no mezcla los datos antes de partir y
# puede dejar una validación desbalanceada con un dataset tan chico)
etiquetas_enteras = np.argmax(y_train_full, axis=1)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=CONFIG['test_size'],
    random_state=CONFIG['seed'],
    stratify=etiquetas_enteras,
    shuffle=True,
)

print(f"Entrenamiento: {X_tr.shape}, Validación: {X_val.shape}")
for i, c in enumerate(CLASES):
    print(f"  {c}: {sum(np.argmax(y_tr, axis=1) == i)} train, "
          f"{sum(np.argmax(y_val, axis=1) == i)} val")

# --- Aumento de datos: espejo horizontal (solo en entrenamiento) ---
# Se aplica DESPUÉS del split para no filtrar información hacia validación
# (un video y su espejo son casi idénticos; si uno cae en train y el otro en
# validación, la validación deja de ser honesta). Duplica el tamaño efectivo
# del set de entrenamiento, lo cual ayuda a mitigar el sobreajuste observado
# con un dataset tan chico.
if CONFIG['horizontal_flip']:
    X_tr_espejo = np.flip(X_tr, axis=3)  # eje 3 = ancho de la imagen
    X_tr = np.concatenate([X_tr, X_tr_espejo], axis=0)
    y_tr = np.concatenate([y_tr, y_tr], axis=0)

    indices_mezclados = np.random.permutation(len(X_tr))
    X_tr = X_tr[indices_mezclados]
    y_tr = y_tr[indices_mezclados]

print(f"Entrenamiento tras aumento de datos: {X_tr.shape}")

# --- Construir y compilar el modelo ---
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
modelo.summary()

# --- Callbacks ---
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=CONFIG['early_stopping_patience'],
    restore_best_weights=True,
)
checkpoint = ModelCheckpoint(
    ruta_resultado("mejor_modelo_TEA.keras"),
    monitor="val_accuracy",
    save_best_only=True,
)

# --- Entrenamiento ---
historial = modelo.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=CONFIG['epochs'],
    batch_size=CONFIG['batch_size'],
    shuffle=True,
    callbacks=[early_stopping, checkpoint],
)

# --- Diagnóstico: curva de entrenamiento completa, época por época ---
print("\n=== Curva de entrenamiento ===")
print(f"{'Época':>5} {'loss':>8} {'acc':>8} {'val_loss':>10} {'val_acc':>9}")
for i in range(len(historial.history["loss"])):
    print(f"{i+1:>5} "
          f"{historial.history['loss'][i]:>8.4f} "
          f"{historial.history['accuracy'][i]:>8.4f} "
          f"{historial.history['val_loss'][i]:>10.4f} "
          f"{historial.history['val_accuracy'][i]:>9.4f}")

# --- Evaluación sobre el conjunto de prueba ---
y_pred_prob = modelo.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)
y_real = np.argmax(y_test, axis=1)

print("\n=== Reporte de clasificación (precisión, recall, F1-score) ===")
print(classification_report(y_real, y_pred, target_names=CLASES, zero_division=0))

print("=== Matriz de confusión ===")
print(confusion_matrix(y_real, y_pred))

ruta_modelo = ruta_resultado("modelo_final_TEA.keras")
modelo.save(ruta_modelo)
print(f"\nModelo guardado como {ruta_modelo}")

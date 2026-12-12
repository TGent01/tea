"""Utilidades compartidas por validacion_cruzada.py y validacion_cruzada_resnet.py."""
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, train_test_split

from tea.configuracion import CONFIG
from tea.entrenamiento.datos import ruta_resultado


def cargar_grupos(n_videos):
    """Lee grupos.npy (un id de grupo por video, mismo orden que train + test concatenados).

    Existe solo en datasets como UCF101, donde varios clips salen de una misma grabación
    larga y NO deben repartirse entre entrenamiento y test (inflaría el accuracy).
    Devuelve None si el dataset no tiene grupos (caso TEA).
    """
    ruta = os.path.join(CONFIG['dataset_dir'], "grupos.npy")
    if not os.path.exists(ruta):
        return None
    grupos = np.load(ruta)
    if len(grupos) != n_videos:
        raise ValueError(f"{ruta} tiene {len(grupos)} grupos pero hay {n_videos} videos")
    return grupos


def generar_folds(etiquetas_enteras, grupos=None):
    """Genera (repeticion, fold, idx_entrenamiento, idx_test) con k-fold estratificado.

    Con 'grupos', ningún grupo queda repartido entre entrenamiento y test de un mismo fold.
    """
    n_splits = CONFIG['kfold_splits']
    dummy = np.zeros(len(etiquetas_enteras))
    if grupos is None:
        rskf = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=CONFIG['kfold_repeticiones'],
            random_state=CONFIG['seed'],
        )
        for i, (idx_tr, idx_te) in enumerate(rskf.split(dummy, etiquetas_enteras)):
            yield i // n_splits, i % n_splits, idx_tr, idx_te
    else:
        for rep in range(CONFIG['kfold_repeticiones']):
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=CONFIG['seed'] + rep)
            for fold, (idx_tr, idx_te) in enumerate(sgkf.split(dummy, etiquetas_enteras, grupos)):
                yield rep, fold, idx_tr, idx_te


def dividir_validacion(idx_entrenamiento, etiquetas_enteras, grupos, semilla):
    """Separa del entrenamiento de un fold un conjunto de validación (para EarlyStopping).

    Estratificado por clase; si hay grupos, también sin repartir grupos entre ambos conjuntos.
    Devuelve (idx_tr, idx_val).
    """
    if grupos is None:
        return train_test_split(
            idx_entrenamiento,
            test_size=CONFIG['test_size'],
            random_state=semilla,
            stratify=etiquetas_enteras[idx_entrenamiento],
            shuffle=True,
        )
    n = max(2, round(1 / CONFIG['test_size']))
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=semilla)
    rel_tr, rel_val = next(sgkf.split(np.zeros(len(idx_entrenamiento)),
                                      etiquetas_enteras[idx_entrenamiento],
                                      grupos[idx_entrenamiento]))
    return idx_entrenamiento[rel_tr], idx_entrenamiento[rel_val]


def intervalo_wilson(aciertos, n, z=1.96):
    """Intervalo de confianza del 95 % para una proporción (Wilson)."""
    if n == 0:
        return 0.0, 0.0
    p = aciertos / n
    denom = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / denom
    margen = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centro - margen, centro + margen


def reportar(titulo, resultados_folds, y_real_todo, y_pred_todo, clases, n_videos, archivo_json):
    """Imprime y guarda el resumen de la validación cruzada.

    resultados_folds: lista de dicts con 'repeticion', 'fold', 'accuracy', 'val_accuracy', 'epocas'.
    y_real_todo / y_pred_todo: predicciones fuera de muestra (cada video evaluado sin haberlo visto
        en entrenamiento), concatenadas de todos los folds y repeticiones.
    """
    accs = np.array([r['accuracy'] for r in resultados_folds])
    y_real_todo = np.asarray(y_real_todo)
    y_pred_todo = np.asarray(y_pred_todo)

    print(f"\n{'#' * 70}\n# RESULTADO FINAL — {titulo}\n{'#' * 70}")
    print(f"{'Rep':>4} {'Fold':>5} {'test':>8} {'val':>8} {'épocas':>7}")
    for r in resultados_folds:
        print(f"{r['repeticion'] + 1:>4} {r['fold'] + 1:>5} {r['accuracy']:>8.4f} "
              f"{r['val_accuracy']:>8.4f} {r['epocas']:>7}")

    print(f"\nAccuracy por fold: promedio {accs.mean():.4f} ± {accs.std():.4f} "
          f"(mín {accs.min():.4f}, máx {accs.max():.4f})")

    acc_total = accuracy_score(y_real_todo, y_pred_todo)
    reps = CONFIG['kfold_repeticiones']
    # Con repeticiones, los videos se evalúan varias veces; el tamaño efectivo es n_videos.
    aciertos_equiv = acc_total * n_videos
    bajo, alto = intervalo_wilson(aciertos_equiv, n_videos)
    print(f"Accuracy global fuera de muestra ({n_videos} videos"
          f"{f', {reps} repeticiones' if reps > 1 else ''}): {acc_total:.4f} "
          f"| IC 95 % aprox.: [{bajo:.3f}, {alto:.3f}]")
    print(f"Azar con {len(clases)} clases: {1 / len(clases):.4f}")

    print("\n=== Reporte de clasificación (todas las predicciones fuera de muestra) ===")
    print(classification_report(y_real_todo, y_pred_todo, target_names=clases, zero_division=0))
    print("=== Matriz de confusión (filas = real, columnas = predicho) ===")
    matriz = confusion_matrix(y_real_todo, y_pred_todo)
    print(matriz)

    nombre_dataset = os.path.basename(os.path.normpath(CONFIG['dataset_dir']))
    if nombre_dataset != "dataset_listo":  # no pisar los resultados de TEA con los de otro dataset
        archivo_json = archivo_json.replace(".json", f"_{nombre_dataset}.json")
    archivo_json = ruta_resultado(archivo_json)

    with open(archivo_json, "w", encoding="utf-8") as f:
        json.dump({
            "modelo": titulo,
            "kfold_splits": CONFIG['kfold_splits'],
            "kfold_repeticiones": reps,
            "accuracy_por_fold": [round(float(a), 4) for a in accs],
            "accuracy_promedio": round(float(accs.mean()), 4),
            "accuracy_desvio": round(float(accs.std()), 4),
            "accuracy_global": round(float(acc_total), 4),
            "ic95_wilson": [round(float(bajo), 4), round(float(alto), 4)],
            "matriz_confusion": matriz.tolist(),
            "clases": list(clases),
            "config": CONFIG,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResultados guardados en {archivo_json}")

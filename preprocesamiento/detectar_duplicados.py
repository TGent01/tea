"""Busca videos muy parecidos entre sí (mismo niño / misma escena / mismo video de origen).

Si dos clips salen del mismo video original, el modelo puede "reconocer la escena"
en vez de la conducta, y si uno cae en entrenamiento y el otro en prueba el
accuracy queda inflado. Este script:

  1. Resume cada video con el promedio de sus características de ResNet50
     (X_*_resnet_features.npy) y compara todos los pares (similitud coseno).
  2. Muestra los pares más parecidos con el nombre de cada video y guarda
     resultados/pares_similares.png con fotogramas de ambos para revisarlos a ojo.
  3. Con --umbral U --guardar-grupos, agrupa los videos con similitud >= U y
     guarda grupos.npy en dataset_dir. validacion_cruzada(.py/_resnet.py) lo usa
     automáticamente: ningún grupo queda repartido entre entrenamiento y prueba.

Uso (desde la raíz del proyecto, después de extraer_features_resnet):
    python -m preprocesamiento.detectar_duplicados                 # revisar
    python -m preprocesamiento.detectar_duplicados --umbral 0.95 --guardar-grupos
    python -m preprocesamiento.detectar_duplicados --borrar-grupos  # volver a sin grupos
"""
import argparse
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from configuracion import CONFIG
from preprocesamiento.recorrido import listar_clases

DATASET_DIR = CONFIG['dataset_dir']
FRAMES_DIR = CONFIG['frames_dir']
SEQ = CONFIG['sequence_length']
TAM = CONFIG['image_size']


def cargar(nombre):
    ruta = os.path.join(DATASET_DIR, nombre)
    if not os.path.exists(ruta):
        raise SystemExit(f"Falta {ruta}. Correr antes construir_dataset y extraer_features_resnet.")
    return np.load(ruta)


def secuencia_valida(carpeta):
    """Misma regla que construir_dataset: SEQ frames legibles de TAM x TAM."""
    archivos = sorted(a for a in os.listdir(carpeta) if a.lower().endswith(".jpg"))
    if len(archivos) != SEQ:
        return False
    for a in archivos:
        img = cv2.imread(os.path.join(carpeta, a))
        if img is None or img.shape[:2] != (TAM, TAM):
            return False
    return True


def nombres_en_orden(y_train, y_test, X_train, X_test):
    """Reconstruye el nombre de cada video en el orden de train + test.

    construir_dataset no guarda los nombres, pero el reparto train/test depende
    solo de las etiquetas y de la semilla, así que se puede reproducir.
    Devuelve None si no coincide (frames cambiados desde que se armó el dataset).
    """
    if not os.path.isdir(FRAMES_DIR):
        return None
    clases = listar_clases(FRAMES_DIR)
    nombres, etiquetas = [], []
    for i, clase in enumerate(clases):
        ruta_clase = os.path.join(FRAMES_DIR, clase)
        for video in sorted(os.listdir(ruta_clase)):
            carpeta = os.path.join(ruta_clase, video)
            if os.path.isdir(carpeta) and secuencia_valida(carpeta):
                nombres.append(f"{clase}/{video}")
                etiquetas.append(i)
    etiquetas = np.array(etiquetas)
    if len(nombres) != len(y_train) + len(y_test):
        return None

    idx_tr, idx_te = train_test_split(np.arange(len(nombres)), test_size=CONFIG['test_split'],
                                      random_state=CONFIG['seed'], stratify=etiquetas, shuffle=True)
    if not (np.array_equal(etiquetas[idx_tr], y_train) and np.array_equal(etiquetas[idx_te], y_test)):
        return None

    # Control extra: el primer video de cada split tiene que ser el mismo que en los .npy
    for idx, X in ((idx_tr, X_train), (idx_te, X_test)):
        carpeta = os.path.join(FRAMES_DIR, nombres[idx[0]])
        img = cv2.imread(os.path.join(carpeta, sorted(os.listdir(carpeta))[0]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if not np.allclose(img, X[0][0], atol=1e-4):
            return None
    return [nombres[i] for i in np.concatenate([idx_tr, idx_te])]


def guardar_mosaico(pares, X, nombres, sim, ruta, n_frames=4):
    """Una fila por par: n_frames del video A | n_frames del video B."""
    escala, sep = 2, 8
    t = TAM * escala
    pos = np.linspace(0, SEQ - 1, n_frames).astype(int)
    filas = []
    for a, b in pares:
        imgs = []
        for v in (a, b):
            tira = np.concatenate([cv2.resize((X[v][p] * 255).astype(np.uint8), (t, t),
                                              interpolation=cv2.INTER_NEAREST) for p in pos], axis=1)
            imgs.append(tira)
        fila = np.concatenate([imgs[0], np.full((t, sep * 3, 3), 255, np.uint8), imgs[1]], axis=1)
        cabecera = np.full((22, fila.shape[1], 3), 255, np.uint8)
        texto = f"{sim[a, b]:.3f}   {nombres[a]}   |   {nombres[b]}"
        cv2.putText(cabecera, texto, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        filas += [cabecera, fila, np.full((sep, fila.shape[1], 3), 255, np.uint8)]
    mosaico = cv2.cvtColor(np.concatenate(filas, axis=0), cv2.COLOR_RGB2BGR)
    cv2.imwrite(ruta, mosaico)


def agrupar(n, pares):
    """Componentes conexas: si A~B y B~C, A, B y C quedan en el mismo grupo."""
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for a, b in pares:
        padre[raiz(a)] = raiz(b)
    raices = [raiz(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(raices))}
    return np.array([ids[r] for r in raices], dtype=np.int32)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--top', type=int, default=30, help='cuántos pares mostrar (default 30)')
    p.add_argument('--umbral', type=float, help='similitud a partir de la cual dos videos van al mismo grupo')
    p.add_argument('--guardar-grupos', action='store_true', help='guardar grupos.npy con --umbral')
    p.add_argument('--borrar-grupos', action='store_true', help='borrar grupos.npy y salir')
    args = p.parse_args()

    ruta_grupos = os.path.join(DATASET_DIR, "grupos.npy")
    if args.borrar_grupos:
        if os.path.exists(ruta_grupos):
            os.remove(ruta_grupos)
            print(f"Borrado {ruta_grupos}: la validación cruzada vuelve a ser por video.")
        else:
            print("No había grupos.npy.")
        return
    if args.guardar_grupos and args.umbral is None:
        raise SystemExit("--guardar-grupos necesita --umbral (por ejemplo --umbral 0.95).")

    F = np.concatenate([cargar("X_train_resnet_features.npy"), cargar("X_test_resnet_features.npy")])
    X_train, X_test = cargar("X_train.npy"), cargar("X_test.npy")
    y_train, y_test = np.argmax(cargar("y_train.npy"), 1), np.argmax(cargar("y_test.npy"), 1)
    X = np.concatenate([X_train, X_test])
    y = np.concatenate([y_train, y_test])
    with open(os.path.join(DATASET_DIR, "clases.txt"), encoding="utf-8") as f:
        clases = f.read().splitlines()

    nombres = nombres_en_orden(y_train, y_test, X_train, X_test)
    if nombres is None:
        print(f"AVISO: no pude asociar cada video con su nombre (¿cambió '{FRAMES_DIR}' "
              "desde que se corrió construir_dataset?). Se muestran índices.\n")
        nombres = [f"{clases[c]}/#{i}" for i, c in enumerate(y)]

    emb = F.mean(axis=1)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    sim = emb @ emb.T
    iu = np.triu_indices(len(emb), k=1)
    orden = np.argsort(-sim[iu])
    pares = [(iu[0][k], iu[1][k]) for k in orden]

    print(f"{len(emb)} videos, {len(pares)} pares comparados.\n")
    print("Pares por encima de cada similitud:")
    for u in (0.99, 0.98, 0.95, 0.90):
        n = int((sim[iu] >= u).sum())
        print(f"  >= {u:.2f}: {n} pares")

    print(f"\nLos {args.top} pares más parecidos:")
    print(f"{'sim':>6}  {'misma clase':>11}  video A  |  video B")
    for a, b in pares[:args.top]:
        misma = "sí" if y[a] == y[b] else "NO"
        print(f"{sim[a, b]:6.3f}  {misma:>11}  {nombres[a]}  |  {nombres[b]}")

    os.makedirs(CONFIG['resultados_dir'], exist_ok=True)
    ruta_img = os.path.join(CONFIG['resultados_dir'], "pares_similares.png")
    guardar_mosaico(pares[:args.top], X, nombres, sim, ruta_img)
    print(f"\nFotogramas de esos pares en {ruta_img} (revisalos para elegir el umbral).")

    if args.umbral is not None:
        unidos = [(a, b) for a, b in pares if sim[a, b] >= args.umbral]
        grupos = agrupar(len(emb), unidos)
        tamanos = np.bincount(grupos)
        print(f"\nCon umbral {args.umbral}: {len(unidos)} pares unidos -> {len(tamanos)} grupos "
              f"({(tamanos > 1).sum()} con más de un video).")
        for g in np.where(tamanos > 1)[0]:
            miembros = np.where(grupos == g)[0]
            print(f"  grupo {g} ({len(miembros)} videos): " + ", ".join(nombres[i] for i in miembros))
        if args.guardar_grupos:
            np.save(ruta_grupos, grupos)
            print(f"\nGuardado {ruta_grupos}. Ahora volvé a correr la validación cruzada.")
        else:
            print("\n(No se guardó nada: agregá --guardar-grupos para usar estos grupos.)")


if __name__ == "__main__":
    main()
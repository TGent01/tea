"""Busca videos muy parecidos entre sí (mismo niño / misma escena / mismo video de origen).

Si dos clips salen del mismo video original y uno cae en entrenamiento y el otro
en prueba, el accuracy queda inflado. Este script (versión liviana, sin imágenes):

  1. Resume cada video con el promedio de sus características de ResNet50
     (X_*_resnet_features.npy) y compara todos los pares (similitud coseno).
  2. Lista los pares más parecidos con el nombre de cada video.
  3. --proponer-origen U: escribe <input_dir>/origen_videos.csv con un origen
     propuesto por clip (clips con similitud >= U juntos) y lo imprime por clase.
     Se revisa (abriendo los videos en Drive), se corrige la columna 'origen' y:
  4. --desde-csv: guarda grupos.npy en dataset_dir. validacion_cruzada(.py/_resnet.py)
     lo usa automáticamente: ningún grupo queda repartido entre entrenamiento y prueba.

Uso (desde la raíz del proyecto, después de extraer_features_resnet):
    python -m preprocesamiento.detectar_duplicados                      # ver pares
    python -m preprocesamiento.detectar_duplicados --proponer-origen 0.90
    python -m preprocesamiento.detectar_duplicados --desde-csv
    python -m preprocesamiento.detectar_duplicados --desde-nombres     # tras renombrar_por_origen
    python -m preprocesamiento.detectar_duplicados --borrar-grupos       # volver a sin grupos
"""
import argparse
import csv
import os
import re

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from configuracion import CONFIG
from preprocesamiento.recorrido import listar_clases

DATASET_DIR = CONFIG['dataset_dir']
FRAMES_DIR = CONFIG['frames_dir']
SEQ = CONFIG['sequence_length']
RUTA_CSV = os.path.join(CONFIG['input_dir'], "origen_videos.csv")
RUTA_GRUPOS = os.path.join(DATASET_DIR, "grupos.npy")


def ruta_dataset(nombre):
    ruta = os.path.join(DATASET_DIR, nombre)
    if not os.path.exists(ruta):
        raise SystemExit(f"Falta {ruta}. Correr antes construir_dataset y extraer_features_resnet.")
    return ruta


def nombres_en_orden(y_train, y_test):
    """Reconstruye el nombre de cada video en el orden de train + test.

    construir_dataset no guarda los nombres, pero el reparto train/test depende solo
    de las etiquetas y de la semilla, así que se puede reproducir. Para no leer miles
    de fotogramas desde Drive, solo cuenta los .jpg de cada carpeta y compara un único
    fotograma por split. Devuelve None si no coincide.
    """
    if not os.path.isdir(FRAMES_DIR):
        return None
    clases = listar_clases(FRAMES_DIR)
    nombres, etiquetas = [], []
    for i, clase in enumerate(clases):
        ruta_clase = os.path.join(FRAMES_DIR, clase)
        for video in sorted(os.listdir(ruta_clase)):
            carpeta = os.path.join(ruta_clase, video)
            if not os.path.isdir(carpeta):
                continue
            n_jpg = sum(a.lower().endswith(".jpg") for a in os.listdir(carpeta))
            if n_jpg == SEQ:  # misma regla que construir_dataset (los demás se descartan)
                nombres.append(f"{clase}/{video}")
                etiquetas.append(i)
    etiquetas = np.array(etiquetas)
    if len(nombres) != len(y_train) + len(y_test):
        return None

    idx_tr, idx_te = train_test_split(np.arange(len(nombres)), test_size=CONFIG['test_split'],
                                      random_state=CONFIG['seed'], stratify=etiquetas, shuffle=True)
    if not (np.array_equal(etiquetas[idx_tr], y_train) and np.array_equal(etiquetas[idx_te], y_test)):
        return None

    # Control: el primer fotograma del primer video de cada split coincide con el .npy
    # (mmap_mode lee solo ese pedacito del archivo, no el array entero).
    for idx, split in ((idx_tr, "train"), (idx_te, "test")):
        X = np.load(ruta_dataset(f"X_{split}.npy"), mmap_mode="r")
        carpeta = os.path.join(FRAMES_DIR, nombres[idx[0]])
        primero = sorted(a for a in os.listdir(carpeta) if a.lower().endswith(".jpg"))[0]
        img = cv2.imread(os.path.join(carpeta, primero))
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if img.shape != X[0][0].shape or not np.allclose(img, X[0][0], atol=1e-4):
            return None
    return [nombres[i] for i in np.concatenate([idx_tr, idx_te])]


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


def proponer_origen(grupos, nombres):
    """Escribe el CSV con un origen propuesto por clip y lo imprime agrupado."""
    orden = sorted(range(len(nombres)), key=lambda i: nombres[i])
    codigo, siguiente = {}, 1
    for i in orden:  # códigos O001, O002... en orden de nombre
        if grupos[i] not in codigo:
            codigo[grupos[i]] = f"O{siguiente:03d}"
            siguiente += 1
    origen = [codigo[g] for g in grupos]

    with open(RUTA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "origen"])
        for i in orden:
            w.writerow([nombres[i], origen[i]])

    miembros = {}
    for i in orden:
        miembros.setdefault(origen[i], []).append(nombres[i])
    varios = {o: m for o, m in miembros.items() if len(m) > 1}
    solos = [m[0] for o, m in miembros.items() if len(m) == 1]

    print(f"\nOrígenes propuestos con más de un clip ({len(varios)}):")
    for o, m in sorted(varios.items()):
        print(f"  {o} ({len(m)}): " + ", ".join(m))
    print(f"\nClips sin pareja ({len(solos)}): " + ", ".join(solos))

    print(f"\nPropuesta guardada en {RUTA_CSV}")
    print("Revisá cada grupo abriendo los videos en Drive y corregí la columna 'origen'")
    print("(mismo niño en la misma grabación = mismo código). Después corré --desde-csv.")


def grupos_desde_csv(nombres):
    if not os.path.exists(RUTA_CSV):
        raise SystemExit(f"No existe {RUTA_CSV}. Correr antes --proponer-origen.")
    with open(RUTA_CSV, encoding="utf-8-sig", newline="") as f:
        muestra = f.read(2048)
        f.seek(0)
        delim = ";" if muestra.count(";") > muestra.count(",") else ","  # Excel en español usa ';'
        filas = list(csv.DictReader(f, delimiter=delim))
    mapa = {r["video"].strip(): r["origen"].strip() for r in filas if r.get("video")}
    faltan = [n for n in nombres if not mapa.get(n)]
    if faltan:
        raise SystemExit(f"Faltan {len(faltan)} videos (o su origen) en el CSV, por ejemplo: {faltan[:5]}")
    ids = {o: k for k, o in enumerate(dict.fromkeys(mapa[n] for n in nombres))}
    return np.array([ids[mapa[n]] for n in nombres], dtype=np.int32)


def grupos_desde_nombres(nombres):
    """Grupo = el gNN del nombre (v_Clase_gNN_cMM). Es global: g07 en dos clases es el mismo origen."""
    grupos, sin_g = [], []
    for n in nombres:
        m = re.search(r"_g(\d+)_c\d+$", n)
        if m is None:
            sin_g.append(n)
        else:
            grupos.append(int(m.group(1)))
    if sin_g:
        raise SystemExit(f"{len(sin_g)} videos no tienen el formato v_Clase_gNN_cMM, por ejemplo: {sin_g[:5]}")
    ids = {g: k for k, g in enumerate(dict.fromkeys(grupos))}
    return np.array([ids[g] for g in grupos], dtype=np.int32)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--top', type=int, default=30, help='cuántos pares mostrar (default 30)')
    p.add_argument('--desde-nombres', action='store_true',
                   help='guardar grupos.npy leyendo el grupo del nombre (v_Clase_gNN_cMM)')
    p.add_argument('--proponer-origen', type=float, metavar='U',
                   help='proponer el video de origen de cada clip (similitud >= U) en origen_videos.csv')
    p.add_argument('--desde-csv', action='store_true',
                   help='guardar grupos.npy a partir de origen_videos.csv (ya corregido)')
    p.add_argument('--borrar-grupos', action='store_true', help='borrar grupos.npy y salir')
    args = p.parse_args()

    if args.borrar_grupos:
        if os.path.exists(RUTA_GRUPOS):
            os.remove(RUTA_GRUPOS)
            print(f"Borrado {RUTA_GRUPOS}: la validación cruzada vuelve a ser por video.")
        else:
            print("No había grupos.npy.")
        return

    y_train = np.argmax(np.load(ruta_dataset("y_train.npy")), 1)
    y_test = np.argmax(np.load(ruta_dataset("y_test.npy")), 1)
    y = np.concatenate([y_train, y_test])
    with open(ruta_dataset("clases.txt"), encoding="utf-8") as f:
        clases = f.read().splitlines()

    print("Asociando cada video con su nombre...")
    nombres = nombres_en_orden(y_train, y_test)
    if nombres is None:
        if args.proponer_origen is not None or args.desde_csv or args.desde_nombres:
            raise SystemExit(f"No pude asociar los videos con sus nombres (¿cambió '{FRAMES_DIR}' desde "
                             "construir_dataset?). Volvé a correr construir_dataset y extraer_features_resnet.")
        print("AVISO: no pude asociar cada video con su nombre; se muestran índices.\n")
        nombres = [f"{clases[c]}/#{i}" for i, c in enumerate(y)]

    if args.desde_csv or args.desde_nombres:
        grupos = grupos_desde_nombres(nombres) if args.desde_nombres else grupos_desde_csv(nombres)
        tamanos = np.bincount(grupos)
        np.save(RUTA_GRUPOS, grupos)
        print(f"{len(tamanos)} orígenes ({(tamanos > 1).sum()} con más de un clip, "
              f"el más grande con {tamanos.max()} clips).")
        print(f"Guardado {RUTA_GRUPOS}. Ahora volvé a correr la validación cruzada.")
        return

    print("Comparando videos...")
    F = np.concatenate([np.load(ruta_dataset("X_train_resnet_features.npy")),
                        np.load(ruta_dataset("X_test_resnet_features.npy"))])
    emb = F.mean(axis=1)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    sim = emb @ emb.T
    iu = np.triu_indices(len(emb), k=1)
    orden = np.argsort(-sim[iu])
    pares = [(iu[0][k], iu[1][k]) for k in orden]

    print(f"\n{len(emb)} videos, {len(pares)} pares comparados.")
    print("Pares por encima de cada similitud:")
    for u in (0.99, 0.98, 0.95, 0.90):
        print(f"  >= {u:.2f}: {int((sim[iu] >= u).sum())} pares")

    if args.proponer_origen is not None:
        unidos = [(a, b) for a, b in pares if sim[a, b] >= args.proponer_origen]
        proponer_origen(agrupar(len(emb), unidos), nombres)
        return

    print(f"\nLos {args.top} pares más parecidos:")
    print(f"{'sim':>6}  {'misma clase':>11}  video A  |  video B")
    for a, b in pares[:args.top]:
        misma = "sí" if y[a] == y[b] else "NO"
        print(f"{sim[a, b]:6.3f}  {misma:>11}  {nombres[a]}  |  {nombres[b]}")


if __name__ == "__main__":
    main()
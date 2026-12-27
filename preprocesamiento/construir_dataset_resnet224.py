"""Construye un dataset de características ResNet50 a 224 x 224 directamente desde los videos.

Es la alternativa a extraer_frame -> construir_dataset -> extraer_features_resnet para el
modelo ResNet50 + LSTM. Aquel camino reduce cada fotograma a 64 x 64 y ResNet lo recibe
ampliado a 224 x 224; acá cada fotograma se arma a 224 x 224 desde el video original,
así ResNet recibe toda la resolución. No hace falta correr extraer_frame ni construir_dataset.

Para cada video de <input_dir>/<clase>/ (clases de config.py):
    40 fotogramas equiespaciados -> YOLO (opcional) -> CLAHE (si usar_clahe) -> 224 x 224
    -> ResNet50 congelado (original y espejo horizontal) -> (40, 2048) cada uno.

Orden, reparto train/test y grupos: se calculan igual que construir_dataset (mismo
orden alfabético, misma semilla, mismo test_split), y el grupo de cada clip sale de su
nombre (v_<Clase>_gNNN_cMM). Si 'dataset_dir' ya tiene un dataset de esos mismos videos,
se verifica que las etiquetas y los grupos coincidan y se reutiliza su grupos.npy, así
la validación cruzada usa exactamente los mismos folds y se puede comparar fold a fold.

Escribe en 'dataset_resnet224_dir' (config.py):
    X_{train,test}_resnet_features.npy, X_{train,test}_resnet_features_espejo.npy,
    y_train.npy, y_test.npy, clases.txt, grupos.npy, nombres.txt
y un archivo por video en <dataset_resnet224_dir>/cache/ para retomar si Colab se corta.

Uso (desde la raíz del proyecto). Los parámetros se leen de config.py; los argumentos
opcionales los reemplazan para una corrida puntual:
    python -m preprocesamiento.construir_dataset_resnet224
    python -m preprocesamiento.construir_dataset_resnet224 --yolo --yolo-margen 0.6 \\
        --salida ../dataset_resnet224_yolo
    # revisar los recortes (una tira de 8 fotogramas por video):
    python -m preprocesamiento.construir_dataset_resnet224 --muestras muestras_recorte

Después, para entrenar:
    DATASET_DIR=<dataset_resnet224_dir>  python -m entrenamiento.validacion_cruzada_resnet
"""
import argparse
import json
import os
import re
import shutil
import sys

import cv2
import numpy as np
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from configuracion import CONFIG
from preprocesamiento.extraer_frame import leer_frames
from preprocesamiento.preprocesamiento import CentradorYOLO, aplicar_clahe
from preprocesamiento.recorrido import listar_clases, listar_videos

TAM = 224                       # entrada nativa de ResNet50
SEQ = CONFIG['sequence_length']
PATRON_GRUPO = re.compile(r"_g(\d+)_c\d+$")


# ---------------------------------------------------------------------------
# Orden de los videos, etiquetas y grupos
# ---------------------------------------------------------------------------
def listar_dataset():
    """Lista (nombre 'Clase/stem', ruta, etiqueta) en el mismo orden que construir_dataset."""
    clases = listar_clases(CONFIG['input_dir'])
    items = []
    for idx, clase in enumerate(clases):
        carpeta = os.path.join(CONFIG['input_dir'], clase)
        videos = sorted(listar_videos(carpeta), key=lambda a: os.path.splitext(a)[0])
        for archivo in videos:
            stem = os.path.splitext(archivo)[0]
            items.append((f"{clase}/{stem}", os.path.join(carpeta, archivo), idx))
    return clases, items


def grupos_desde_nombres(nombres):
    """Un id de grupo por clip a partir de gNNN (número global de grabación de origen)."""
    codigos = []
    for n in nombres:
        m = PATRON_GRUPO.search(n)
        if m is None:
            return None
        codigos.append(int(m.group(1)))
    ids = {c: k for k, c in enumerate(dict.fromkeys(codigos))}
    return np.array([ids[c] for c in codigos], dtype=np.int32)


def misma_particion(a, b):
    """True si dos arreglos de grupos agrupan los clips igual (aunque los números difieran)."""
    if len(a) != len(b):
        return False
    pares = set(zip(a.tolist(), b.tolist()))
    return len(pares) == len(set(a.tolist())) == len(set(b.tolist()))


def comparar_con_base(y_train, y_test, grupos):
    """Si dataset_dir tiene un dataset de estos videos, lo verifica y devuelve su grupos.npy.

    Devuelve (grupos_a_usar, mensaje). Termina con error si el dataset base existe pero
    no coincide (otro orden u otros videos), para no comparar contra folds distintos.
    """
    base = CONFIG['dataset_dir']
    ruta_ytr, ruta_yte = os.path.join(base, "y_train.npy"), os.path.join(base, "y_test.npy")
    if not (os.path.exists(ruta_ytr) and os.path.exists(ruta_yte)):
        return grupos, f"sin dataset base en {base}: grupos calculados desde los nombres"

    b_tr = np.argmax(np.load(ruta_ytr), axis=1)
    b_te = np.argmax(np.load(ruta_yte), axis=1)
    if not (np.array_equal(b_tr, np.argmax(y_train, 1)) and np.array_equal(b_te, np.argmax(y_test, 1))):
        sys.exit(f"Las etiquetas no coinciden con el dataset base de {base} (¿cambiaron los videos "
                 f"desde la última vez que se corrió construir_dataset?). Si es a propósito, apuntá "
                 f"DATASET_DIR a una carpeta vacía y se usarán los grupos calculados desde los nombres.")

    ruta_g = os.path.join(base, "grupos.npy")
    if not os.path.exists(ruta_g):
        return grupos, f"etiquetas iguales a {base}, que no tiene grupos.npy: grupos desde los nombres"
    g_base = np.load(ruta_g)
    if grupos is not None and not misma_particion(grupos, g_base):
        sys.exit(f"Los grupos calculados desde los nombres no coinciden con {ruta_g}.")
    return g_base, f"etiquetas y grupos verificados contra {base}: se reutiliza su grupos.npy"


# ---------------------------------------------------------------------------
# Fotogramas y características
# ---------------------------------------------------------------------------
def preparar_fotogramas(frames_bgr, centrador):
    """YOLO (opcional) -> CLAHE (si está activado) -> 224 x 224 RGB uint8.

    Mismo orden que preprocesar_secuencia; solo cambia el tamaño final.
    """
    detectados = None
    if centrador is not None:
        frames_bgr, detectados = centrador.centrar_secuencia(frames_bgr)
    salida = []
    for f in frames_bgr:
        if CONFIG['usar_clahe']:
            f = aplicar_clahe(f)
        f = cv2.resize(f, (TAM, TAM), interpolation=cv2.INTER_AREA)
        salida.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return np.stack(salida), detectados


def crear_resnet():
    from keras.applications import ResNet50
    resnet = ResNet50(include_top=False, weights="imagenet", pooling="avg",
                      input_shape=(TAM, TAM, 3))
    resnet.trainable = False
    return resnet


def caracteristicas(resnet, fotogramas_rgb):
    """(SEQ, 224, 224, 3) uint8 -> (original, espejo), cada uno (SEQ, 2048) float32."""
    from keras.applications.resnet50 import preprocess_input
    espejo = fotogramas_rgb[:, :, ::-1, :]          # espejo horizontal (eje del ancho)
    lote = preprocess_input(np.concatenate([fotogramas_rgb, espejo]).astype(np.float32))
    f = resnet.predict(lote, batch_size=SEQ, verbose=0)
    return f[:SEQ].astype(np.float32), f[SEQ:].astype(np.float32)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--salida", default=CONFIG['dataset_dir'],
                   help="carpeta de salida (por defecto 'dataset_dir' de config.py)")
    p.add_argument("--yolo", action=argparse.BooleanOptionalAction,
                   default=CONFIG['usar_yolo'],
                   help="recortar a la persona con YOLO (--no-yolo para desactivarlo)")
    p.add_argument("--yolo-modo", choices=CentradorYOLO.MODOS, default=CONFIG['yolo_modo'])
    p.add_argument("--yolo-margen", type=float, default=CONFIG['yolo_margen'],
                   help="margen alrededor de la caja (0.3 = 30 %%); subirlo si corta las manos")
    p.add_argument("--yolo-modelo", default=CONFIG['yolo_modelo'],
                   help="modelo YOLO; uno de pose (ej. yolov8n-pose.pt) amplía la caja a las manos")
    p.add_argument("--yolo-rellenar", action=argparse.BooleanOptionalAction,
                   default=CONFIG.get('yolo_rellenar', True),
                   help="completar con negro si el recorte no entra en el video (en vez de cortar)")
    p.add_argument("--muestras", metavar="CARPETA",
                   help="guardar en CARPETA una tira de 8 fotogramas 224x224 por video, para "
                        "revisar que el recorte no corte las manos")
    args = p.parse_args()

    salida = os.path.abspath(args.salida)
    
    cache = os.path.join(salida, "cache")
    os.makedirs(cache, exist_ok=True)

    # La caché solo sirve si se armó con el mismo preprocesamiento
    firma = {"tam": TAM, "seq": SEQ, "clahe": CONFIG['usar_clahe'],
             "clahe_clip_limit": CONFIG['clahe_clip_limit'], "clahe_tile_grid": CONFIG['clahe_tile_grid'],
             "yolo": args.yolo, "yolo_modo": args.yolo_modo if args.yolo else None,
             "yolo_margen": args.yolo_margen if args.yolo else None,
             "yolo_modelo": args.yolo_modelo if args.yolo else None,
             "yolo_conf": CONFIG['yolo_conf'] if args.yolo else None,
             "yolo_rellenar": args.yolo_rellenar if args.yolo else None,
             "yolo_kp_conf": CONFIG.get('yolo_kp_conf', 0.3) if args.yolo else None}
    ruta_firma = os.path.join(cache, "firma.json")
    if os.path.exists(ruta_firma):
        with open(ruta_firma, encoding="utf-8") as fh:
            anterior = json.load(fh)
        if anterior != firma:
            sys.exit(f"La caché de {cache} se armó con otro preprocesamiento:\n  antes: {anterior}\n"
                     f"  ahora: {firma}\nUsá otra --salida o borrá esa carpeta cache/.")
    else:
        with open(ruta_firma, "w", encoding="utf-8") as fh:
            json.dump(firma, fh, indent=2)

    yolo_txt = (f"sí ({args.yolo_modelo}, {args.yolo_modo}, margen {args.yolo_margen}, "
                f"rellenar={args.yolo_rellenar})" if args.yolo else "no")
    print(f"Videos: {CONFIG['input_dir']}\nSalida: {salida}\n"
          f"Fotogramas: {SEQ} de {TAM}x{TAM} | CLAHE={CONFIG['usar_clahe']} | YOLO={yolo_txt}")

    # --- Orden, reparto y grupos (igual que construir_dataset) ---
    clases, items = listar_dataset()
    nombres = [n for n, _, _ in items]
    etiquetas = np.array([e for _, _, e in items])
    for i, c in enumerate(clases):
        print(f"  {c}: {(etiquetas == i).sum()} videos")
    idx_tr, idx_te = train_test_split(np.arange(len(items)), test_size=CONFIG['test_split'],
                                      random_state=CONFIG['seed'], stratify=etiquetas, shuffle=True)
    orden = np.concatenate([idx_tr, idx_te])          # mismo orden que train + test concatenados
    y_onehot = to_categorical(etiquetas, num_classes=len(clases))
    y_train, y_test = y_onehot[idx_tr], y_onehot[idx_te]

    grupos = grupos_desde_nombres([nombres[i] for i in orden])
    grupos, mensaje = comparar_con_base(y_train, y_test, grupos)
    print(f"\nOrden: {len(orden)} videos ({len(idx_tr)} train + {len(idx_te)} test) | {mensaje}")
    if grupos is None:
        print("AVISO: no hay grupos (nombres sin gNNN_cMM): la validación cruzada será por video.")
    else:
        print(f"Grupos: {len(set(grupos.tolist()))}\n")

    # --- Características, un video por vez (con caché para retomar) ---
    centrador = (CentradorYOLO(modelo=args.yolo_modelo, modo=args.yolo_modo, margen=args.yolo_margen,
                               rellenar=args.yolo_rellenar) if args.yolo else None)
    if args.muestras:
        os.makedirs(args.muestras, exist_ok=True)
    resnet = None
    sin_deteccion, pocas = [], []
    en_cache = 0
    for k, i in enumerate(orden, 1):
        nombre, ruta, _ = items[i]
        archivo_cache = os.path.join(cache, nombre.replace("/", "__") + ".npz")
        if os.path.exists(archivo_cache):
            en_cache += 1
            continue
        frames = leer_frames(ruta)
        if len(frames) != SEQ:
            sys.exit(f"{nombre}: se leyeron {len(frames)} fotogramas en lugar de {SEQ}. "
                     f"Revisá el video o sacalo de {CONFIG['input_dir']} y volvé a correr.")
        fotogramas, detectados = preparar_fotogramas(frames, centrador)
        if args.muestras:
            tira = np.hstack(fotogramas[np.linspace(0, SEQ - 1, 8, dtype=int)])
            cv2.imwrite(os.path.join(args.muestras, nombre.replace("/", "__") + ".jpg"),
                        cv2.cvtColor(tira, cv2.COLOR_RGB2BGR))
        if resnet is None:
            print("Cargando ResNet50 preentrenado...")
            resnet = crear_resnet()
        f, fe = caracteristicas(resnet, fotogramas)
        np.savez(archivo_cache, original=f, espejo=fe)
        nota = ""
        if detectados is not None:
            nota = f" | YOLO {detectados}/{SEQ}"
            if detectados == 0:
                sin_deteccion.append(nombre)
            elif detectados < SEQ // 2:
                pocas.append(nombre)
        print(f"  [{k}/{len(orden)}] {nombre}{nota}")

    # --- Arreglos finales ---
    print("\nArmando los arreglos finales...")
    orig, esp = [], []
    for i in orden:
        d = np.load(os.path.join(cache, items[i][0].replace("/", "__") + ".npz"))
        orig.append(d["original"])
        esp.append(d["espejo"])
    orig, esp = np.stack(orig), np.stack(esp)          # (N, SEQ, 2048)
    n_tr = len(idx_tr)
    for split, sl, y in (("train", slice(0, n_tr), y_train), ("test", slice(n_tr, None), y_test)):
        np.save(os.path.join(salida, f"X_{split}_resnet_features.npy"), orig[sl])
        np.save(os.path.join(salida, f"X_{split}_resnet_features_espejo.npy"), esp[sl])
        np.save(os.path.join(salida, f"y_{split}.npy"), y)
        print(f"  {split}: {orig[sl].shape}")
    with open(os.path.join(salida, "clases.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(clases))
    with open(os.path.join(salida, "nombres.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(nombres[i] for i in orden))   # un nombre por fila, orden train + test
    if grupos is not None:
        np.save(os.path.join(salida, "grupos.npy"), grupos)
    elif os.path.exists(os.path.join(salida, "grupos.npy")):
        os.remove(os.path.join(salida, "grupos.npy"))  # no dejar grupos de una corrida vieja

    # Control: cada espejo se parece más a su propio original que a cualquier otro video
    a = orig.mean(axis=1)
    b = esp.mean(axis=1)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    alineados = float(np.mean((b @ a.T).argmax(axis=1) == np.arange(len(a))))
    print(f"\nEspejos alineados con su original: {alineados:.3f} (debe ser 1.000 o muy cerca)")

    if args.yolo:
        print(f"YOLO sin ninguna detección (se usó el cuadro completo): {len(sin_deteccion)}")
        for n in sin_deteccion:
            print(f"   {n}")
        print(f"YOLO con detección en menos de la mitad de los fotogramas: {len(pocas)}")
        for n in pocas:
            print(f"   {n}")
        if en_cache:
            print(f"(Estas listas cubren solo los videos procesados en esta corrida; "
                  f"{en_cache} se tomaron de la caché.)")

    print(f"\nListo. Para entrenar:  DATASET_DIR={salida}  "
          "python -m entrenamiento.validacion_cruzada_resnet")


if __name__ == "__main__":
    main()
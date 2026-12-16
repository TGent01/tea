"""Extrae SEQUENCE_LENGTH frames de cada video y los guarda preprocesados (YOLO + CLAHE).

Recorre 'input_dir' (ver configuracion/config.py), que debe tener una subcarpeta
por clase con los videos adentro:
    Dataset_TEA/<clase>/<video>.mp4  ->  <frames_dir>/<clase>/<video>/frame_00.jpg ...

Los frames se muestrean de forma equiespaciada a lo largo de todo el video.
Las clases que se procesan se eligen con 'clases' en config.py.

Los videos que ya tienen sus SEQUENCE_LENGTH frames en <frames_dir> se saltean,
así se pueden agregar clases (o videos) nuevos sin reprocesar los anteriores.
Si se cambia el preprocesamiento (YOLO, CLAHE, image_size, sequence_length)
hay que usar --forzar para regenerar todo.

Uso (desde la raíz del proyecto):
    python -m preprocesamiento.extraer_frame            # solo lo que falta
    python -m preprocesamiento.extraer_frame --forzar   # re-extrae todo
"""
import glob
import os
import sys

import cv2
import numpy as np

from configuracion import CONFIG
from preprocesamiento.preprocesamiento import CentradorYOLO, preprocesar_secuencia
from preprocesamiento.recorrido import listar_clases, listar_videos

INPUT_DIR = CONFIG['input_dir']
OUTPUT_DIR = CONFIG['frames_dir']   # ver config.py (YOLO + CLAHE)
SEQUENCE_LENGTH = CONFIG['sequence_length']


def leer_frames(ruta_video):
    """Lee SEQUENCE_LENGTH frames equiespaciados del video completo (a resolución original).

    Devuelve una lista posiblemente vacía si el video no se pudo leer.
    """
    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    intervalos = np.linspace(0, max(0, total_frames - 1), SEQUENCE_LENGTH, dtype=int)

    frames_crudos = []  # frames a resolución original, en orden
    for frame_idx in intervalos:
        frame_leido = None

        # Intentar leer el frame exacto y, si falla, retroceder unos
        # pocos frames (hasta 5) antes de darlo por perdido. Esto cubre
        # el caso típico de que el último frame del video no se pueda
        # decodificar exactamente.
        for offset in range(0, 6):
            idx_intento = max(0, int(frame_idx) - offset)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx_intento)
            ret, frame = cap.read()
            if ret:
                frame_leido = frame
                break

        if frame_leido is not None:
            frames_crudos.append(frame_leido)
        elif frames_crudos:
            # Ni con reintentos se pudo leer: repetir el último frame
            # válido para no perder la posición en la secuencia.
            frames_crudos.append(frames_crudos[-1])
    cap.release()

    # Si aun así faltan frames al final (p.ej. el primer frame del video
    # tampoco se pudo leer), rellenar repitiendo el último disponible.
    while frames_crudos and len(frames_crudos) < SEQUENCE_LENGTH:
        frames_crudos.append(frames_crudos[-1])
    return frames_crudos


def ya_extraido(ruta_salida_video):
    """True si la carpeta del video ya tiene todos los frames de una corrida anterior."""
    return all(
        os.path.isfile(os.path.join(ruta_salida_video, f"frame_{i:02d}.jpg"))
        for i in range(SEQUENCE_LENGTH)
    )


def procesar_video(ruta_video, ruta_salida_video, centrador):
    """Extrae, preprocesa y guarda los frames de un video. Devuelve cuántos frames se guardaron."""
    os.makedirs(ruta_salida_video, exist_ok=True)
    # Borrar frames de una corrida anterior para que no se mezclen con los nuevos
    for viejo in glob.glob(os.path.join(ruta_salida_video, "frame_*.jpg")):
        os.remove(viejo)

    frames_crudos = leer_frames(ruta_video)
    if not frames_crudos:
        return 0

    # Centrado con YOLO + CLAHE + redimensionado (según config.py)
    frames_guardados, detectados = preprocesar_secuencia(frames_crudos, centrador)
    if detectados is not None:
        print(f"    YOLO detectó persona en {detectados}/{len(frames_crudos)} frames"
              + ("  [SIN detecciones: se usó el frame completo]" if detectados == 0 else ""))

    for frame_count, frame_resized in enumerate(frames_guardados):
        nombre_frame = f"frame_{frame_count:02d}.jpg"
        cv2.imwrite(os.path.join(ruta_salida_video, nombre_frame), frame_resized)
    return len(frames_guardados)


def main():
    forzar = '--forzar' in sys.argv[1:]
    clases = listar_clases(INPUT_DIR)
    print(f"Videos de entrada: '{INPUT_DIR}' | clases: {clases}")
    print(f"Preprocesamiento: YOLO={CONFIG['usar_yolo']}, CLAHE={CONFIG['usar_clahe']} "
          f"-> salida en '{OUTPUT_DIR}'")
    if forzar:
        print("Modo --forzar: se re-extraen todos los videos.")

    centrador = None  # YOLO se carga recién cuando haga falta procesar un video

    fallidos = []
    for categoria in clases:
        ruta_categoria = os.path.join(INPUT_DIR, categoria)
        videos = listar_videos(ruta_categoria)

        pendientes = []
        for video in videos:
            ruta_salida_video = os.path.join(OUTPUT_DIR, categoria, os.path.splitext(video)[0])
            if forzar or not ya_extraido(ruta_salida_video):
                pendientes.append((video, ruta_salida_video))

        if not pendientes:
            print(f"--- {categoria}: ya extraída ({len(videos)} videos), se saltea ---")
            continue
        print(f"--- Procesando categoría: {categoria} ({len(pendientes)} de {len(videos)} "
              f"videos pendientes) ---")

        if centrador is None and CONFIG['usar_yolo']:
            centrador = CentradorYOLO()  # el modelo se carga una sola vez

        for video, ruta_salida_video in pendientes:
            guardados = procesar_video(os.path.join(ruta_categoria, video), ruta_salida_video, centrador)
            if guardados < SEQUENCE_LENGTH:
                fallidos.append(f"{categoria}/{video}")
                print(f"  {video}: ¡ADVERTENCIA! solo se pudieron obtener {guardados} frames "
                      f"(no se pudo leer el video).")
            else:
                print(f"  {video}: {guardados} frames extraídos.")

    if fallidos:
        print(f"\nAVISO: {len(fallidos)} videos no se pudieron procesar: {fallidos}")
    print("¡Proceso de extracción finalizado!")


if __name__ == "__main__":
    main()

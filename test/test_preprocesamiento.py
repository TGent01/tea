"""Casos de prueba del recorrido de carpetas por clase y de la extracción de frames.

Crea en una carpeta temporal un dataset sintético con la estructura esperada
(<input_dir>/<clase>/<video>.mp4) y verifica que se detecten las clases, que se
ignoren los archivos que no son video y que cada video produzca SEQUENCE_LENGTH frames.

Uso (desde la raíz del proyecto):
    python -m test.test_preprocesamiento
"""
import os
import sys
import tempfile

import cv2
import numpy as np

from tea.configuracion import CONFIG
from tea.preprocesamiento import extraer_frame
from tea.preprocesamiento.recorrido import listar_clases, listar_videos
from tea.preprocesamiento import construir_dataset

SEQUENCE_LENGTH = CONFIG['sequence_length']
IMAGE_SIZE = CONFIG['image_size']

resultados = []


def reportar(id_caso, nombre, ok, detalle=""):
    estado = "PASA" if ok else "FALLA"
    print(f"[{estado}] {id_caso} - {nombre}" + (f": {detalle}" if detalle else ""))
    resultados.append((id_caso, nombre, ok))


def crear_video(ruta, n_frames=60, tam=(120, 90)):
    escritor = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), 30, tam)
    for i in range(n_frames):
        frame = np.full((tam[1], tam[0], 3), i * 4 % 255, dtype=np.uint8)
        escritor.write(frame)
    escritor.release()


def crear_dataset_sintetico(raiz):
    """raiz/{ClaseA,ClaseB}/video_X.mp4 + archivos y carpetas que deben ignorarse."""
    for clase in ("ClaseB", "ClaseA"):
        os.makedirs(os.path.join(raiz, clase))
        for i in range(2):
            crear_video(os.path.join(raiz, clase, f"video.{clase}.{i}.mp4"))
        with open(os.path.join(raiz, clase, "notas.txt"), "w") as f:
            f.write("no es un video")
    with open(os.path.join(raiz, "labels_TEA.csv"), "w") as f:
        f.write("archivo suelto que no es una clase")


def tc_pre_01_clases_automaticas(raiz):
    previas, CONFIG['clases'] = CONFIG['clases'], None  # forzar detección automática
    try:
        clases = listar_clases(raiz)
    finally:
        CONFIG['clases'] = previas
    reportar("TC-PRE-01", "Detección automática de clases (orden alfabético)",
             clases == ["ClaseA", "ClaseB"], f"{clases}")


def tc_pre_02_clases_configuradas(raiz):
    clases = listar_clases(raiz, clases=["ClaseB"])
    try:
        listar_clases(raiz, clases=["ClaseB", "NoExiste"])
        error_faltante = False
    except FileNotFoundError:
        error_faltante = True
    reportar("TC-PRE-02", "Clases indicadas en la configuración",
             clases == ["ClaseB"] and error_faltante,
             f"{clases}, error por clase inexistente: {error_faltante}")


def tc_pre_03_solo_videos(raiz):
    videos = listar_videos(os.path.join(raiz, "ClaseA"))
    reportar("TC-PRE-03", "Se ignoran archivos que no son video",
             videos == ["video.ClaseA.0.mp4", "video.ClaseA.1.mp4"], f"{videos}")


def tc_pre_04_extraccion_frames(raiz, salida):
    ruta_video = os.path.join(raiz, "ClaseA", "video.ClaseA.0.mp4")
    # Nombre con puntos: antes se truncaba en el primer punto
    ruta_salida = os.path.join(salida, "ClaseA", os.path.splitext("video.ClaseA.0.mp4")[0])
    guardados = extraer_frame.procesar_video(ruta_video, ruta_salida, centrador=None)
    archivos = sorted(os.listdir(ruta_salida))
    tam_ok = cv2.imread(os.path.join(ruta_salida, archivos[0])).shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    reportar("TC-PRE-04", "Extracción del video completo sin labels_TEA.csv",
             guardados == SEQUENCE_LENGTH and len(archivos) == SEQUENCE_LENGTH and tam_ok,
             f"{guardados} frames, carpeta '{os.path.basename(ruta_salida)}'")


def tc_pre_05_video_ilegible(raiz, salida):
    ruta_video = os.path.join(raiz, "roto.mp4")
    with open(ruta_video, "wb") as f:
        f.write(b"esto no es un mp4")
    guardados = extraer_frame.procesar_video(ruta_video, os.path.join(salida, "roto"), centrador=None)
    reportar("TC-PRE-05", "Video ilegible no rompe la extracción", guardados == 0, f"{guardados} frames")


def tc_pre_06_secuencia_construir_dataset(salida):
    secuencia = construir_dataset.cargar_secuencia(os.path.join(salida, "ClaseA", "video.ClaseA.0"))
    ok = secuencia is not None and secuencia.shape == (SEQUENCE_LENGTH, IMAGE_SIZE, IMAGE_SIZE, 3) \
        and 0.0 <= secuencia.min() and secuencia.max() <= 1.0
    reportar("TC-PRE-06", "construir_dataset lee los frames extraídos", ok,
             f"forma: {None if secuencia is None else secuencia.shape}")


def tc_pre_07_limpiar_salida_obsoleta(salida):
    clase_obsoleta = os.path.join(salida, "ClaseObsoleta")
    os.makedirs(clase_obsoleta)
    extraer_frame.OUTPUT_DIR = salida
    extraer_frame.limpiar_salida()
    ok = not os.path.exists(clase_obsoleta) and os.path.isdir(salida)
    reportar("TC-PRE-07", "La extracción limpia clases y videos anteriores",
             ok, "sin carpeta 'ClaseObsoleta'")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # ✔/✘ fallan con la consola cp1252 de Windows
    print("Ejecutando casos de prueba del preprocesamiento...\n")
    with tempfile.TemporaryDirectory() as tmp:
        raiz = os.path.join(tmp, "Dataset")
        salida = os.path.join(tmp, "Frames")
        crear_dataset_sintetico(raiz)

        tc_pre_01_clases_automaticas(raiz)
        tc_pre_02_clases_configuradas(raiz)
        tc_pre_03_solo_videos(raiz)
        tc_pre_04_extraccion_frames(raiz, salida)
        tc_pre_05_video_ilegible(raiz, salida)
        tc_pre_06_secuencia_construir_dataset(salida)
        tc_pre_07_limpiar_salida_obsoleta(salida)

    print("\n--- Resumen ---")
    total = len(resultados)
    pasados = sum(1 for _, _, ok in resultados if ok)
    for id_caso, nombre, ok in resultados:
        print(f"  {'✔' if ok else '✘'} {id_caso}: {nombre}")
    print(f"\n{pasados}/{total} casos pasaron.")
    return pasados == total


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

"""Compara visualmente frames originales vs. preprocesados (YOLO + CLAHE) de un video.

Uso (desde la raíz del proyecto):
    python -m preprocesamiento.previsualizar_preprocesamiento Dataset_TEA/ArmFlapping/v_ArmFlapping_01.mp4

Genera 'previsualizacion.jpg' en la carpeta de resultados: fila superior = frames originales (reescalados),
fila inferior = frames tras el recorte con YOLO + CLAHE, al tamaño que ve la red.
Sirve para comprobar que el recorte realmente encuadra al niño antes de
procesar todo el dataset.
"""
import os
import sys

import cv2
import numpy as np

from tea.configuracion import CONFIG
from tea.preprocesamiento.preprocesamiento import CentradorYOLO, preprocesar_secuencia

N_FRAMES = 8
TAM_VISTA = 160


def main(ruta_video):
    cap = cv2.VideoCapture(ruta_video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, max(0, total - 1), N_FRAMES, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"No se pudo leer ningún frame de {ruta_video}")

    centrador = CentradorYOLO() if CONFIG['usar_yolo'] else None
    procesados, detectados = preprocesar_secuencia(frames, centrador)
    if detectados is not None:
        print(f"YOLO detectó persona en {detectados}/{len(frames)} frames")

    def a_vista(f):
        return cv2.resize(f, (TAM_VISTA, TAM_VISTA), interpolation=cv2.INTER_NEAREST)

    fila_orig = np.hstack([a_vista(f) for f in frames])
    fila_proc = np.hstack([a_vista(f) for f in procesados])
    os.makedirs(CONFIG['resultados_dir'], exist_ok=True)
    salida = os.path.join(CONFIG['resultados_dir'], "previsualizacion.jpg")
    cv2.imwrite(salida, np.vstack([fila_orig, fila_proc]))
    print(f"Guardado: {salida} (arriba original, abajo procesado)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

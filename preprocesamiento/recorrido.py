"""Recorrido de carpetas por clase: <directorio>/<clase>/<video o carpeta de frames>.

Lo usan extraer_frame.py (sobre los videos de 'input_dir') y construir_dataset.py
(sobre los frames de 'frames_dir'), para que ambos usen exactamente las mismas
clases y en el mismo orden.
"""
import os

from tea.configuracion import CONFIG


def listar_clases(directorio, clases=None):
    """Devuelve la lista ordenada de clases a usar dentro de 'directorio'.

    clases: None -> CONFIG['clases']. Si también es None, se usan todas las
    subcarpetas de 'directorio' en orden alfabético; si es una lista, se usan
    solo esas y en ese orden (el orden define el índice de cada clase).
    """
    if not os.path.isdir(directorio):
        raise FileNotFoundError(f"No existe la carpeta '{directorio}'")

    clases = CONFIG['clases'] if clases is None else clases
    if clases is None:
        clases = sorted(
            d for d in os.listdir(directorio)
            if os.path.isdir(os.path.join(directorio, d)) and not d.startswith(".")
        )
    else:
        clases = list(clases)
        if len(set(clases)) != len(clases):
            raise ValueError(f"Hay clases repetidas en la configuración: {clases}")
        faltantes = [c for c in clases if not os.path.isdir(os.path.join(directorio, c))]
        if faltantes:
            raise FileNotFoundError(
                f"Las clases {faltantes} no tienen carpeta en '{directorio}'. "
                f"Revisar 'clases' en configuracion/config.py."
            )

    if not clases:
        raise ValueError(f"No se encontró ninguna carpeta de clase en '{directorio}'")
    return clases


def listar_videos(ruta_clase, extensiones=None):
    """Archivos de video (según su extensión) dentro de la carpeta de una clase, ordenados."""
    extensiones = tuple(e.lower() for e in (extensiones or CONFIG['extensiones_video']))
    return sorted(
        f for f in os.listdir(ruta_clase)
        if os.path.isfile(os.path.join(ruta_clase, f)) and f.lower().endswith(extensiones)
    )

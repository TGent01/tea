"""Preprocesamiento de frames: centrado del niño con YOLO + mejora de contraste con CLAHE.

Orden aplicado a cada secuencia de frames de un video (a resolución original):
    1. YOLO detecta a la persona y se recorta un cuadrado centrado en ella
       (un recorte fijo por video, o uno que la sigue frame a frame: ver 'yolo_modo').
    2. CLAHE mejora el contraste local (sobre el canal de luminosidad L, para no alterar los colores).
    3. Se redimensiona a image_size x image_size.

Todos los parámetros se leen de configuracion/config.py (usar_yolo, usar_clahe, yolo_*, clahe_*).
"""
import cv2
import numpy as np

from tea.configuracion import CONFIG


def aplicar_clahe(frame_bgr, clip_limit=None, tile_grid=None):
    """CLAHE sobre el canal L del espacio LAB (el color queda intacto)."""
    clip_limit = CONFIG['clahe_clip_limit'] if clip_limit is None else clip_limit
    tile_grid = CONFIG['clahe_tile_grid'] if tile_grid is None else tile_grid

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


class CentradorYOLO:
    """Detecta a la persona con YOLO y recorta un cuadrado centrado en ella.

    Se procesa la secuencia completa de un video de una vez para que el recorte
    sea estable. Si hay varias personas, arranca con la más grande y luego sigue
    a la más cercana a la elegida en el frame anterior. Después, según 'modo':
      - 'fijo': un único recorte para todo el video, que abarca todas las cajas
        de la persona (nunca la corta, aunque se mueva por todo el encuadre);
      - 'seguimiento': un recorte por frame que sigue a la persona. Los frames
        sin detección reutilizan la caja más cercana en el tiempo (los primeros
        usan la primera caja encontrada) y la caja se suaviza con un promedio
        móvil exponencial para evitar saltos bruscos entre frames.
    Si en todo el video no hay ninguna detección, se devuelven los frames sin recortar.
    """

    MODOS = ('fijo', 'seguimiento')

    def __init__(self, modelo=None, conf=None, margen=None, suavizado=None, modo=None):
        self.nombre_modelo = modelo or CONFIG['yolo_modelo']
        self.conf = CONFIG['yolo_conf'] if conf is None else conf
        self.margen = CONFIG['yolo_margen'] if margen is None else margen
        self.suavizado = CONFIG['yolo_suavizado'] if suavizado is None else suavizado
        self.modo = modo or CONFIG['yolo_modo']
        if self.modo not in self.MODOS:
            raise ValueError(f"yolo_modo debe ser uno de {self.MODOS}, no '{self.modo}'")
        self._yolo = None  # se carga recién en la primera detección

    def _detectar(self, frame):
        """Devuelve un array (N, 4) con cajas [x1, y1, x2, y2] de personas."""
        if self._yolo is None:
            from ultralytics import YOLO  # import tardío: solo si se usa YOLO
            self._yolo = YOLO(self.nombre_modelo)
        resultado = self._yolo.predict(frame, classes=[0], conf=self.conf, verbose=False)[0]
        return resultado.boxes.xyxy.cpu().numpy()

    def _recortar(self, frame, caja):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = caja
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        lado = max(x2 - x1, y2 - y1) * (1 + self.margen)
        lado = int(max(8, round(min(lado, h, w))))
        x0 = int(round(np.clip(cx - lado / 2, 0, w - lado)))
        y0 = int(round(np.clip(cy - lado / 2, 0, h - lado)))
        return frame[y0:y0 + lado, x0:x0 + lado]

    def centrar_secuencia(self, frames):
        """Devuelve (frames_recortados, cantidad_de_frames_con_deteccion)."""
        elegidas = []
        previa = None
        for frame in frames:
            cajas = np.asarray(self._detectar(frame), dtype=float).reshape(-1, 4)
            if len(cajas) == 0:
                elegidas.append(None)
                continue
            if previa is None:
                areas = (cajas[:, 2] - cajas[:, 0]) * (cajas[:, 3] - cajas[:, 1])
                k = int(np.argmax(areas))
            else:
                centros = np.stack([(cajas[:, 0] + cajas[:, 2]) / 2,
                                    (cajas[:, 1] + cajas[:, 3]) / 2], axis=1)
                centro_prev = np.array([(previa[0] + previa[2]) / 2, (previa[1] + previa[3]) / 2])
                k = int(np.argmin(np.linalg.norm(centros - centro_prev, axis=1)))
            previa = cajas[k]
            elegidas.append(cajas[k])

        con_deteccion = sum(c is not None for c in elegidas)
        if con_deteccion == 0:
            return list(frames), 0

        if self.modo == 'fijo':
            cajas = np.array([c for c in elegidas if c is not None])
            union = np.array([cajas[:, 0].min(), cajas[:, 1].min(), cajas[:, 2].max(), cajas[:, 3].max()])
            return [self._recortar(f, union) for f in frames], con_deteccion

        # Rellenar huecos: los iniciales con la primera caja, el resto con la última vista
        ultima = next(c for c in elegidas if c is not None)
        for i, c in enumerate(elegidas):
            if c is None:
                elegidas[i] = ultima
            else:
                ultima = c

        # Suavizado exponencial de la caja a lo largo del tiempo
        suave, previa = [], None
        for c in elegidas:
            previa = c if previa is None else self.suavizado * previa + (1 - self.suavizado) * c
            suave.append(previa.copy())

        return [self._recortar(f, c) for f, c in zip(frames, suave)], con_deteccion


def preprocesar_secuencia(frames, centrador=None):
    """Aplica YOLO (si está activado), CLAHE (si está activado) y redimensiona.

    frames: lista de imágenes BGR a resolución original.
    centrador: instancia de CentradorYOLO reutilizable (se carga el modelo una sola vez).
    Devuelve (lista de frames image_size x image_size, frames_con_deteccion_YOLO o None).
    """
    tam = CONFIG['image_size']
    detectados = None

    if CONFIG['usar_yolo']:
        centrador = centrador or CentradorYOLO()
        frames, detectados = centrador.centrar_secuencia(frames)

    usa_filtros = CONFIG['usar_yolo'] or CONFIG['usar_clahe']
    interpolacion = cv2.INTER_AREA if usa_filtros else cv2.INTER_LINEAR  # LINEAR = comportamiento original

    salida = []
    for f in frames:
        if CONFIG['usar_clahe']:
            f = aplicar_clahe(f)
        salida.append(cv2.resize(f, (tam, tam), interpolation=interpolacion))
    return salida, detectados

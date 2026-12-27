"""Preprocesamiento de frames: centrado del niño con YOLO + mejora de contraste con CLAHE.

Orden aplicado a cada secuencia de frames de un video (a resolución original):
    1. YOLO detecta a la persona y se recorta un cuadrado centrado en ella
       (un recorte fijo por video, o uno que la sigue frame a frame: ver 'yolo_modo').
       Con un modelo de pose la caja se amplía a las manos; con 'yolo_rellenar' el
       cuadrado se completa con negro si no entra en el video, en vez de cortar.
    2. CLAHE mejora el contraste local (sobre el canal de luminosidad L, para no alterar los colores).
    3. Se redimensiona a image_size x image_size.

Todos los parámetros se leen de configuracion/config.py (usar_yolo, usar_clahe, yolo_*, clahe_*).
"""
import cv2
import numpy as np

from configuracion import CONFIG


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

    Para no cortar las manos:
      - con un modelo de pose (yolov8n-pose.pt, etc.) la caja se amplía para incluir los
        puntos clave del cuerpo y una estimación de la punta de cada mano (se prolonga el
        antebrazo codo -> muñeca). La caja de persona de YOLO suele dejar afuera las manos
        cuando están extendidas o movidas (borrosas), justo lo que pasa en el aleteo;
      - con 'rellenar', si el cuadrado necesario no entra en el fotograma (ej. brazos
        abiertos en un video apaisado) se completa con negro en vez de achicarlo hasta el
        lado menor del video, que era lo que cortaba los costados.
    """

    MODOS = ('fijo', 'seguimiento')
    # Puntos clave COCO: 7/8 = codo izq./der., 9/10 = muñeca izq./der.
    BRAZOS = ((7, 9), (8, 10))
    # La mano mide ~0.75 del antebrazo; se usa algo más para tener margen.
    FACTOR_MANO = 0.8

    def __init__(self, modelo=None, conf=None, margen=None, suavizado=None, modo=None,
                 rellenar=None, kp_conf=None):
        self.nombre_modelo = modelo or CONFIG['yolo_modelo']
        self.conf = CONFIG['yolo_conf'] if conf is None else conf
        self.margen = CONFIG['yolo_margen'] if margen is None else margen
        self.suavizado = CONFIG['yolo_suavizado'] if suavizado is None else suavizado
        self.modo = modo or CONFIG['yolo_modo']
        self.rellenar = CONFIG.get('yolo_rellenar', True) if rellenar is None else rellenar
        self.kp_conf = CONFIG.get('yolo_kp_conf', 0.3) if kp_conf is None else kp_conf
        if self.modo not in self.MODOS:
            raise ValueError(f"yolo_modo debe ser uno de {self.MODOS}, no '{self.modo}'")
        self._yolo = None  # se carga recién en la primera detección

    def _detectar(self, frame):
        """Devuelve un array (N, 4) con cajas [x1, y1, x2, y2] de personas.

        Si el modelo es de pose, cada caja ya viene ampliada a los puntos clave y las manos.
        """
        if self._yolo is None:
            from ultralytics import YOLO  # import tardío: solo si se usa YOLO
            self._yolo = YOLO(self.nombre_modelo)
        resultado = self._yolo.predict(frame, classes=[0], conf=self.conf, verbose=False)[0]
        cajas = resultado.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        puntos = getattr(resultado, 'keypoints', None)
        if puntos is not None and len(cajas):
            puntos = puntos.data.cpu().numpy()            # (N, 17, 3): x, y, confianza
            cajas = np.array([self._ampliar_con_pose(c, p) for c, p in zip(cajas, puntos)])
        return cajas

    def _ampliar_con_pose(self, caja, puntos):
        """Une la caja con los puntos clave confiables y la punta estimada de cada mano."""
        if puntos.shape[-1] == 3:
            ok = puntos[:, 2] >= self.kp_conf
        else:                                              # modelo sin confianza por punto
            ok = np.any(puntos[:, :2] > 0, axis=1)
        xy = [caja[:2], caja[2:]] + list(puntos[ok, :2])
        for codo, muneca in self.BRAZOS:
            if ok[codo] and ok[muneca]:
                xy.append(puntos[muneca, :2] + self.FACTOR_MANO * (puntos[muneca, :2] - puntos[codo, :2]))
            elif ok[muneca]:                               # sin codo: margen fijo alrededor de la muñeca
                d = 0.15 * max(caja[2] - caja[0], caja[3] - caja[1])
                xy += [puntos[muneca, :2] - d, puntos[muneca, :2] + d]
        xy = np.array(xy, dtype=float)
        return np.concatenate([xy.min(axis=0), xy.max(axis=0)])

    @staticmethod
    def _inicio(centro, lado, dim):
        """Primer píxel del recorte en un eje: dentro del fotograma si entra, centrado si no."""
        if lado <= dim:
            return int(round(np.clip(centro - lado / 2, 0, dim - lado)))
        return (dim - lado) // 2                          # negativo: se rellena a ambos lados

    def _recortar(self, frame, caja):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = np.clip(caja, 0, [w, h, w, h])  # la caja ampliada puede salirse del cuadro
        lado = max(x2 - x1, y2 - y1) * (1 + self.margen)
        tope = max(h, w) if self.rellenar else min(h, w)
        lado = int(max(8, round(min(lado, tope))))
        x0 = self._inicio((x1 + x2) / 2, lado, w)
        y0 = self._inicio((y1 + y2) / 2, lado, h)
        fx0, fy0 = max(x0, 0), max(y0, 0)
        fx1, fy1 = min(x0 + lado, w), min(y0 + lado, h)
        recorte = frame[fy0:fy1, fx0:fx1]
        if recorte.shape[:2] != (lado, lado):
            recorte = cv2.copyMakeBorder(recorte, fy0 - y0, y0 + lado - fy1, fx0 - x0, x0 + lado - fx1,
                                         cv2.BORDER_CONSTANT, value=0)
        return recorte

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

#!/usr/bin/env python3
"""
contador_prendas.py - MVP de conteo de prendas/operaciones por puesto con visión artificial.

Tres modos de conteo:
  movimiento : NO requiere entrenamiento ni IA. Vigila una zona (banca/burro/canasta). Cuenta +1
               cuando algo entra, la zona vuelve a quedar quieta y quedó distinta (se dejó algo).
               Ideal para el burro o una banca despejada.
  ciclo      : NO requiere entrenamiento. Usa un modelo de pose YA entrenado (YOLO-pose) para
               seguir las muñecas de la operaria. Defines 2 zonas: MAQUINA y SALIDA.
               Cuenta +1 cuando la mano estuvo trabajando en la máquina un tiempo mínimo y luego
               llega a la salida. Ideal para fileteadoras donde todo es tela.
  yolo       : Requiere un modelo YOLO entrenado por ti (clase "prenda" o "prenda_en_mano" y
               opcional "mano"). Cuenta +1 cuando una prenda que venía de fuera entra a la zona.

Además:
  --extraer-cada N : guarda 1 de cada N frames en una carpeta, para etiquetar y entrenar YOLO.

Ejemplos:
  python contador_prendas.py --fuente video.mp4 --modo movimiento --puesto P01
  python contador_prendas.py --fuente video.mp4 --modo ciclo --puesto FIL01
  python contador_prendas.py --fuente 1 --modo ciclo --puesto FIL01 --con-zona-puesto
  python contador_prendas.py --fuente "rtsp://user:pass@192.168.1.50:554/Streaming/Channels/102" --modo ciclo
  python contador_prendas.py --fuente video.mp4 --modo yolo --modelo best.pt --clase-prenda prenda_en_mano --clase-mano mano
  python contador_prendas.py --fuente video.mp4 --extraer-cada 15 --carpeta-frames capturas/camara06

Teclas en la ventana: q = salir | z = redefinir zonas | r = reiniciar conteo | p = pausar
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# RTSP por TCP: más estable en redes de planta (menos frames corruptos)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

COLOR_ZONA = (0, 200, 255)      # amarillo/naranja
COLOR_MAQUINA = (255, 160, 0)   # azul
COLOR_SALIDA = (0, 200, 255)    # amarillo
COLOR_PUESTO = (200, 200, 200)  # gris
COLOR_OK = (0, 255, 0)          # verde


# ----------------------------------------------------------------------------- utilidades
def redimensionar(frame, ancho):
    if frame is None or not ancho or frame.shape[1] == ancho:
        return frame
    h, w = frame.shape[:2]
    return cv2.resize(frame, (ancho, int(h * ancho / w)), interpolation=cv2.INTER_AREA)


def crear_mascara(shape, poly):
    mascara = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mascara, [poly], 255)
    return mascara


def dentro(poly, x, y):
    return poly is not None and cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


# ----------------------------------------------------------------------------- zonas
def seleccionar_zona(frame, ruta, titulo="Zona", otras=None):
    """Dibuja un polígono con el mouse y lo guarda en JSON. 'otras' = zonas ya dibujadas, de referencia."""
    puntos = []
    ventana = f"{titulo}: clic=punto | ENTER=guardar | BACKSPACE=borrar | ESC=cancelar"

    def on_mouse(evt, x, y, flags, param):
        if evt == cv2.EVENT_LBUTTONDOWN:
            puntos.append((x, y))

    cv2.namedWindow(ventana)
    cv2.setMouseCallback(ventana, on_mouse)
    while True:
        vis = frame.copy()
        for poly, color, nombre in (otras or []):
            cv2.polylines(vis, [poly], True, color, 2)
            x, y = poly[0]
            cv2.putText(vis, nombre, (int(x), int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(vis, titulo, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        for p in puntos:
            cv2.circle(vis, p, 5, (0, 255, 255), -1)
        if len(puntos) > 1:
            cv2.polylines(vis, [np.array(puntos, np.int32)], len(puntos) > 2, (0, 255, 255), 2)
        cv2.imshow(ventana, vis)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10) and len(puntos) >= 3:
            break
        if k == 8 and puntos:
            puntos.pop()
        if k == 27:
            cv2.destroyWindow(ventana)
            sys.exit("Selección de zona cancelada.")
    cv2.destroyWindow(ventana)

    h, w = frame.shape[:2]
    Path(ruta).write_text(json.dumps({"resolucion": [w, h], "puntos": puntos}, indent=2), encoding="utf-8")
    print(f"[OK] {titulo} guardada en {ruta}")
    return np.array(puntos, np.int32)


def cargar_zona(ruta, frame):
    """Carga la zona y la escala si la resolución actual es distinta a la guardada."""
    data = json.loads(Path(ruta).read_text(encoding="utf-8"))
    w0, h0 = data["resolucion"]
    h, w = frame.shape[:2]
    pts = np.array(data["puntos"], np.float32)
    pts[:, 0] *= w / w0
    pts[:, 1] *= h / h0
    return pts.astype(np.int32)


def obtener_zona(ruta, titulo, frame, redefinir, sin_ventana, otras=None):
    if redefinir or not Path(ruta).exists():
        if sin_ventana:
            sys.exit(f"No existe {ruta}. Ejecuta una vez con ventana para dibujar la zona.")
        return seleccionar_zona(frame, ruta, titulo, otras)
    return cargar_zona(ruta, frame)


# ----------------------------------------------------------------------------- fuente de video
class Fuente:
    """Lee de archivo, webcam/Iriun (índice), URL http (IP Webcam) o RTSP, con reconexión automática."""

    def __init__(self, src):
        self.src = int(src) if str(src).isdigit() else src
        self.es_archivo = isinstance(self.src, str) and os.path.isfile(self.src)
        self.cap = None
        self.abrir()

    def abrir(self):
        if self.cap is not None:
            self.cap.release()
        if isinstance(self.src, int) and sys.platform.startswith("win"):
            # DirectShow ve mejor las cámaras virtuales (Iriun, DroidCam) en Windows
            self.cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.src)
        if isinstance(self.src, str) and self.src.lower().startswith("rtsp"):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def leer(self):
        ok, frame = self.cap.read()
        if ok:
            return frame
        if self.es_archivo:
            return None  # fin del video
        for intento in range(1, 31):
            print(f"[WARN] Sin señal de la cámara, reintento {intento}/30...")
            time.sleep(2)
            self.abrir()
            ok, frame = self.cap.read()
            if ok:
                print("[OK] Cámara reconectada.")
                return frame
        return None

    def fps(self):
        v = self.cap.get(cv2.CAP_PROP_FPS)
        return v if v and 1 < v < 120 else 25.0

    def liberar(self):
        if self.cap is not None:
            self.cap.release()


# ----------------------------------------------------------------------------- registro
class Registro:
    """Escribe cada conteo en CSV y opcionalmente guarda una foto del evento como evidencia."""

    def __init__(self, ruta_csv, puesto, dir_evidencia):
        self.ruta = Path(ruta_csv)
        self.puesto = puesto
        self.dir_ev = Path(dir_evidencia) if dir_evidencia else None
        if self.dir_ev:
            self.dir_ev.mkdir(parents=True, exist_ok=True)
        nuevo = not self.ruta.exists()
        self.f = open(self.ruta, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if nuevo:
            self.w.writerow(["fecha_hora", "seg_video", "puesto", "conteo_sesion", "modo", "detalle", "evidencia"])

    def evento(self, conteo, seg_video, modo, detalle, frame):
        ts = datetime.now()
        ev = ""
        if self.dir_ev is not None and frame is not None:
            ev = str(self.dir_ev / f"{self.puesto}_{ts:%Y%m%d_%H%M%S_%f}.jpg")
            cv2.imwrite(ev, frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        seg = f"{seg_video:.2f}" if seg_video is not None else ""
        self.w.writerow([ts.isoformat(timespec="seconds"), seg, self.puesto, conteo, modo, detalle, ev])
        self.f.flush()
        marca = f" (video {seg}s)" if seg else ""
        print(f"[{ts:%H:%M:%S}] +1 {self.puesto} -> total {conteo}{marca} | {detalle}")

    def cerrar(self):
        self.f.close()


# ----------------------------------------------------------------------------- contador: movimiento
class ContadorMovimiento:
    """
    Máquina de estados sobre la zona:
      QUIETO  -> ACTIVO  : hay movimiento en la zona (entra una mano/prenda)
      ACTIVO  -> QUIETO  : la zona vuelve a estar quieta N frames
                           -> si quedó distinta a la referencia, se dejó algo: +1
    """

    def __init__(self, zonas, umbral_actividad, umbral_cambio, frames_quieto, cooldown_s):
        self.umbral_actividad = umbral_actividad
        self.umbral_cambio = umbral_cambio
        self.frames_quieto = frames_quieto
        self.cooldown_s = cooldown_s
        self.set_zonas(zonas)

    def set_zonas(self, zonas):
        self.poly = zonas["zona"]
        self.mascara = None
        self.area = 1
        self.ref = None
        self.prev = None
        self.estado = "QUIETO"
        self.quietos = 0
        self.ultimo = -1e9
        self.mov = 0.0
        self.cambio = 0.0

    def _prep(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (7, 7), 0)

    def _ratio(self, a, b):
        d = cv2.absdiff(a, b)
        _, t = cv2.threshold(d, 25, 255, cv2.THRESH_BINARY)
        t = cv2.bitwise_and(t, t, mask=self.mascara)
        return cv2.countNonZero(t) / self.area

    def actualizar(self, frame, t):
        if self.mascara is None:
            self.mascara = crear_mascara(frame.shape, self.poly)
            self.area = max(cv2.countNonZero(self.mascara), 1)
        g = self._prep(frame)
        if self.ref is None:
            self.ref, self.prev = g, g
            return [], {}

        self.mov = self._ratio(g, self.prev)
        self.prev = g
        eventos = []

        if self.estado == "QUIETO":
            if self.mov > self.umbral_actividad:
                self.estado = "ACTIVO"
                self.quietos = 0
            elif self.mov < self.umbral_actividad / 4:
                # Adapta la referencia lento a cambios de luz mientras no pasa nada
                self.ref = cv2.addWeighted(self.ref, 0.98, g, 0.02, 0)
        else:
            self.quietos = self.quietos + 1 if self.mov < self.umbral_actividad / 4 else 0
            if self.quietos >= self.frames_quieto:
                self.cambio = self._ratio(g, self.ref)
                if self.cambio > self.umbral_cambio and t - self.ultimo >= self.cooldown_s:
                    eventos.append(f"cambio_zona={self.cambio:.3f}")
                    self.ultimo = t
                self.ref = g
                self.estado = "QUIETO"

        return eventos, {"estado": f"{self.estado} mov={self.mov:.3f} ult_cambio={self.cambio:.3f}"}


# ----------------------------------------------------------------------------- contador: ciclo (pose)
class LogicaCiclo:
    """
    Lógica pura del conteo por ciclo (separada del modelo para poder probarla sin cámara).

    Estados:
      TRABAJANDO : acumula tiempo mientras alguna muñeca está en la zona MAQUINA.
      EN_SALIDA  : una muñeca llegó a SALIDA después de trabajar >= min_maquina segundos -> +1.
                   Espera a que la mano salga de SALIDA para volver a TRABAJANDO.

    Filtros contra falsos positivos:
      - min_maquina : si la mano va a la salida sin haber cosido ese tiempo (acomodando tela), no cuenta.
      - min_ciclo   : no cuenta dos piezas más rápido que esto.
      - frames_salida: la muñeca debe estar en SALIDA varios frames seguidos (evita ruido de 1 frame).
    """

    def __init__(self, min_maquina, min_ciclo, frames_salida, max_hueco=1.0):
        self.min_maquina = min_maquina
        self.min_ciclo = min_ciclo
        self.frames_salida = frames_salida
        self.max_hueco = max_hueco
        self.reiniciar()

    def reiniciar(self):
        self.estado = "TRABAJANDO"
        self.t_maquina = 0.0
        self.en_salida_n = 0
        self.fuera_salida_n = 0
        self.t_prev = None
        self.ultimo = -1e9

    def paso(self, en_maquina, en_salida, t):
        dt = 0.0 if self.t_prev is None else min(t - self.t_prev, self.max_hueco)
        self.t_prev = t
        eventos = []

        if self.estado == "TRABAJANDO":
            if en_maquina:
                self.t_maquina += dt
            self.en_salida_n = self.en_salida_n + 1 if en_salida else 0
            if self.en_salida_n >= self.frames_salida:
                if self.t_maquina >= self.min_maquina and t - self.ultimo >= self.min_ciclo:
                    eventos.append(f"maquina={self.t_maquina:.1f}s")
                    self.ultimo = t
                    self.t_maquina = 0.0
                    self.estado = "EN_SALIDA"
                    self.fuera_salida_n = 0
                # si no cumplió el tiempo, solo estaba acomodando: no cuenta, sigue acumulando
        else:  # EN_SALIDA
            self.fuera_salida_n = 0 if en_salida else self.fuera_salida_n + 1
            if self.fuera_salida_n >= self.frames_salida:
                self.estado = "TRABAJANDO"
                self.en_salida_n = 0

        return eventos


class ContadorCiclo:
    # Índices COCO de keypoints: 5/6 hombros, 9/10 muñecas
    HOMBRO_I, HOMBRO_D, MUNECA_I, MUNECA_D = 5, 6, 9, 10

    def __init__(self, zonas, modelo, conf, kp_conf, min_maquina, min_ciclo, frames_salida, imgsz, dispositivo):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("Falta ultralytics: pip install ultralytics")
        self.model = YOLO(modelo)  # yolo11n-pose.pt se descarga solo la primera vez
        self.conf = conf
        self.kp_conf = kp_conf
        self.imgsz = imgsz
        self.dispositivo = dispositivo
        self.logica = LogicaCiclo(min_maquina, min_ciclo, frames_salida)
        self.set_zonas(zonas)

    def set_zonas(self, zonas):
        self.maquina = zonas["maquina"]
        self.salida = zonas["salida"]
        self.puesto = zonas.get("puesto")
        self.logica.reiniciar()

    def _elegir_persona(self, cajas, kps, kconf):
        """La operaria del puesto: si hay zona PUESTO, la persona cuyos hombros caen ahí; si no, la más grande."""
        mejor, mejor_area = None, 0
        for i, (x1, y1, x2, y2) in enumerate(cajas):
            if self.puesto is not None:
                hombros = [kps[i][j] for j in (self.HOMBRO_I, self.HOMBRO_D) if kconf[i][j] >= self.kp_conf]
                if hombros:
                    cx, cy = np.mean(hombros, axis=0)
                else:
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if not dentro(self.puesto, cx, cy):
                    continue
            area = (x2 - x1) * (y2 - y1)
            if area > mejor_area:
                mejor, mejor_area = i, area
        return mejor

    def actualizar(self, frame, t):
        kwargs = dict(conf=self.conf, imgsz=self.imgsz, verbose=False, classes=[0])
        if self.dispositivo:
            kwargs["device"] = self.dispositivo
        r = self.model.predict(frame, **kwargs)[0]

        dets, munecas = [], []
        en_maquina = en_salida = False
        if r.keypoints is not None and r.boxes is not None and len(r.boxes):
            cajas = r.boxes.xyxy.cpu().numpy()
            kps = r.keypoints.xy.cpu().numpy()
            kconf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kps.shape[:2])
            i = self._elegir_persona(cajas, kps, kconf)
            if i is not None:
                x1, y1, x2, y2 = cajas[i]
                dets.append((int(x1), int(y1), int(x2), int(y2), "operaria", i, False))
                for j in (self.MUNECA_I, self.MUNECA_D):
                    if kconf[i][j] < self.kp_conf:
                        continue
                    x, y = kps[i][j]
                    m = dentro(self.maquina, x, y)
                    s = dentro(self.salida, x, y)
                    en_maquina |= m
                    en_salida |= s
                    munecas.append((int(x), int(y), m, s))

        eventos = self.logica.paso(en_maquina, en_salida, t)
        lg = self.logica
        estado = f"{lg.estado} maquina={lg.t_maquina:.1f}s/{lg.min_maquina:.0f}s"
        return eventos, {"dets": dets, "munecas": munecas, "estado": estado}


# ----------------------------------------------------------------------------- contador: YOLO propio
class ContadorYOLO:
    """
    Sigue cada prenda con ByteTrack. Una prenda cuenta una sola vez cuando:
      1) se vio FUERA de la zona (venía de la máquina),
      2) luego estuvo DENTRO de la zona al menos N frames,
      3) (si hay clase mano) la mano ya salió de la zona.
    Las prendas que aparecen ya dentro (la pila) no cuentan.
    """

    def __init__(self, zonas, modelo, clase_prenda, clase_mano, conf, frames_min, cooldown_s, imgsz, dispositivo):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("Falta ultralytics: pip install ultralytics")
        self.model = YOLO(modelo)
        self.nombres = self.model.names
        self.id_prenda = self._buscar(clase_prenda)
        self.id_mano = self._buscar(clase_mano) if clase_mano else None
        self.conf = conf
        self.frames_min = frames_min
        self.cooldown_s = cooldown_s
        self.imgsz = imgsz
        self.dispositivo = dispositivo
        self.set_zonas(zonas)

    def _buscar(self, clase):
        for k, v in self.nombres.items():
            if v.lower() == clase.lower():
                return k
        sys.exit(f"La clase '{clase}' no existe en el modelo. Clases disponibles: {list(self.nombres.values())}")

    def set_zonas(self, zonas):
        self.poly = zonas["zona"]
        self.tracks = {}
        self.ultimo = -1e9

    def actualizar(self, frame, t):
        clases = [self.id_prenda] + ([self.id_mano] if self.id_mano is not None else [])
        kwargs = dict(persist=True, tracker="bytetrack.yaml", conf=self.conf, classes=clases,
                      imgsz=self.imgsz, verbose=False)
        if self.dispositivo:
            kwargs["device"] = self.dispositivo
        r = self.model.track(frame, **kwargs)[0]

        mano_en_zona = False
        dets = []
        if r.boxes is not None and r.boxes.id is not None:
            cajas = r.boxes.xyxy.cpu().numpy()
            cls_ = r.boxes.cls.cpu().numpy().astype(int)
            ids = r.boxes.id.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, tid in zip(cajas, cls_, ids):
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                adentro = dentro(self.poly, cx, cy)
                dets.append((int(x1), int(y1), int(x2), int(y2), self.nombres[c], int(tid), adentro))
                if c == self.id_mano:
                    mano_en_zona = mano_en_zona or adentro
                    continue
                tr = self.tracks.setdefault(int(tid), {"fuera": not adentro, "dentro": 0, "contado": False})
                tr["visto"] = t
                if adentro:
                    tr["dentro"] += 1
                else:
                    tr["fuera"] = True
                    tr["dentro"] = 0

        eventos = []
        for tid, tr in self.tracks.items():
            if tr["contado"] or not tr["fuera"] or tr["dentro"] < self.frames_min:
                continue
            if self.id_mano is not None and mano_en_zona:
                continue  # espera a que la mano suelte y salga
            tr["contado"] = True
            if t - self.ultimo >= self.cooldown_s:
                eventos.append(f"track={tid}")
                self.ultimo = t

        # olvida tracks que no se ven hace más de 30 s
        self.tracks = {k: v for k, v in self.tracks.items() if t - v.get("visto", t) < 30}
        return eventos, {"dets": dets, "estado": f"tracks={len(self.tracks)} mano_en_zona={mano_en_zona}"}


# ----------------------------------------------------------------------------- dibujo
def dibujar(frame, zonas_dibujo, total, puesto, info, flash, pausado):
    vis = frame.copy()
    capa = vis.copy()
    for poly, color, _ in zonas_dibujo:
        cv2.fillPoly(capa, [poly], COLOR_OK if flash > 0 else color)
    vis = cv2.addWeighted(capa, 0.15, vis, 0.85, 0)
    for poly, color, nombre in zonas_dibujo:
        c = COLOR_OK if flash > 0 else color
        cv2.polylines(vis, [poly], True, c, 2)
        if nombre:
            x, y = poly[0]
            cv2.putText(vis, nombre, (int(x), max(int(y) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)

    for x1, y1, x2, y2, nombre, tid, adentro in info.get("dets", []):
        c = COLOR_OK if adentro else (255, 128, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        cv2.putText(vis, f"{nombre} #{tid}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

    for x, y, m, s in info.get("munecas", []):
        c = COLOR_SALIDA if s else (COLOR_MAQUINA if m else (255, 255, 255))
        cv2.circle(vis, (x, y), 9, c, -1)
        cv2.circle(vis, (x, y), 9, (0, 0, 0), 2)

    cv2.rectangle(vis, (0, 0), (470, 62), (0, 0, 0), -1)
    cv2.putText(vis, f"{puesto}  Conteo: {total}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    estado = info.get("estado", "") + ("  [PAUSA]" if pausado else "")
    cv2.putText(vis, estado, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    if flash > 0:
        cv2.putText(vis, "+1", (vis.shape[1] - 90, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, COLOR_OK, 3)
    return vis


# ----------------------------------------------------------------------------- extraer frames
def extraer_frames(fuente, primer_frame, cada, carpeta, ancho):
    out = Path(carpeta)
    out.mkdir(parents=True, exist_ok=True)
    frame, idx, guardados = primer_frame, 0, 0
    while frame is not None:
        if idx % cada == 0:
            cv2.imwrite(str(out / f"frame_{idx:07d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            guardados += 1
        frame = redimensionar(fuente.leer(), ancho)
        idx += 1
    print(f"[OK] {guardados} imágenes guardadas en {out}.")


# ----------------------------------------------------------------------------- zonas por modo
def preparar_zonas(args, frame, redefinir):
    """Devuelve (zonas_dict, zonas_para_dibujar) según el modo."""
    p = args.puesto
    if args.modo == "ciclo":
        maquina = obtener_zona(f"zona_{p}_maquina.json", "1/2 Zona MAQUINA (donde cose)", frame,
                               redefinir, args.sin_ventana)
        salida = obtener_zona(f"zona_{p}_salida.json", "2/2 Zona SALIDA (donde deja la pieza)", frame,
                              redefinir, args.sin_ventana, [(maquina, COLOR_MAQUINA, "MAQUINA")])
        zonas = {"maquina": maquina, "salida": salida}
        dib = [(maquina, COLOR_MAQUINA, "MAQUINA"), (salida, COLOR_SALIDA, "SALIDA")]
        if args.con_zona_puesto:
            puesto = obtener_zona(f"zona_{p}_puesto.json", "Zona PUESTO (donde se sienta la operaria)", frame,
                                  redefinir, args.sin_ventana, dib)
            zonas["puesto"] = puesto
            dib.append((puesto, COLOR_PUESTO, "PUESTO"))
        return zonas, dib

    ruta = args.zona or f"zona_{p}.json"
    zona = obtener_zona(ruta, "Zona de conteo", frame, redefinir, args.sin_ventana)
    return {"zona": zona}, [(zona, COLOR_ZONA, "")]


# ----------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description="Contador de prendas por puesto con visión artificial (MVP)")
    p.add_argument("--fuente", required=True,
                   help="Archivo de video, índice de cámara (0, 1...), http://IP:8080/video o rtsp://")
    p.add_argument("--modo", choices=["movimiento", "ciclo", "yolo"], default="movimiento")
    p.add_argument("--puesto", default="P01", help="Identificador del puesto/operaria")
    p.add_argument("--zona", default=None, help="JSON de la zona para movimiento/yolo (default zona_<puesto>.json)")
    p.add_argument("--redefinir-zona", action="store_true", help="Volver a dibujar las zonas al iniciar")
    p.add_argument("--ancho", type=int, default=960, help="Ancho al que se procesa el video (0 = original)")
    p.add_argument("--csv", default="conteos.csv")
    p.add_argument("--evidencia", default="evidencia", help="Carpeta de fotos por evento ('' para desactivar)")
    p.add_argument("--sin-ventana", action="store_true", help="Sin interfaz gráfica (servidor)")
    p.add_argument("--cooldown", type=float, default=2.0, help="Segundos mínimos entre dos conteos (movimiento/yolo)")

    g = p.add_argument_group("modo movimiento")
    g.add_argument("--umbral-actividad", type=float, default=0.02, help="Fracción de zona en movimiento para pasar a ACTIVO")
    g.add_argument("--umbral-cambio", type=float, default=0.015, help="Fracción de zona distinta para contar")
    g.add_argument("--frames-quieto", type=int, default=15, help="Frames quietos para cerrar el evento")

    c = p.add_argument_group("modo ciclo (pose)")
    c.add_argument("--modelo-pose", default="yolo11n-pose.pt", help="Se descarga solo la primera vez")
    c.add_argument("--min-maquina", type=float, default=3.0,
                   help="Segundos mínimos con la mano en la máquina antes de que cuente la salida")
    c.add_argument("--min-ciclo", type=float, default=5.0, help="Segundos mínimos entre dos piezas")
    c.add_argument("--frames-salida", type=int, default=3, help="Frames seguidos con la muñeca en SALIDA")
    c.add_argument("--kp-conf", type=float, default=0.3, help="Confianza mínima de cada punto (muñeca/hombro)")
    c.add_argument("--con-zona-puesto", action="store_true",
                   help="Dibujar una 3a zona para ignorar a las vecinas (solo cuenta a quien está en el PUESTO)")

    y = p.add_argument_group("modo yolo")
    y.add_argument("--modelo", default="best.pt")
    y.add_argument("--clase-prenda", default="prenda")
    y.add_argument("--clase-mano", default=None, help="Nombre de la clase mano en tu modelo (opcional)")
    y.add_argument("--frames-min", type=int, default=8, help="Frames que la prenda debe estar en la zona")

    m = p.add_argument_group("modelos (ciclo y yolo)")
    m.add_argument("--conf", type=float, default=0.4)
    m.add_argument("--imgsz", type=int, default=640)
    m.add_argument("--dispositivo", default=None, help="'0' GPU, 'cpu', etc.")

    e = p.add_argument_group("extraer dataset")
    e.add_argument("--extraer-cada", type=int, default=0, help="Guardar 1 de cada N frames y salir")
    e.add_argument("--carpeta-frames", default="dataset/imagenes")
    return p.parse_args()


def crear_contador(args, zonas):
    if args.modo == "movimiento":
        return ContadorMovimiento(zonas, args.umbral_actividad, args.umbral_cambio, args.frames_quieto, args.cooldown)
    if args.modo == "ciclo":
        return ContadorCiclo(zonas, args.modelo_pose, args.conf, args.kp_conf, args.min_maquina,
                             args.min_ciclo, args.frames_salida, args.imgsz, args.dispositivo)
    return ContadorYOLO(zonas, args.modelo, args.clase_prenda, args.clase_mano, args.conf,
                        args.frames_min, args.cooldown, args.imgsz, args.dispositivo)


def main():
    args = parse_args()
    fuente = Fuente(args.fuente)
    frame = redimensionar(fuente.leer(), args.ancho)
    if frame is None:
        sys.exit(f"No se pudo leer la fuente: {args.fuente}")

    if args.extraer_cada > 0:
        extraer_frames(fuente, frame, args.extraer_cada, args.carpeta_frames, args.ancho)
        fuente.liberar()
        return

    zonas, zonas_dib = preparar_zonas(args, frame, args.redefinir_zona)
    contador = crear_contador(args, zonas)
    registro = Registro(args.csv, args.puesto, args.evidencia or None)
    fps = fuente.fps()
    total, idx, flash, pausado = 0, 0, 0, False
    t0 = time.time()
    print(f"[INFO] Puesto {args.puesto} | modo {args.modo} | fuente {args.fuente} | q para salir")

    try:
        while frame is not None:
            t = idx / fps if fuente.es_archivo else time.time() - t0
            eventos, info = contador.actualizar(frame, t)
            for detalle in eventos:
                total += 1
                flash = int(fps * 0.6)
                seg_video = t if fuente.es_archivo else None
                registro.evento(total, seg_video, args.modo, detalle, frame)

            if not args.sin_ventana:
                cv2.imshow(f"Contador {args.puesto}", dibujar(frame, zonas_dib, total, args.puesto, info, flash, pausado))
                k = cv2.waitKey(0 if pausado else 1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("p"):
                    pausado = not pausado
                    continue
                if k == ord("r"):
                    total = 0
                    print("[INFO] Conteo reiniciado.")
                if k == ord("z"):
                    zonas, zonas_dib = preparar_zonas(args, frame, True)
                    contador.set_zonas(zonas)
            flash = max(flash - 1, 0)

            frame = redimensionar(fuente.leer(), args.ancho)
            idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        registro.cerrar()
        fuente.liberar()
        cv2.destroyAllWindows()
        print(f"[FIN] Total contado en el puesto {args.puesto}: {total}. Registro en {args.csv}")


if __name__ == "__main__":
    main()

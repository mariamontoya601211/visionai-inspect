"""Inferencia de VisionAI Inspect: une el motor de visión (vision.py) con las reglas del Entregable 3.

Archivos necesarios:
  models/visionai_pcb.npz      ← red neuronal entrenada (entrenar_modelo.py)
  referencias/<PARTE>.png      ← imagen de referencia ("golden board") de cada número de parte
"""
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image

import vision as V

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "visionai_pcb.npz")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metricas.json")
REF_DIR = os.path.join(BASE_DIR, "referencias")
AUTO = "Detectar automáticamente"

# Si la foto no se parece a la referencia, no se emite un diagnóstico automático.
CORR_MIN = 0.70
AREA_CAMBIO_MAX = 0.03

NOMBRES_ES = {
    "faltante": "Componente faltante",
    "desplazado": "Componente desplazado",
    "orientacion": "Orientación / polaridad incorrecta",
    "soldadura": "Problema de soldadura",
    "danado": "Componente dañado",
    "ruido": "Sin defecto",
}
COLORES = {  # BGR
    "faltante": (40, 40, 230), "desplazado": (0, 150, 255), "orientacion": (200, 60, 200),
    "soldadura": (230, 150, 20), "danado": (150, 60, 255),
}


def nombre_es(c):
    return NOMBRES_ES.get(c, c)


def model_available():
    return os.path.exists(MODEL_PATH)


def load_model():
    if not model_available():
        return None
    return V.Modelo(MODEL_PATH)


def metricas():
    try:
        return json.load(open(METRICS_PATH, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def partes():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(REF_DIR, "*.png")))


_cache_refs = {}


def referencia(parte):
    path = os.path.join(REF_DIR, f"{parte}.png")
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    if parte not in _cache_refs or _cache_refs[parte][0] != mt:
        _cache_refs[parte] = (mt, cv2.imread(path))
    return _cache_refs[parte][1]


def _miniatura(bgr):
    g = cv2.cvtColor(cv2.resize(bgr, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def candidatas(img_bgr, n=2):
    """Ordena las referencias por parecido global (rápido) y devuelve las n más probables."""
    m = _miniatura(img_bgr)
    pts = []
    for p in partes():
        ref = referencia(p)
        if ref is not None:
            pts.append((float((m * _miniatura(ref)).sum()), p))
    pts.sort(reverse=True)
    return [p for _, p in pts[:n]]


def guardar_referencia(parte, pil_img):
    os.makedirs(REF_DIR, exist_ok=True)
    bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    s = V.W / w  # normaliza al ancho de trabajo (960 px)
    bgr = cv2.resize(bgr, (V.W, int(round(h * s))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(REF_DIR, f"{parte}.png"), bgr)


def _dibujar(img_bgr, zonas, umbral):
    out = img_bgr.copy()
    for z in zonas:
        x0, y0, x1, y1 = z["caja"]
        x0, y0, x1, y1 = x0 - 4, y0 - 4, x1 + 4, y1 + 4
        col = COLORES.get(z["clase"], (0, 200, 255)) if z["conf"] >= umbral else (0, 200, 255)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 3, cv2.LINE_AA)
        label = f'{nombre_es(z["clase"])} {z["conf"]*100:.0f}%'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = y0 - 4 if y0 - th - 6 > 0 else y1 + th + 6
        cv2.rectangle(out, (x0, ty - th - 4), (x0 + tw + 6, ty + 3), col, -1)
        cv2.putText(out, label, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def predict(modelo, pil_img, umbral, parte=AUTO):
    """Analiza la foto y aplica las reglas:
      - defecto con confianza >= umbral            -> Defectuoso
      - solo hallazgos con confianza < umbral      -> Revisión manual
      - la foto no coincide con la referencia      -> Revisión manual
      - sin hallazgos                              -> Aprobado
    """
    if modelo is None:
        raise RuntimeError("Modelo no disponible.")
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    opciones = candidatas(img, 2) if parte == AUTO else [parte]
    if not opciones:
        raise RuntimeError("No hay imágenes de referencia cargadas.")

    mejor = None
    for p in opciones:
        ref = referencia(p)
        if ref is None:
            continue
        r = V.analizar(ref, img, modelo, modelo.umbral_dif)
        if r["ok"] and (mejor is None or r["corr"] > mejor[1]["corr"]):
            mejor = (p, r)
    base = {"tarea": f"comparación contra referencia + red neuronal ({modelo.version})", "detecciones": []}

    if mejor is None or mejor[1]["corr"] < CORR_MIN or mejor[1]["area_cambio"] > AREA_CAMBIO_MAX:
        motivo = ("La imagen no coincide con la referencia" +
                  ("" if parte == AUTO else f" de {parte}") +
                  ". Verifica el número de parte, el encuadre y la iluminación.")
        return {**base, "resultado": "Revisión manual", "tipo_defecto": "Imagen no coincide con la referencia",
                "confianza": None, "imagen_marcada": pil_img.convert("RGB"), "parte": None, "motivo": motivo}

    p, r = mejor
    clases = modelo.clases
    i_r = clases.index("ruido")
    zonas, p_ruido = [], []
    for z in r["zonas"]:
        pr = z["proba"]
        k = int(np.argmax(pr))
        p_ruido.append(float(pr[i_r]))
        if k != i_r:
            zonas.append({"clase": clases[k], "conf": float(pr[k]), "caja": z["caja"]})
    zonas.sort(key=lambda z: z["conf"], reverse=True)
    marcada = _to_pil(_dibujar(r["alineada"], zonas, umbral))
    det = [{"defecto": nombre_es(z["clase"]), "confianza": round(z["conf"], 4), "caja": z["caja"],
            "estado": "confirmado" if z["conf"] >= umbral else "dudoso"} for z in zonas]
    base.update(detecciones=det, imagen_marcada=marcada, parte=p, motivo=None)

    if not zonas:
        conf = min(p_ruido) if p_ruido else 1.0
        return {**base, "resultado": "Aprobado", "tipo_defecto": "Ninguno", "confianza": conf}
    confirmados = [z for z in zonas if z["conf"] >= umbral]
    if confirmados:
        tipos = sorted({nombre_es(z["clase"]) for z in confirmados})
        return {**base, "resultado": "Defectuoso", "tipo_defecto": ", ".join(tipos), "confianza": confirmados[0]["conf"]}
    return {**base, "resultado": "Revisión manual", "tipo_defecto": nombre_es(zonas[0]["clase"]),
            "confianza": zonas[0]["conf"]}

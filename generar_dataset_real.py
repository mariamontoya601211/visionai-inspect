"""Genera el dataset de VisionAI Inspect a partir de la FOTO REAL de una placa (PCB-Q100).

Idea (igual que el "dataset principal" del Entregable 3, pero sin tener que dañar placas reales):
  1. La foto real de la tarjeta buena se usa como referencia ("golden board").
  2. Sobre esa foto se inyectan defectos realistas en componentes reales:
       faltante     → se borra el componente y quedan sus pads
       desplazado   → el componente se mueve o gira de su posición
       orientacion  → el componente se gira 180° (polaridad / pin 1 invertidos)
       soldadura    → puentes de soldadura entre patas o bolas / exceso de soldadura
       danado       → quemado, grieta o esquina astillada
  3. Cada imagen se "fotografía" como en la estación de inspección: celular sobre un fixture con
     iluminación LED (pequeño giro y perspectiva, cambio de escala, brillo, balance de blancos,
     reflejo del LED, sombra, viñeta, ruido del sensor, desenfoque y compresión JPEG).

Entradas: datos_placa_real/placa_q_original.jpg y datos_placa_real/componentes.json
Salida (carpeta dataset_real/):
  referencias/PCB-Q100.png
  images/<split>/PCB-Q100_<n>.jpg
  labels/<split>/PCB-Q100_<n>.txt      (formato YOLO)
  anotaciones.json                     (cajas en coordenadas de la referencia y de la foto)
  data.yaml

Uso:  python generar_dataset_real.py        (≈ 2 min)
"""
import json
import math
import os
import random
import shutil

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "datos_placa_real")
OUT = os.path.join(BASE, "dataset_real")
PARTE = "PCB-Q100"
W, H = 960, 720
CLASES = ["faltante", "desplazado", "orientacion", "soldadura", "danado"]

# qué defectos tienen sentido en cada tipo de componente
APLICA = {
    "faltante": ["ic_small", "cap_e", "crystal", "ic"],
    "desplazado": ["ic_small", "cap_e", "crystal", "ic", "inductor"],
    "orientacion": ["ic_small", "cap_e", "ic"],
    "soldadura": ["ic", "ic_small", "cap_e", "crystal", "inductor"],
    "danado": ["ic", "ic_small", "cap_e", "bga", "inductor"],
}


# ------------------------------------------------------------------ utilidades
def cargar_base():
    img = cv2.imread(os.path.join(SRC, "placa_q_original.jpg"))
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    # limpieza ligera del JPEG original para que la referencia sea nítida
    img = cv2.bilateralFilter(img, 5, 20, 5)
    comps = json.load(open(os.path.join(SRC, "componentes.json"), encoding="utf-8"))["componentes"]
    return img, comps


def mascara_verde(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (hsv[..., 0] > 35) & (hsv[..., 0] < 95) & (hsv[..., 1] > 55) & (hsv[..., 2] > 35)


def mascara_objeto(img, caja, pad=3):
    """Píxeles del componente (lo que no es máscara verde) dentro de su caja."""
    x0, y0, x1, y1 = caja
    m = np.zeros(img.shape[:2], np.uint8)
    sub = (~mascara_verde(img[y0:y1, x0:x1])).astype(np.uint8) * 255
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m[y0:y1, x0:x1] = sub
    if pad:
        m = cv2.dilate(m, np.ones((pad * 2 + 1, pad * 2 + 1), np.uint8))
    return m


def borrar(img, mask, rnd):
    """Rellena la zona con textura de máscara verde (como si no hubiera componente)."""
    out = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA).astype(np.float32)
    ruido = np.random.default_rng(rnd.randrange(1 << 30)).normal(0, 5, img.shape[:2]).astype(np.float32)
    ruido = cv2.GaussianBlur(ruido, (3, 3), 0)[..., None]
    m = (cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255)[..., None]
    out = out + ruido * m
    return np.clip(out, 0, 255).astype(np.uint8)


def pegar(img, parche, alfa, cx, cy):
    """Pega un parche BGR con alfa (0-1) centrado en (cx, cy)."""
    h, w = parche.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return img
    p = parche[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0].astype(np.float32)
    a = alfa[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    roi = img[Y0:Y1, X0:X1].astype(np.float32)
    img[Y0:Y1, X0:X1] = np.clip(roi * (1 - a) + p * a, 0, 255).astype(np.uint8)
    return img


def extraer(img, caja, margen=4):
    x0, y0, x1, y1 = caja
    x0, y0, x1, y1 = max(0, x0 - margen), max(0, y0 - margen), min(W, x1 + margen), min(H, y1 + margen)
    parche = img[y0:y1, x0:x1].copy()
    m = mascara_objeto(img, caja, 2)[y0:y1, x0:x1]
    alfa = cv2.GaussianBlur(m, (5, 5), 0).astype(np.float32) / 255
    return parche, alfa, (x0, y0, x1, y1)


def rotar(parche, alfa, ang):
    h, w = parche.shape[:2]
    diag = int(math.ceil(math.hypot(w, h))) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[:, 2] += [(diag - w) / 2, (diag - h) / 2]
    p = cv2.warpAffine(parche, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(alfa, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0)
    return p, a


def bbox_alfa(alfa, cx, cy, umbral=0.3):
    ys, xs = np.where(alfa > umbral)
    h, w = alfa.shape
    if len(xs) == 0:
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    return [cx - w / 2 + xs.min(), cy - h / 2 + ys.min(), cx - w / 2 + xs.max(), cy - h / 2 + ys.max()]


def union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def soldadura_blob(img, pts, grosor, rnd):
    """Dibuja soldadura (estaño): gris plateado con brillo especular y borde oscuro."""
    capa = np.zeros(img.shape[:2], np.uint8)
    pts = np.array(pts, np.float32)
    for i in range(len(pts)):
        r = grosor * rnd.uniform(0.75, 1.15)
        cv2.circle(capa, (int(pts[i][0]), int(pts[i][1])), max(1, int(r)), 255, -1, cv2.LINE_AA)
        if i:
            cv2.line(capa, tuple(int(v) for v in pts[i - 1]), tuple(int(v) for v in pts[i]), 255,
                     max(1, int(grosor * 1.4)), cv2.LINE_AA)
    a = cv2.GaussianBlur(capa, (3, 3), 0).astype(np.float32) / 255
    dist = cv2.distanceTransform((capa > 127).astype(np.uint8), cv2.DIST_L2, 3)
    dist = dist / max(dist.max(), 1)
    base = rnd.uniform(170, 205)
    tono = base * (0.75 + 0.45 * dist)          # más brillante al centro (forma de domo)
    color = np.stack([tono * 1.02, tono, tono * 0.98], -1)
    out = img.astype(np.float32)
    # sombra alrededor
    sombra = cv2.GaussianBlur(cv2.dilate(capa, np.ones((5, 5), np.uint8)), (7, 7), 0).astype(np.float32) / 255
    out *= (1 - 0.35 * sombra)[..., None]
    out = out * (1 - a[..., None]) + color * a[..., None]
    # brillo especular
    for p in pts[:: max(1, len(pts) // 2)]:
        cv2.circle(out, (int(p[0] - grosor / 3), int(p[1] - grosor / 3)), max(1, int(grosor / 3)),
                   (250, 250, 250), -1, cv2.LINE_AA)
    img[:] = np.clip(out, 0, 255).astype(np.uint8)
    xs, ys = pts[:, 0], pts[:, 1]
    g = grosor * 1.6
    return [float(xs.min() - g), float(ys.min() - g), float(xs.max() + g), float(ys.max() + g)]


def pads(img, caja, tipo, rnd):
    """Pads de cobre estañado que quedan visibles cuando falta el componente."""
    x0, y0, x1, y1 = caja
    w, h = x1 - x0, y1 - y0
    col = tuple(int(rnd.uniform(165, 200)) for _ in range(3))
    rects = []
    if tipo in ("ic_small", "ic"):
        n = 4 if tipo == "ic_small" else max(5, int(max(w, h) / 9))
        horizontal = w >= h
        largo = w if horizontal else h
        for i in range(n):
            t = (i + 0.5) / n * largo
            if horizontal:
                rects += [(x0 + t - 2, y0, x0 + t + 2, y0 + 5), (x0 + t - 2, y1 - 5, x0 + t + 2, y1)]
            else:
                rects += [(x0, y0 + t - 2, x0 + 5, y0 + t + 2), (x1 - 5, y0 + t - 2, x1, y0 + t + 2)]
    else:
        if w >= h:
            pw = max(4, w * 0.28)
            rects = [(x0 + 1, y0 + h * 0.25, x0 + 1 + pw, y1 - h * 0.25), (x1 - 1 - pw, y0 + h * 0.25, x1 - 1, y1 - h * 0.25)]
        else:
            ph = max(4, h * 0.28)
            rects = [(x0 + w * 0.25, y0 + 1, x1 - w * 0.25, y0 + 1 + ph), (x0 + w * 0.25, y1 - 1 - ph, x1 - w * 0.25, y1 - 1)]
    for (a, b, c, d) in rects:
        cv2.rectangle(img, (int(a), int(b)), (int(c), int(d)), col, -1, cv2.LINE_AA)
        cv2.rectangle(img, (int(a), int(b)), (int(c), int(d)), tuple(int(v * 0.8) for v in col), 1, cv2.LINE_AA)


# ------------------------------------------------------------------ defectos
def defecto(img, c, clase, rnd):
    """Modifica img (in place) y devuelve la caja del defecto en coordenadas de la referencia."""
    caja = [int(v) for v in c["caja"]]
    x0, y0, x1, y1 = caja
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    if clase == "faltante":
        m = mascara_objeto(img, caja, 3)
        img[:] = borrar(img, m, rnd)
        pads(img, caja, c["tipo"], rnd)
        if rnd.random() < 0.3:  # restos de soldadura en un pad
            soldadura_blob(img, [(x0 + w * 0.2, cy)], 2.5, rnd)
        return [x0 - 3, y0 - 3, x1 + 3, y1 + 3]

    if clase == "desplazado":
        parche, alfa, _ = extraer(img, caja)
        img[:] = borrar(img, mascara_objeto(img, caja, 3), rnd)
        pads(img, caja, c["tipo"], rnd)
        ang = rnd.uniform(8, 20) * rnd.choice([-1, 1]) if rnd.random() < 0.5 else 0.0
        lim = max(6, min(14, 0.35 * max(w, h)))
        dx = rnd.uniform(5, lim) * rnd.choice([-1, 1])
        dy = rnd.uniform(0, lim * 0.6) * rnd.choice([-1, 1])
        if rnd.random() < 0.5:
            dx, dy = dy, dx
        p, a = rotar(parche, alfa, ang)
        pegar(img, p, a, cx + dx, cy + dy)
        return union([x0 - 3, y0 - 3, x1 + 3, y1 + 3], bbox_alfa(a, cx + dx, cy + dy))

    if clase == "orientacion":
        parche, alfa, _ = extraer(img, caja)
        img[:] = borrar(img, mascara_objeto(img, caja, 3), rnd)
        ang = 180 if abs(w - h) > 0.25 * max(w, h) or rnd.random() < 0.6 else rnd.choice([90, -90])
        p, a = rotar(parche, alfa, ang)
        pegar(img, p, a, cx, cy)
        return [x0 - 3, y0 - 3, x1 + 3, y1 + 3]

    if clase == "soldadura":
        if c["tipo"] in ("ic", "ic_small") and rnd.random() < 0.7:  # puente entre patas
            lado = rnd.choice(["arriba", "abajo", "izq", "der"])
            largo = rnd.uniform(7, 16)
            if lado in ("arriba", "abajo"):
                y = (y0 + 2) if lado == "arriba" else (y1 - 2)
                xa = rnd.uniform(x0 + 4, max(x0 + 5, x1 - 4 - largo))
                pts = [(xa + largo * k / 4, y + rnd.uniform(-1, 1)) for k in range(5)]
            else:
                x = (x0 + 2) if lado == "izq" else (x1 - 2)
                ya = rnd.uniform(y0 + 4, max(y0 + 5, y1 - 4 - largo))
                pts = [(x + rnd.uniform(-1, 1), ya + largo * k / 4) for k in range(5)]
            return soldadura_blob(img, pts, rnd.uniform(2.6, 3.6), rnd)
        # bola o exceso de soldadura junto a una terminal
        borde = rnd.choice(["x0", "x1", "y0", "y1"])
        px = {"x0": x0, "x1": x1}.get(borde, rnd.uniform(x0 + 3, x1 - 3))
        py = {"y0": y0, "y1": y1}.get(borde, rnd.uniform(y0 + 3, y1 - 3))
        px += rnd.uniform(-4, 4)
        py += rnd.uniform(-4, 4)
        return soldadura_blob(img, [(px, py)], rnd.uniform(4.0, 6.5), rnd)

    if clase == "danado":
        modo = rnd.choice(["quemado", "grieta", "astillado"]) if c["tipo"] != "cap_e" else rnd.choice(["quemado", "abollado"])
        out = img.astype(np.float32)
        if modo == "quemado":
            r = max(5, 0.35 * min(w, h) * rnd.uniform(0.8, 1.3))
            qx, qy = cx + rnd.uniform(-w / 5, w / 5), cy + rnd.uniform(-h / 5, h / 5)
            capa = np.zeros((H, W), np.float32)
            pts = [(qx + r * rnd.uniform(0.6, 1.2) * math.cos(2 * math.pi * k / 9),
                    qy + r * rnd.uniform(0.6, 1.2) * math.sin(2 * math.pi * k / 9)) for k in range(9)]
            cv2.fillPoly(capa, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
            capa = cv2.GaussianBlur(capa, (0, 0), r * 0.35)
            capa = np.clip(capa * 1.4, 0, 1)
            quemado = np.array([18, 32, 55], np.float32)  # café oscuro (BGR)
            out = out * (1 - 0.9 * capa[..., None]) + quemado * 0.9 * capa[..., None]
            caja_d = [qx - r * 1.4, qy - r * 1.4, qx + r * 1.4, qy + r * 1.4]
        elif modo == "grieta":
            n = 6
            horizontal = w >= h
            pts = []
            for k in range(n):
                t = k / (n - 1)
                if horizontal:
                    pts.append((x0 + 4 + (w - 8) * t, cy + rnd.uniform(-h / 4, h / 4)))
                else:
                    pts.append((cx + rnd.uniform(-w / 4, w / 4), y0 + 4 + (h - 8) * t))
            p = np.array(pts, np.int32)
            cv2.polylines(out, [p + 1], False, (15, 15, 15), 2, cv2.LINE_AA)
            cv2.polylines(out, [p], False, (190, 195, 200), 2, cv2.LINE_AA)
            caja_d = [x0 - 2, y0 - 2, x1 + 2, y1 + 2]
        elif modo == "astillado":
            esq = rnd.choice([(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)])
            ex, ey, dx, dy = esq
            a, b = w * rnd.uniform(0.3, 0.5), h * rnd.uniform(0.3, 0.55)
            tri = np.array([(ex, ey), (ex + dx * a, ey), (ex, ey + dy * b)], np.int32)
            cv2.fillPoly(out, [tri], (135, 150, 160), cv2.LINE_AA)
            cv2.polylines(out, [tri], True, (70, 75, 80), 1, cv2.LINE_AA)
            caja_d = [min(ex, ex + dx * a) - 3, min(ey, ey + dy * b) - 3, max(ex, ex + dx * a) + 3, max(ey, ey + dy * b) + 3]
        else:  # abollado: tapa del capacitor hundida / abombada
            rx, ry = w * 0.32, h * 0.22
            cv2.ellipse(out, (int(cx), int(cy)), (int(rx), int(ry)), rnd.uniform(0, 180), 0, 360,
                        (55, 55, 60), -1, cv2.LINE_AA)
            cv2.ellipse(out, (int(cx - 1), int(cy - 1)), (int(rx * 0.5), int(ry * 0.4)), 0, 0, 360,
                        (120, 120, 125), -1, cv2.LINE_AA)
            caja_d = [x0 - 2, y0 - 2, x1 + 2, y1 + 2]
        img[:] = np.clip(cv2.GaussianBlur(out, (3, 3), 0) * 0.5 + out * 0.5, 0, 255).astype(np.uint8)
        return caja_d
    raise ValueError(clase)


# ------------------------------------------------------------------ foto con celular en la estación
def simular_foto(img, rnd):
    """Devuelve (foto, matriz 3x3 referencia→foto)."""
    ang = math.radians(rnd.uniform(-2.5, 2.5))
    s = rnd.uniform(0.95, 1.05)
    tx, ty = rnd.uniform(-18, 18), rnd.uniform(-14, 14)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    c = np.float32([W / 2, H / 2])
    R = np.float32([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]) * s
    dst = (src - c) @ R.T + c + [tx, ty]
    dst += np.float32([[rnd.uniform(-6, 6), rnd.uniform(-6, 6)] for _ in range(4)])  # perspectiva leve
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    fondo = int(rnd.uniform(8, 35))
    out = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(fondo, fondo, fondo + 2)).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # exposición y balance de blancos (temperatura de la luz LED)
    out = out * rnd.uniform(0.82, 1.18) + rnd.uniform(-15, 15)
    out *= np.array([rnd.uniform(0.9, 1.1), rnd.uniform(0.96, 1.04), rnd.uniform(0.9, 1.1)], np.float32)
    # degradado de iluminación y viñeta del lente
    gx, gy = rnd.uniform(-0.2, 0.2), rnd.uniform(-0.2, 0.2)
    luz = 1 + gx * (xx / W - 0.5) + gy * (yy / H - 0.5)
    luz *= 1 - rnd.uniform(0, 0.22) * (((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) / 0.5)
    out *= luz[..., None]
    # reflejo del LED sobre la máscara de soldadura
    if rnd.random() < 0.45:
        hx, hy = rnd.uniform(0.15, 0.85) * W, rnd.uniform(0.15, 0.85) * H
        sx, sy = rnd.uniform(40, 120), rnd.uniform(30, 90)
        out += (rnd.uniform(15, 45) * np.exp(-(((xx - hx) / sx) ** 2 + ((yy - hy) / sy) ** 2)))[..., None]
    # sombra suave (brazo del soporte o mano)
    if rnd.random() < 0.25:
        borde = rnd.choice(["x", "y"])
        pos = rnd.uniform(0.0, 0.3) if rnd.random() < 0.5 else rnd.uniform(0.7, 1.0)
        t = (xx / W if borde == "x" else yy / H)
        lado = 1 if pos < 0.5 else -1
        sombra = 1 / (1 + np.exp(-lado * (pos - t) * 25))
        out *= (1 - rnd.uniform(0.15, 0.3) * sombra)[..., None]
    # ruido del sensor
    out += np.random.default_rng(rnd.randrange(1 << 30)).normal(0, rnd.uniform(1.5, 5), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # enfoque: desenfoque leve o ligero movimiento
    r = rnd.random()
    if r < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    elif r < 0.35:
        k = np.zeros((5, 5), np.float32)
        k[2, :] = 1 / 5
        out = cv2.filter2D(out, -1, cv2.warpAffine(k, cv2.getRotationMatrix2D((2, 2), rnd.uniform(0, 180), 1), (5, 5)))
    elif r < 0.55:  # enfoque/nitidez del procesamiento del celular
        out = cv2.addWeighted(out, 1.4, cv2.GaussianBlur(out, (0, 0), 1.2), -0.4, 0)
    return out, M


def transformar_caja(caja, M):
    x0, y0, x1, y1 = caja
    p = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), M)[0]
    return [float(max(0, p[:, 0].min())), float(max(0, p[:, 1].min())),
            float(min(W, p[:, 0].max())), float(min(H, p[:, 1].max()))]


def se_traslapa(a, b, gap=8):
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])


# ------------------------------------------------------------------ main
def generar(n=1500, p_ok=0.22, seed=7):
    rnd = random.Random(seed)
    base, comps = cargar_base()
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "referencias"))
    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT, "images", s))
        os.makedirs(os.path.join(OUT, "labels", s))
    cv2.imwrite(os.path.join(OUT, "referencias", f"{PARTE}.png"), base)

    anot = []
    for i in range(n):
        split = "train" if i < n * 0.7 else ("val" if i < n * 0.85 else "test")
        img = base.copy()
        k = 0 if rnd.random() < p_ok else rnd.choice([1, 1, 1, 2, 2, 3])
        defectos, usados, intentos = [], [], 0
        while len(defectos) < k and intentos < 60:
            intentos += 1
            clase = rnd.choice(CLASES)
            cand = [c for c in comps if c["tipo"] in APLICA[clase]]
            c = rnd.choice(cand)
            caja_c = c["caja"]
            if any(se_traslapa(caja_c, u, 14) for u in usados):
                continue
            caja = defecto(img, c, clase, rnd)
            caja = [round(max(0, caja[0]), 1), round(max(0, caja[1]), 1), round(min(W, caja[2]), 1), round(min(H, caja[3]), 1)]
            usados.append(union(caja_c, caja))
            defectos.append({"clase": clase, "componente": c["id"], "caja_ref": caja})
        foto, M = simular_foto(img, rnd)
        name = f"{PARTE}_{i:03d}"
        cv2.imwrite(os.path.join(OUT, "images", split, name + ".jpg"), foto,
                    [cv2.IMWRITE_JPEG_QUALITY, rnd.randint(78, 93)])
        lines = []
        for d in defectos:
            d["caja_foto"] = [round(v, 1) for v in transformar_caja(d["caja_ref"], M)]
            x0, y0, x1, y1 = d["caja_foto"]
            lines.append(f"{CLASES.index(d['clase'])} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        with open(os.path.join(OUT, "labels", split, name + ".txt"), "w") as f:
            f.write("\n".join(lines))
        anot.append({"archivo": f"images/{split}/{name}.jpg", "parte": PARTE, "split": split,
                     "defectos": defectos, "homografia_ref_a_foto": np.round(M, 6).tolist()})
    json.dump({"parte": PARTE, "clases": CLASES, "tamano": [W, H], "imagenes": anot},
              open(os.path.join(OUT, "anotaciones.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "data.yaml"), "w") as f:
        f.write("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"nc: {len(CLASES)}\nnames: {CLASES}\n")
    n_def = sum(len(a["defectos"]) for a in anot)
    print(f"Dataset real generado en {OUT}: {n} imágenes, {n_def} defectos.")
    print({c: sum(d["clase"] == c for a in anot for d in a["defectos"]) for c in CLASES})


if __name__ == "__main__":
    generar()

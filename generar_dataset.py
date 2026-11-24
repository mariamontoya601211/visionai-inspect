"""Genera el dataset sintético de PCBs ensambladas para VisionAI Inspect.

Para cada número de parte crea:
  - una imagen de referencia ("golden board") sin defectos
  - muchas imágenes de inspección: la misma placa con 0-3 defectos inyectados
    y variaciones de foto (posición, giro, luz, color, ruido, desenfoque).

Clases de defecto (las del Entregable 3):
  faltante, desplazado, orientacion, soldadura, danado

Salida (carpeta dataset/):
  referencias/<PARTE>.png
  images/<split>/<PARTE>_<n>.jpg
  labels/<split>/<PARTE>_<n>.txt         (formato YOLO, por si se quiere entrenar YOLOv8)
  anotaciones.json                       (cajas en coordenadas de la referencia y de la foto)
  data.yaml

Uso:  python generar_dataset.py            (≈ 1-2 min)
"""
import json
import math
import os
import random
import shutil
import sys

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE_DIR, "dataset")
W, H = 960, 640

CLASES = ["faltante", "desplazado", "orientacion", "soldadura", "danado"]

PARTES = {
    #  nombre      color máscara       color pista        n comps  semilla
    "PCB-A100": ((38, 105, 30), (60, 150, 55), 26, 11),
    "PCB-B200": ((120, 60, 20), (165, 95, 45), 30, 22),      # máscara azul (BGR)
    "PCB-C300": ((30, 80, 25), (55, 125, 45), 34, 33),
    "PCB-D400": ((30, 30, 32), (60, 60, 64), 28, 44),        # máscara negra
}

SILVER = (190, 192, 196)
PAD = (165, 175, 185)
BLACK = (32, 32, 35)
WHITE = (235, 238, 240)

# tamaños (w, h) en coordenadas locales, ángulo 0 = horizontal
TIPOS = {
    "resistor": dict(w=30, h=15, polar=False),
    "capacitor": dict(w=30, h=15, polar=False),
    "diodo": dict(w=34, h=17, polar=True),
    "led": dict(w=28, h=16, polar=True),
    "electrolitico": dict(w=44, h=44, polar=True),
    "ic8": dict(w=52, h=40, polar=True),
    "ic14": dict(w=78, h=40, polar=True),
    "qfp": dict(w=64, h=64, polar=True),
}
PESOS = {"resistor": 6, "capacitor": 5, "diodo": 2, "led": 2, "electrolitico": 1.5,
         "ic8": 1.5, "ic14": 1, "qfp": 0.6}


# ------------------------------------------------------------------ geometría
def _rot(pts, cx, cy, ang):
    a = math.radians(ang)
    c, s = math.cos(a), math.sin(a)
    out = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]
    return np.array(out, dtype=np.float32)


def _rect(cx, cy, ang, x0, y0, x1, y1):
    return _rot([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], cx, cy, ang)


def _fill(img, poly, color):
    cv2.fillPoly(img, [np.round(poly * 4).astype(np.int32)], color, lineType=cv2.LINE_AA, shift=2)


def _circle(img, cx, cy, ang, lx, ly, r, color):
    p = _rot([(lx, ly)], cx, cy, ang)[0]
    cv2.circle(img, (int(round(p[0] * 4)), int(round(p[1] * 4))), int(r * 4), color, -1,
               lineType=cv2.LINE_AA, shift=2)


# ------------------------------------------------------------------ componentes
def pads_de(c):
    """Rectángulos locales de los pads (fijos en la placa)."""
    t, w, h = c["tipo"], c["w"], c["h"]
    if t in ("resistor", "capacitor", "diodo", "led"):
        return [(-w / 2 - 4, -h / 2 - 3, -w / 2 + 8, h / 2 + 3), (w / 2 - 8, -h / 2 - 3, w / 2 + 4, h / 2 + 3)]
    if t == "electrolitico":
        return [(-w / 2 - 8, -6, -w / 2 + 6, 6), (w / 2 - 6, -6, w / 2 + 8, 6)]
    if t in ("ic8", "ic14"):
        n = 4 if t == "ic8" else 7
        pitch = (w - 12) / (n - 1)
        out = []
        for i in range(n):
            x = -w / 2 + 6 + i * pitch
            out += [(x - 3.5, -h / 2 - 11, x + 3.5, -h / 2 + 1), (x - 3.5, h / 2 - 1, x + 3.5, h / 2 + 11)]
        return out
    if t == "qfp":
        n, out = 8, []
        pitch = (w - 14) / (n - 1)
        for i in range(n):
            d = -w / 2 + 7 + i * pitch
            out += [(d - 2.5, -h / 2 - 10, d + 2.5, -h / 2 + 1), (d - 2.5, h / 2 - 1, d + 2.5, h / 2 + 10),
                    (-w / 2 - 10, d - 2.5, -w / 2 + 1, d + 2.5), (w / 2 - 1, d - 2.5, w / 2 + 10, d + 2.5)]
        return out
    return []


def dibujar_componente(img, c):
    t, cx, cy, a, w, h = c["tipo"], c["x"], c["y"], c["ang"], c["w"], c["h"]
    if t in ("resistor", "capacitor"):
        _fill(img, _rect(cx, cy, a, -w / 2, -h / 2, w / 2, h / 2), SILVER)
        body = BLACK if t == "resistor" else (90, 130, 170)
        _fill(img, _rect(cx, cy, a, -w / 2 + 6, -h / 2, w / 2 - 6, h / 2), body)
        if t == "resistor":
            _fill(img, _rect(cx, cy, a, -6, -2, 6, 2), (200, 200, 200))
    elif t in ("diodo", "led"):
        _fill(img, _rect(cx, cy, a, -w / 2, -h / 2 + 2, w / 2, h / 2 - 2), SILVER)
        body = BLACK if t == "diodo" else (220, 228, 225)
        _fill(img, _rect(cx, cy, a, -w / 2 + 5, -h / 2, w / 2 - 5, h / 2), body)
        mark = WHITE if t == "diodo" else (60, 170, 60)
        _fill(img, _rect(cx, cy, a, w / 2 - 12, -h / 2, w / 2 - 6, h / 2), mark)
    elif t == "electrolitico":
        _fill(img, _rect(cx, cy, a, -w / 2, -h / 2, w / 2, h / 2), (45, 45, 48))
        _circle(img, cx, cy, a, 0, 0, w / 2 - 3, (205, 205, 210))
        # franja de polaridad (sector oscuro)
        cv2.ellipse(img, (int(cx * 4), int(cy * 4)), (int((w / 2 - 3) * 4),) * 2, a, 200, 340,
                    (60, 50, 40), -1, cv2.LINE_AA, 2)
        _circle(img, cx, cy, a, 0, 0, 6, (150, 150, 155))
    elif t in ("ic8", "ic14", "qfp"):
        for (x0, y0, x1, y1) in pads_de(c):  # patas
            sx, sy = (x0 + x1) / 2, (y0 + y1) / 2
            if abs(y1 - y0) > abs(x1 - x0):
                _fill(img, _rect(cx, cy, a, sx - 2, sy - 4.5, sx + 2, sy + 4.5), SILVER)
            else:
                _fill(img, _rect(cx, cy, a, sx - 4.5, sy - 2, sx + 4.5, sy + 2), SILVER)
        _fill(img, _rect(cx, cy, a, -w / 2, -h / 2, w / 2, h / 2), (38, 38, 42))
        _circle(img, cx, cy, a, -w / 2 + 8, -h / 2 + 8, 3.5, (120, 120, 125))  # pin 1
        _fill(img, _rect(cx, cy, a, -w / 4, -3, w / 4, 3), (75, 75, 80))       # texto del chip


def radio(c):
    return math.hypot(c["w"], c["h"]) / 2 + 12


def caja_componente(c, extra=6):
    pts = []
    for (x0, y0, x1, y1) in pads_de(c) + [(-c["w"] / 2, -c["h"] / 2, c["w"] / 2, c["h"] / 2)]:
        pts.append(_rect(c["x"], c["y"], c["ang"], x0, y0, x1, y1))
    p = np.concatenate(pts)
    return [float(p[:, 0].min() - extra), float(p[:, 1].min() - extra),
            float(p[:, 0].max() + extra), float(p[:, 1].max() + extra)]


# ------------------------------------------------------------------ placa
def disenar_placa(parte):
    mask, trace, n, seed = PARTES[parte]
    rnd = random.Random(seed)
    comps, intentos = [], 0
    tipos, pesos = list(PESOS), list(PESOS.values())
    while len(comps) < n and intentos < 5000:
        intentos += 1
        t = rnd.choices(tipos, pesos)[0]
        d = TIPOS[t]
        c = {"tipo": t, "w": d["w"], "h": d["h"], "polar": d["polar"], "ang": rnd.choice([0, 90, 180, 270]),
             "x": rnd.uniform(70, W - 70), "y": rnd.uniform(70, H - 70)}
        if all(math.hypot(c["x"] - o["x"], c["y"] - o["y"]) > radio(c) + radio(o) + 4 for o in comps):
            c["ref"] = {"resistor": "R", "capacitor": "C", "diodo": "D", "led": "LED", "electrolitico": "C",
                        "ic8": "U", "ic14": "U", "qfp": "U"}[t] + str(len(comps) + 1)
            comps.append(c)
    # pistas
    pistas = []
    for _ in range(int(n * 1.4)):
        a, b = rnd.sample(comps, 2)
        mid = (b["x"], a["y"]) if rnd.random() < .5 else (a["x"], b["y"])
        pistas.append([(a["x"], a["y"]), mid, (b["x"], b["y"])])
    return {"parte": parte, "mask": mask, "trace": trace, "comps": comps, "pistas": pistas, "seed": seed}


def render_base(d):
    rnd = np.random.default_rng(d["seed"])
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = d["mask"]
    tex = rnd.normal(0, 4, (H // 8, W // 8, 1)).astype(np.float32)
    tex = cv2.resize(tex, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    img = np.clip(img.astype(np.float32) + tex, 0, 255).astype(np.uint8)
    for p in d["pistas"]:
        pts = np.array(p, np.int32)
        cv2.polylines(img, [pts], False, d["trace"], 4, cv2.LINE_AA)
    for (x, y) in [(30, 30), (W - 30, 30), (30, H - 30), (W - 30, H - 30)]:
        cv2.circle(img, (x, y), 14, (180, 185, 190), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 8, (25, 25, 25), -1, cv2.LINE_AA)
    for c in d["comps"]:
        x0, y0, x1, y1 = caja_componente(c, 4)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, c["ref"], (int(x0), int(y0) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, WHITE, 1, cv2.LINE_AA)
        for pd in pads_de(c):
            _fill(img, _rect(c["x"], c["y"], c["ang"], *pd), PAD)
    cv2.putText(img, d["parte"] + " REV1", (60, H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    return img


def render(d, comps, extras=()):
    img = render_base(d)
    for c in comps:
        if not c.get("faltante"):
            dibujar_componente(img, c)
    for f in extras:
        f(img)
    return img


# ------------------------------------------------------------------ defectos
def _blob(img, cx, cy, r, color, rnd):
    pts = []
    for k in range(10):
        a = 2 * math.pi * k / 10
        rr = r * rnd.uniform(0.6, 1.2)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a) * rnd.uniform(.6, 1)))
    _fill(img, np.array(pts, np.float32), color)


def inyectar(comps, clase, rnd):
    """Modifica la lista de componentes; devuelve (comps, extra_draw, caja) o None."""
    idx = rnd.randrange(len(comps))
    c = dict(comps[idx])
    if clase == "faltante":
        c["faltante"] = True
        caja = caja_componente(c)
        extra = None
        if rnd.random() < 0.5:  # restos de soldadura en los pads
            def extra(img, c=c, s=rnd.random()):
                r2 = random.Random(s)
                for pd in pads_de(c)[:2]:
                    p = _rect(c["x"], c["y"], c["ang"], *pd).mean(0)
                    _blob(img, p[0], p[1], 3.5, (215, 215, 220), r2)
    elif clase == "desplazado":
        old = caja_componente(c)
        ang = rnd.uniform(10, 25) * rnd.choice([-1, 1]) if rnd.random() < 0.5 else 0
        dx = rnd.uniform(7, 14) * rnd.choice([-1, 1])
        dy = rnd.uniform(0, 8) * rnd.choice([-1, 1])
        if ang == 0 and rnd.random() < .5:
            dx, dy = dy, dx
        c.update(x=c["x"] + dx, y=c["y"] + dy, ang=c["ang"] + ang)
        new = caja_componente(c)
        caja = [min(old[0], new[0]), min(old[1], new[1]), max(old[2], new[2]), max(old[3], new[3])]
        extra = None
    elif clase == "orientacion":
        polares = [i for i, o in enumerate(comps) if o["polar"]]
        if not polares:
            return None
        idx = rnd.choice(polares)
        c = dict(comps[idx])
        c["ang"] = c["ang"] + 180
        caja = caja_componente(c)
        extra = None
    elif clase == "soldadura":
        pads = pads_de(c)
        caja_c = caja_componente(c, 0)
        s = rnd.random()
        if len(pads) > 2 and rnd.random() < 0.7:  # puente entre patas de un IC
            i = rnd.randrange(0, len(pads) - 2)
            p1 = _rect(c["x"], c["y"], c["ang"], *pads[i]).mean(0)
            p2 = _rect(c["x"], c["y"], c["ang"], *pads[i + 2]).mean(0)
            def extra(img, p1=p1, p2=p2, s=s):
                r2 = random.Random(s)
                n = 6
                for k in range(n + 1):
                    q = p1 + (p2 - p1) * k / n
                    _blob(img, q[0], q[1], 4.5, (225, 226, 230), r2)
            pts = np.array([p1, p2])
        else:  # exceso de soldadura / bola de soldadura
            pd = rnd.choice(pads)
            p = _rect(c["x"], c["y"], c["ang"], *pd).mean(0)
            off = np.array([rnd.uniform(-6, 6), rnd.uniform(-6, 6)])
            q = p + off
            r = rnd.uniform(6, 10)
            def extra(img, q=q, r=r, s=s):
                _blob(img, q[0], q[1], r, (228, 230, 234), random.Random(s))
                cv2.circle(img, (int(q[0] - r / 3), int(q[1] - r / 3)), max(1, int(r / 4)), (255, 255, 255), -1)
            pts = np.array([q - r, q + r])
        caja = [float(pts[:, 0].min() - 10), float(pts[:, 1].min() - 10),
                float(pts[:, 0].max() + 10), float(pts[:, 1].max() + 10)]
        caja = [max(caja[0], caja_c[0] - 15), max(caja[1], caja_c[1] - 15),
                min(caja[2], caja_c[2] + 15), min(caja[3], caja_c[3] + 15)]
        idx = None
    elif clase == "danado":
        s = rnd.random()
        modo = rnd.choice(["quemado", "grieta", "astillado"])
        def extra(img, c=c, s=s, modo=modo):
            r2 = random.Random(s)
            w, h = c["w"], c["h"]
            if modo == "quemado":
                lx, ly = r2.uniform(-w / 4, w / 4), r2.uniform(-h / 4, h / 4)
                p = _rot([(lx, ly)], c["x"], c["y"], c["ang"])[0]
                _blob(img, p[0], p[1], max(w, h) * .45, (25, 45, 70), r2)
                _blob(img, p[0], p[1], max(w, h) * .25, (15, 20, 30), r2)
            elif modo == "grieta":
                pts = []
                for k in range(6):
                    lx = -w / 2 + 3 + (w - 6) * k / 5
                    pts.append((lx, r2.uniform(-h / 2.5, h / 2.5)))
                p = _rot(pts, c["x"], c["y"], c["ang"]).astype(np.int32)
                cv2.polylines(img, [p], False, (175, 180, 185), 3, cv2.LINE_AA)
            else:
                sx, sy = r2.choice([-1, 1]), r2.choice([-1, 1])
                poly = _rot([(sx * w / 2, sy * h / 2), (sx * w / 2 - sx * w * .45, sy * h / 2),
                             (sx * w / 2, sy * h / 2 - sy * h * .6)], c["x"], c["y"], c["ang"])
                _fill(img, poly, (120, 130, 135))
        caja = caja_componente(c, 2)
        idx = None
    else:
        raise ValueError(clase)
    new = list(comps)
    if idx is not None:
        new[idx] = c
    return new, extra, [round(v, 1) for v in caja], (idx if idx is not None else comps.index(comps[0]))


# ------------------------------------------------------------------ foto (aumentos)
def foto(img, rnd):
    """Simula una foto con celular. Devuelve (imagen, matriz 2x3 ref->foto)."""
    ang = rnd.uniform(-3, 3)
    sc = rnd.uniform(0.97, 1.03)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
    M[:, 2] += [rnd.uniform(-18, 18), rnd.uniform(-14, 14)]
    border = tuple(int(v) for v in rnd.choice([(200, 200, 200), (90, 90, 90), (150, 160, 170)]))
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=border).astype(np.float32)
    # luz: brillo, contraste, temperatura de color y viñeta/gradiente
    out = out * rnd.uniform(0.8, 1.2) + rnd.uniform(-20, 20)
    out *= np.array([rnd.uniform(.9, 1.1), 1, rnd.uniform(.9, 1.1)], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = rnd.uniform(-.25, .25), rnd.uniform(-.25, .25)
    grad = 1 + gx * (xx / W - .5) + gy * (yy / H - .5)
    vig = 1 - rnd.uniform(0, .25) * (((xx / W - .5) ** 2 + (yy / H - .5) ** 2) / .5)
    out *= (grad * vig)[..., None]
    out += np.random.default_rng(rnd.randrange(1 << 30)).normal(0, rnd.uniform(2, 6), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    k = rnd.choice([0, 0, 3, 5])
    if k:
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out, M


def transformar_caja(caja, M):
    x0, y0, x1, y1 = caja
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], np.float32)
    p = pts @ M.T
    return [float(max(0, p[:, 0].min())), float(max(0, p[:, 1].min())),
            float(min(W, p[:, 0].max())), float(min(H, p[:, 1].max()))]


# ------------------------------------------------------------------ main
def generar(n_por_parte=200, p_ok=0.22, seed=2026):
    rnd = random.Random(seed)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "referencias"))
    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT, "images", s))
        os.makedirs(os.path.join(OUT, "labels", s))
    anot = []
    for parte in PARTES:
        d = disenar_placa(parte)
        ref = render(d, d["comps"])
        cv2.imwrite(os.path.join(OUT, "referencias", f"{parte}.png"), ref)
        for n in range(n_por_parte):
            split = "train" if n < n_por_parte * .7 else ("val" if n < n_por_parte * .85 else "test")
            comps, extras, defectos = list(d["comps"]), [], []
            usados = set()
            k = 0 if rnd.random() < p_ok else rnd.choice([1, 1, 2, 2, 3])
            while len(defectos) < k:
                clase = rnd.choice(CLASES)
                r = inyectar(comps, clase, rnd)
                if r is None:
                    continue
                new, extra, caja, _ = r
                # evitar defectos encimados
                if any(not (caja[2] < u[0] or caja[0] > u[2] or caja[3] < u[1] or caja[1] > u[3]) for u in usados):
                    continue
                comps = new
                if extra:
                    extras.append(extra)
                usados.add(tuple(caja))
                defectos.append({"clase": clase, "caja_ref": caja})
            img = render(d, comps, extras)
            ph, M = foto(img, rnd)
            name = f"{parte}_{n:03d}"
            cv2.imwrite(os.path.join(OUT, "images", split, name + ".jpg"), ph, [cv2.IMWRITE_JPEG_QUALITY, 90])
            lines = []
            for df in defectos:
                df["caja_foto"] = [round(v, 1) for v in transformar_caja(df["caja_ref"], M)]
                x0, y0, x1, y1 = df["caja_foto"]
                lines.append(f"{CLASES.index(df['clase'])} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} "
                             f"{(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
            with open(os.path.join(OUT, "labels", split, name + ".txt"), "w") as f:
                f.write("\n".join(lines))
            anot.append({"archivo": f"images/{split}/{name}.jpg", "parte": parte, "split": split,
                         "defectos": defectos, "M": M.round(5).tolist()})
        print(f"  {parte}: {n_por_parte} imágenes", flush=True)
    with open(os.path.join(OUT, "anotaciones.json"), "w") as f:
        json.dump({"clases": CLASES, "imagenes": anot}, f, ensure_ascii=False)
    with open(os.path.join(OUT, "data.yaml"), "w") as f:
        f.write("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"nc: {len(CLASES)}\nnames: {CLASES}\n")
    print(f"Listo: {len(anot)} imágenes en {OUT}")


if __name__ == "__main__":
    generar(int(sys.argv[1]) if len(sys.argv) > 1 else 200)

"""Motor de visión de VisionAI Inspect (lo usan el entrenamiento y la app).

Pasos (F05 del Entregable 3):
  1. Alinear la foto con la imagen de referencia del número de parte (ECC afín).
  2. Corregir luz/color y calcular la diferencia contra la referencia.
  3. Encontrar zonas candidatas (regiones que cambiaron).
  4. Extraer características de cada zona (parche de referencia, parche inspeccionado, diferencia).
  5. La red neuronal clasifica cada zona: defecto (5 tipos) o "ruido" (falsa alarma).
"""
import cv2
import numpy as np

W, H = 960, 640
PATCH = 24
CLASES_DEFECTO = ["faltante", "desplazado", "orientacion", "soldadura", "danado"]
CLASES_MODELO = CLASES_DEFECTO + ["ruido"]


# ------------------------------------------------------------------ 1. alineación
def _homografia_orb(g_ref, g_img):
    """Estimación inicial robusta con puntos clave (sirve si la foto se tomó con otro encuadre)."""
    s = 0.5
    r = cv2.resize(g_ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    i = cv2.resize(g_img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(3000)
    k1, d1 = orb.detectAndCompute(r, None)
    k2, d2 = orb.detectAndCompute(i, None)
    if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    buenos = [a for a, *b in m if b and a.distance < 0.75 * b[0].distance]
    if len(buenos) < 30:
        return None
    p1 = np.float32([k1[a.queryIdx].pt for a in buenos]) / s
    p2 = np.float32([k2[a.trainIdx].pt for a in buenos]) / s
    Hm, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    if Hm is None or inl is None or inl.sum() < 25:
        return None
    return Hm.astype(np.float32)


def _escala(Hm, s):
    S = np.diag([s, s, 1]).astype(np.float32)
    return S @ Hm @ np.linalg.inv(S)


def alinear(ref, img):
    """Alinea la foto con la referencia (ORB + ECC con homografía, corrige giro, escala y perspectiva).
    Devuelve (imagen alineada, máscara válida, correlación)."""
    img = cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    g_ref = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    g_img = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)

    def ecc(Hm, s, modo):
        r = cv2.resize(g_ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
        i = cv2.resize(g_img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
        w = _escala(Hm, s)
        if modo == cv2.MOTION_AFFINE:
            w = (w / w[2, 2])[:2].astype(np.float32)
        c, w = cv2.findTransformECC(r, i, w, modo, crit, None, 5)
        if w.shape[0] == 2:
            w = np.vstack([w, [0, 0, 1]]).astype(np.float32)
        return float(c), _escala(w, 1 / s)

    candidatos_ini = [np.eye(3, dtype=np.float32)]
    h_orb = _homografia_orb(g_ref, g_img)
    if h_orb is not None:
        candidatos_ini.insert(0, h_orb)
    mejor = None
    for H0 in candidatos_ini:
        try:
            c, Hm = ecc(H0, 0.25, cv2.MOTION_AFFINE)
            try:
                c, Hm = ecc(Hm, 0.5, cv2.MOTION_HOMOGRAPHY)
            except cv2.error:
                pass
        except cv2.error:
            continue
        if mejor is None or c > mejor[0]:
            mejor = (c, Hm)
        if c > 0.9:
            break
    if mejor is None:
        return None, None, -1.0
    corr, Hm = mejor
    h, wd = ref.shape[:2]
    al = cv2.warpPerspective(img, Hm, (wd, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), Hm, (wd, h),
                               flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
    return al, mask, float(corr)


# ------------------------------------------------------------------ 2-3. diferencia y candidatos
def corregir_luz(ref, al, mask=None, gy=4, gx=6):
    """Iguala la luz de la foto a la referencia.
    1) Corrige sombras/viñeta: ganancia por zonas (mediana) suavizada.
    2) Iguala tono y color: igualación de histograma por canal (corrige brillo, contraste y saturación)."""
    h, w = ref.shape[:2]
    r = ref.astype(np.float32)
    a = al.astype(np.float32)
    m = np.ones((h, w), bool) if mask is None else mask > 0
    G = np.ones((gy, gx, 3), np.float32)
    for i in range(gy):
        for j in range(gx):
            ys = slice(i * h // gy, (i + 1) * h // gy)
            xs = slice(j * w // gx, (j + 1) * w // gx)
            mm = m[ys, xs]
            if mm.sum() < 500:
                continue
            for ch in range(3):
                mr = np.median(r[ys, xs, ch][mm])
                ma = np.median(a[ys, xs, ch][mm])
                if mr > 5:
                    G[i, j, ch] = np.clip(ma / mr, 0.4, 2.5)
    # normaliza para que la ganancia promedio sea 1 (el tono global lo corrige el paso 2)
    G /= G.reshape(-1, 3).mean(0)
    Gm = cv2.resize(cv2.GaussianBlur(G, (3, 3), 0), (w, h), interpolation=cv2.INTER_CUBIC)
    a = a / np.maximum(Gm, 0.2)
    out = np.empty_like(a)
    q = np.linspace(0, 100, 257)
    for ch in range(3):
        src = np.percentile(a[..., ch][m], q)
        dst = np.percentile(r[..., ch][m], q)
        src = np.maximum.accumulate(src + np.arange(257) * 1e-4)
        out[..., ch] = np.interp(a[..., ch], src, dst)
    return np.clip(out, 0, 255).astype(np.uint8)


def mapa_diferencia(ref, al, mask):
    al = corregir_luz(ref, al, mask)
    # Comparación con tolerancia de ±1 px: para cada píxel se toma el desplazamiento de la
    # referencia que mejor coincide, así los bordes y el desenfoque no cuentan como defecto.
    r = cv2.GaussianBlur(ref, (3, 3), 0).astype(np.int16)
    a = cv2.GaussianBlur(al, (3, 3), 0).astype(np.int16)
    t = 1
    rp = np.pad(r, ((t, t), (t, t), (0, 0)), mode="edge")
    h, w = r.shape[:2]
    d = np.full((h, w), 255, np.int16)
    for dy in range(-t, t + 1):
        for dx in range(-t, t + 1):
            rs = rp[t + dy:t + dy + h, t + dx:t + dx + w]
            d = np.minimum(d, np.abs(a - rs).max(axis=2))
    d = d.astype(np.uint8)
    d[mask == 0] = 0
    return d, al


def candidatos(diff, umbral=45, area_min=30):
    b = (diff > umbral).astype(np.uint8) * 255
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    b = cv2.dilate(b, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(b)
    cajas = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < area_min + 80:  # +80 por la dilatación
            continue
        cajas.append([x + 4, y + 4, x + w - 4, y + h - 4])
    return _fusionar(cajas)


def _fusionar(cajas, gap=10):
    cajas = [list(c) for c in cajas]
    cambio = True
    while cambio:
        cambio = False
        for i in range(len(cajas)):
            for j in range(i + 1, len(cajas)):
                a, b = cajas[i], cajas[j]
                if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                    cajas[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    cajas.pop(j)
                    cambio = True
                    break
            if cambio:
                break
    return cajas


# ------------------------------------------------------------------ 4. características
def _parche(img, c, pad):
    x0, y0, x1, y1 = c
    h, w = img.shape[:2]
    x0, y0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    x1, y1 = min(w, int(x1 + pad)), min(h, int(y1 + pad))
    return img[y0:y1, x0:x1]


def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def _gris(p, n=PATCH):
    return cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)


def _pistas_geometricas(ref, al, c):
    """Señales que distinguen faltante / desplazado / orientación:
    - parecido directo, girado 180° y girado 90° entre la referencia y la foto,
    - mejor coincidencia de la referencia dentro de una ventana más grande (desplazamiento),
    - cuánto 'fondo de tarjeta' aparece donde antes había componente."""
    pr, pa = _parche(ref, c, 2), _parche(al, c, 2)
    if pr.size == 0 or pa.size == 0 or min(pr.shape[:2]) < 2:
        return [0.0] * 11
    gr, ga = _gris(pr, 32), _gris(pa, 32)
    n0 = _ncc(gr, ga)
    n180 = _ncc(np.rot90(gr, 2), ga)
    n90 = max(_ncc(np.rot90(gr, 1), ga), _ncc(np.rot90(gr, 3), ga))
    # desplazamiento: busca la referencia dentro de la foto con margen
    t0, b0 = _parche(ref, c, 0), _parche(al, c, 14)
    best, dx, dy = n0, 0.0, 0.0
    t = cv2.cvtColor(t0, cv2.COLOR_BGR2GRAY) if t0.size else np.zeros((0, 0), np.uint8)
    big = cv2.cvtColor(b0, cv2.COLOR_BGR2GRAY) if b0.size else np.zeros((0, 0), np.uint8)
    if t.shape[0] >= 6 and t.shape[1] >= 6 and big.shape[0] > t.shape[0] and big.shape[1] > t.shape[1]:
        res = cv2.matchTemplate(big, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        best = float(mx)
        dx = (loc[0] - (big.shape[1] - t.shape[1]) / 2) / 14
        dy = (loc[1] - (big.shape[0] - t.shape[0]) / 2) / 14
    # color de la tarjeta = mediana del anillo exterior de la referencia
    anillo = _parche(ref, c, 10).reshape(-1, 3).astype(np.float32)
    fondo = np.median(anillo, 0)
    def frac_fondo(p):
        d = np.abs(p.reshape(-1, 3).astype(np.float32) - fondo).max(1)
        return float((d < 35).mean())
    fr, fa = frac_fondo(pr), frac_fondo(pa)
    return [n0, n180, n90, n180 - n0, best, best - n0, abs(dx), abs(dy), fr, fa, fa - fr]


def caracteristicas(ref, al, diff, c):
    pr = _parche(ref, c, 6)
    pa = _parche(al, c, 6)
    pd = _parche(diff, c, 6)
    f = []
    for p in (pr, pa):
        g = cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (PATCH, PATCH), interpolation=cv2.INTER_AREA)
        f.append(g.flatten() / 255.0)
        hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        f.append(np.concatenate([hsv.mean(0) / 255, hsv.std(0) / 128,
                                 np.histogram(hsv[:, 2], 8, (0, 256))[0] / len(hsv),
                                 np.histogram(hsv[:, 1], 8, (0, 256))[0] / len(hsv)]))
    dg = cv2.resize(pd, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    f.append(dg.flatten() / 255.0)
    dif_color = (pa.astype(np.float32) - pr.astype(np.float32)).reshape(-1, 3)
    w, h = c[2] - c[0], c[3] - c[1]
    f.append(np.concatenate([dif_color.mean(0) / 128, np.abs(dif_color).mean(0) / 128,
                             [w / 100, h / 100, (w * h) / 10000, w / max(h, 1) / 4,
                              (pd > 45).mean(), pd.mean() / 255, pd.max() / 255]]))
    f.append(np.array(_pistas_geometricas(ref, al, c), np.float32) * 3)
    return np.concatenate(f).astype(np.float32)


# ------------------------------------------------------------------ 5. red neuronal (inferencia en numpy)
class Modelo:
    """Ensamble de redes neuronales MLP entrenadas con scikit-learn.
    Los pesos se guardan en .npz y la inferencia se hace en numpy (sin depender de versiones)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.mean, self.scale = z["mean"], z["scale"]
        self.clases = [str(c) for c in z["clases"]]
        self.version = str(z["version"])
        self.umbral_dif = float(z["umbral_dif"])
        self.redes = []
        n_mod = int(z["n_modelos"]) if "n_modelos" in z.files else 1
        for m in range(n_mod):
            pre = f"m{m}_" if "n_modelos" in z.files else ""
            n = int(z[f"{pre}n_capas"]) if f"{pre}n_capas" in z.files else int(z["n_capas"])
            self.redes.append(([z[f"{pre}W{i}"] for i in range(n)], [z[f"{pre}b{i}"] for i in range(n)]))

    @staticmethod
    def _forward(a, W, b):
        for i, (w, bb) in enumerate(zip(W, b)):
            a = a @ w + bb
            if i < len(W) - 1:
                a = np.maximum(a, 0)
        a = a - a.max(1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(1, keepdims=True)

    def proba(self, X):
        a = (np.atleast_2d(X) - self.mean) / self.scale
        return np.mean([self._forward(a, W, b) for W, b in self.redes], axis=0)


def analizar(ref, img, modelo, umbral_dif=45):
    """Devuelve dict con alineada, máscara, correlación y una lista de zonas con probabilidades."""
    al, mask, corr = alinear(ref, img)
    if al is None:
        return {"ok": False, "motivo": "No se pudo alinear la imagen con la referencia.", "corr": corr}
    diff, al_c = mapa_diferencia(ref, al, mask)
    cajas = candidatos(diff, umbral_dif)
    zonas = []
    area_cambio = float((diff > umbral_dif).mean())
    if cajas and modelo is not None:
        X = np.stack([caracteristicas(ref, al_c, diff, c) for c in cajas])
        P = modelo.proba(X)
        for c, p in zip(cajas, P):
            zonas.append({"caja": [int(v) for v in c], "proba": p})
    return {"ok": True, "alineada": al, "corr": corr, "cajas": cajas, "zonas": zonas,
            "area_cambio": area_cambio, "diff": diff, "ref_c": al_c}

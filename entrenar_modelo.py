"""Entrena la red neuronal de VisionAI Inspect con el dataset de generar_dataset.py.

  1. Para cada imagen: alinea con su referencia, calcula diferencias y obtiene zonas candidatas.
  2. Etiqueta cada zona con la clase del defecto que toca, o "ruido" si no corresponde a ninguno.
  3. Entrena un MLP (red neuronal) con train, ajusta con val y evalúa en test.
  4. Guarda models/visionai_pcb.npz y models/metricas.json

Uso:  python entrenar_modelo.py        (≈ 5-8 min)
Requiere además: scikit-learn
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import vision as V

BASE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(BASE, "dataset")
OUT = os.path.join(BASE, "models")
UMBRAL_DIF = 40
UMBRAL_CONF = 0.80
VERSION = "visionai-mlp-v1"

_refs = {}


def _ref(parte):
    if parte not in _refs:
        _refs[parte] = cv2.imread(os.path.join(DS, "referencias", f"{parte}.png"))
    return _refs[parte]


def coincide(c, g):
    ix = max(0, min(c[2], g[2]) - max(c[0], g[0]))
    iy = max(0, min(c[3], g[3]) - max(c[1], g[1]))
    inter = ix * iy
    ac = (c[2] - c[0]) * (c[3] - c[1])
    ag = (g[2] - g[0]) * (g[3] - g[1])
    return inter / max(min(ac, ag), 1), inter


def procesar(x):
    ref = _ref(x["parte"])
    img = cv2.imread(os.path.join(DS, x["archivo"]))
    r = V.analizar(ref, img, None, UMBRAL_DIF)
    feats, labels, cajas = [], [], []
    if not r["ok"]:
        return x["archivo"], feats, labels, cajas
    for c in r["cajas"]:
        best, lab = 0, "ruido"
        for d in x["defectos"]:
            frac, inter = coincide(c, d["caja_ref"])
            if frac >= 0.4 and inter > best:
                best, lab = inter, d["clase"]
        feats.append(V.caracteristicas(ref, r["ref_c"], r["diff"], c))
        labels.append(lab)
        cajas.append(c)
    return x["archivo"], feats, labels, cajas


def estado_imagen(clases, P, umbral):
    """Regla de negocio: Defectuoso / Revisión manual / Aprobado."""
    idx_r = clases.index("ruido")
    defectos = [p for p in P if int(np.argmax(p)) != idx_r]
    if not defectos:
        return "Aprobado"
    if any(p.max() >= umbral for p in defectos):
        return "Defectuoso"
    return "Revisión manual"


def main():
    t0 = time.time()
    anot = json.load(open(os.path.join(DS, "anotaciones.json")))["imagenes"]
    with ProcessPoolExecutor(max(1, os.cpu_count() or 1)) as ex:
        res = list(ex.map(procesar, anot, chunksize=8))
    print(f"Zonas extraídas en {time.time()-t0:.0f}s")
    por_archivo = {a: (f, l, c) for a, f, l, c in res}

    def juntar(split):
        X, y = [], []
        for x in anot:
            if x["split"] == split:
                f, l, _ = por_archivo[x["archivo"]]
                X += f
                y += l
        return np.array(X, np.float32), np.array(y)

    Xtr, ytr = juntar("train")
    Xva, yva = juntar("val")
    Xte, yte = juntar("test")
    print("zonas train/val/test:", len(ytr), len(yva), len(yte))
    print("clases train:", {c: int((ytr == c).sum()) for c in V.CLASES_MODELO})

    sc = StandardScaler().fit(Xtr)
    sc.scale_[sc.scale_ < 1e-6] = 1.0
    best = None
    for hidden, alpha in [((256, 64), 1e-3), ((128,), 1e-2), ((256, 128), 1e-2)]:
        m = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=400, early_stopping=True,
                          validation_fraction=0.15, n_iter_no_change=20, random_state=0)
        m.fit(sc.transform(Xtr), ytr)
        acc = (m.predict(sc.transform(Xva)) == yva).mean()
        print(f"  MLP {hidden} alpha={alpha}: exactitud val = {acc:.3f}")
        if best is None or acc > best[0]:
            best = (acc, m, hidden, alpha)
    _, m, hidden, alpha = best
    # reentrena con train+val usando la mejor configuración
    Xall, yall = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    sc = StandardScaler().fit(Xall)
    sc.scale_[sc.scale_ < 1e-6] = 1.0
    m = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=400, early_stopping=True,
                      validation_fraction=0.15, n_iter_no_change=20, random_state=0).fit(sc.transform(Xall), yall)

    # ---- guardar pesos en .npz (orden de clases = m.classes_)
    os.makedirs(OUT, exist_ok=True)
    clases = [str(c) for c in m.classes_]
    pesos = {f"W{i}": w.astype(np.float32) for i, w in enumerate(m.coefs_)}
    pesos.update({f"b{i}": b.astype(np.float32) for i, b in enumerate(m.intercepts_)})
    np.savez_compressed(os.path.join(OUT, "visionai_pcb.npz"), mean=sc.mean_.astype(np.float32),
                        scale=sc.scale_.astype(np.float32), n_capas=len(m.coefs_), clases=np.array(clases),
                        version=VERSION, umbral_dif=UMBRAL_DIF, **pesos)

    # ---- evaluación en test (con el motor numpy que usa la app)
    mod = V.Modelo(os.path.join(OUT, "visionai_pcb.npz"))
    Pte = mod.proba(Xte)
    pred = np.array([mod.clases[i] for i in Pte.argmax(1)])
    rep = classification_report(yte, pred, labels=V.CLASES_MODELO, output_dict=True, zero_division=0)
    print(classification_report(yte, pred, labels=V.CLASES_MODELO, zero_division=0))
    cm = confusion_matrix(yte, pred, labels=V.CLASES_MODELO)

    # nivel imagen
    reales, predichos, det_total, det_ok = [], [], 0, 0
    for x in anot:
        if x["split"] != "test":
            continue
        f, l, cj = por_archivo[x["archivo"]]
        P = mod.proba(np.array(f)) if f else np.zeros((0, len(mod.clases)))
        reales.append("Defectuoso" if x["defectos"] else "Aprobado")
        predichos.append(estado_imagen(mod.clases, P, UMBRAL_CONF))
        for d in x["defectos"]:
            det_total += 1
            for c, p in zip(cj, P):
                if coincide(c, d["caja_ref"])[0] >= 0.4 and mod.clases[int(p.argmax())] == d["clase"]:
                    det_ok += 1
                    break
    reales, predichos = np.array(reales), np.array(predichos)
    tabla = {r: {p: int(((reales == r) & (predichos == p)).sum())
                 for p in ["Aprobado", "Defectuoso", "Revisión manual"]} for r in ["Aprobado", "Defectuoso"]}
    exactitud_img = float((reales == predichos).mean())
    print("Nivel imagen (test):", json.dumps(tabla, ensure_ascii=False))
    print(f"Exactitud por imagen: {exactitud_img:.3f} | defectos localizados y bien clasificados: "
          f"{det_ok}/{det_total} = {det_ok/max(det_total,1):.3f}")

    met = {
        "version": VERSION, "arquitectura": f"MLP {hidden}, alpha={alpha}",
        "imagenes": {s: sum(1 for x in anot if x["split"] == s) for s in ("train", "val", "test")},
        "zonas_test": len(yte),
        "exactitud_zonas_test": float((pred == yte).mean()),
        "por_clase": {c: {k: round(rep[c][k], 3) for k in ("precision", "recall", "f1-score", "support")}
                      for c in V.CLASES_MODELO},
        "matriz_confusion": {"etiquetas": V.CLASES_MODELO, "valores": cm.tolist()},
        "nivel_imagen": {"exactitud": round(exactitud_img, 3), "tabla": tabla, "umbral": UMBRAL_CONF},
        "deteccion_defectos": {"correctos": det_ok, "total": det_total, "tasa": round(det_ok / max(det_total, 1), 3)},
    }
    json.dump(met, open(os.path.join(OUT, "metricas.json"), "w"), ensure_ascii=False, indent=2)
    print(f"Modelo guardado en models/ ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())

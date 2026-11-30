"""Reportes PDF de VisionAI Inspect (reportlab).

  reporte_inspeccion(...)  → evidencia de una inspección (todos los planes)
  reporte_lote(...)        → certificado de calidad por lote (plan Premium)
"""
import io
import os
from collections import Counter
from datetime import datetime

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

AZUL = colors.HexColor("#1e3a8a")
AZUL_CLARO = colors.HexColor("#e8eefc")
GRIS = colors.HexColor("#64748b")
BORDE = colors.HexColor("#cbd5e1")
COLOR_RES = {"Aprobado": colors.HexColor("#15803d"), "Defectuoso": colors.HexColor("#b91c1c"),
             "Revisión manual": colors.HexColor("#b45309")}

_ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=_ss["Title"], fontName="Helvetica-Bold", fontSize=17, textColor=AZUL,
                    alignment=TA_LEFT, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=_ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=AZUL,
                    spaceBefore=10, spaceAfter=4)
TXT = ParagraphStyle("txt", parent=_ss["Normal"], fontName="Helvetica", fontSize=9, leading=12)
PEQ = ParagraphStyle("peq", parent=TXT, fontSize=7.5, leading=9.5, textColor=GRIS)


def _fmt_conf(c):
    return "—" if c is None else f"{c * 100:.1f}%"


def _encabezado(canvas, doc):
    canvas.saveState()
    w, h = letter
    canvas.setFillColor(AZUL)
    canvas.rect(0, h - 1.1 * cm, w, 1.1 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(1.6 * cm, h - 0.72 * cm, "VisionAI Inspect · PCB Edition")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(w - 1.6 * cm, h - 0.72 * cm, "Inspección visual automatizada con IA")
    canvas.setFillColor(GRIS)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(1.6 * cm, 1.0 * cm, f"Generado el {datetime.now():%d/%m/%Y %H:%M}")
    canvas.drawRightString(w - 1.6 * cm, 1.0 * cm, f"Página {doc.page}")
    canvas.restoreState()


def _tabla_kv(filas, anchos=(4.2 * cm, 12.6 * cm)):
    t = Table([[Paragraph(f"<b>{k}</b>", TXT), Paragraph(str(v), TXT)] for k, v in filas], colWidths=anchos)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), AZUL_CLARO),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _img(path, ancho):
    if not path or not os.path.exists(path):
        return Paragraph("Imagen no disponible", PEQ)
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    return Image(path, width=ancho, height=ancho * h / w)


def _resultado(res):
    col = COLOR_RES.get(res, GRIS)
    return Paragraph(f'<font color="{col.hexval()}"><b>{res.upper()}</b></font>', TXT)


def reporte_inspeccion(r, detecciones, revisiones=(), empresa=""):
    """r: dict de la inspección (con 'usuario'). Devuelve bytes del PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.6 * cm, title=f"Inspección INS-{r['id']:04d}")
    el = [Paragraph(f"Reporte de inspección INS-{r['id']:04d}", H1),
          Paragraph("Evidencia digital generada por el modelo de visión computacional.", PEQ), Spacer(1, 8)]
    el.append(_tabla_kv([
        ("Resultado", _resultado(r["resultado"]).text),
        ("Tipo de defecto", r.get("tipo_defecto") or "—"),
        ("Confianza", _fmt_conf(r.get("confianza"))),
        ("Lote", r["lote"]), ("Número de parte", r.get("numero_parte") or "—"),
        ("Fecha y hora", r["fecha_hora"]), ("Usuario", r.get("usuario", "")),
        ("Empresa", empresa or "—"), ("Versión del modelo", r.get("version_modelo") or "—"),
    ]))
    el.append(Paragraph("Imágenes", H2))
    t = Table([[_img(r.get("ruta_imagen"), 8.1 * cm), _img(r.get("ruta_marcada"), 8.1 * cm)],
               [Paragraph("Imagen original", PEQ), Paragraph("Zona marcada por la IA", PEQ)]],
              colWidths=[8.4 * cm, 8.4 * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    el.append(t)
    if detecciones:
        el.append(Paragraph("Hallazgos del modelo", H2))
        filas = [["#", "Defecto", "Confianza", "Estado"]]
        for i, d in enumerate(detecciones, 1):
            filas.append([str(i), d.get("defecto", ""), _fmt_conf(d.get("confianza")), d.get("estado", "")])
        el.append(_tabla_simple(filas, [1 * cm, 8 * cm, 3.5 * cm, 4.3 * cm]))
    if revisiones:
        el.append(Paragraph("Revisiones humanas registradas", H2))
        filas = [["Fecha", "Revisó", "Resultado revisado", "Comentario"]]
        for v in revisiones:
            filas.append([v["fecha_hora"], v["usuario"], v["resultado_revisado"],
                          Paragraph(v.get("comentario") or "—", TXT)])
        el.append(_tabla_simple(filas, [3.3 * cm, 3.5 * cm, 3.5 * cm, 6.5 * cm]))
    el.append(Spacer(1, 10))
    el.append(Paragraph("El resultado original de la IA no se modifica; las correcciones se registran como "
                        "revisiones separadas. Confianza ≥ umbral → resultado aceptado; por debajo → "
                        "revisión manual requerida.", PEQ))
    doc.build(el, onFirstPage=_encabezado, onLaterPages=_encabezado)
    return buf.getvalue()


def _tabla_simple(filas, anchos):
    t = Table(filas, colWidths=anchos, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), AZUL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _grafica_pareto(conteo):
    items = conteo.most_common(6)
    d = Drawing(16.5 * cm, max(2.2, 0.75 * len(items) + 0.9) * cm)
    ch = HorizontalBarChart()
    ch.x, ch.y = 5.2 * cm, 0.4 * cm
    ch.width, ch.height = 10.5 * cm, d.height - 0.8 * cm
    ch.data = [[n for _, n in reversed(items)]]
    ch.categoryAxis.categoryNames = [k for k, _ in reversed(items)]
    ch.categoryAxis.labels.fontSize = 7.5
    ch.categoryAxis.labels.fontName = "Helvetica"
    ch.valueAxis.valueMin = 0
    ch.valueAxis.valueMax = max(n for _, n in items) + 1
    ch.valueAxis.valueStep = max(1, (max(n for _, n in items) + 1) // 5)
    ch.valueAxis.labels.fontSize = 7
    ch.bars[0].fillColor = colors.HexColor("#2563eb")
    ch.bars[0].strokeColor = None
    ch.barLabels.fontSize = 7
    ch.barLabelFormat = "%d"
    ch.barLabels.nudge = 7
    d.add(ch)
    return d


def reporte_lote(lote, filas, empresa="", generado_por="", umbral=0.8):
    """filas: lista de inspecciones (dicts) del lote. Devuelve bytes del PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.6 * cm, title=f"Certificado lote {lote}")
    n = len(filas)
    ap = sum(f["resultado"] == "Aprobado" for f in filas)
    de = sum(f["resultado"] == "Defectuoso" for f in filas)
    rv = sum(f["resultado"] == "Revisión manual" for f in filas)
    fpy = ap / n if n else 0
    if de == 0 and rv == 0:
        dictamen, col = "LOTE LIBERADO", "#15803d"
    elif rv and not de:
        dictamen, col = "LIBERACIÓN CONDICIONADA A REVISIÓN MANUAL", "#b45309"
    else:
        dictamen, col = "LOTE CON DEFECTOS · REQUIERE ACCIÓN CORRECTIVA", "#b91c1c"
    fechas = sorted(f["fecha_hora"] for f in filas)
    partes = sorted({f.get("numero_parte") or "—" for f in filas})

    el = [Paragraph(f"Certificado de calidad · Lote {lote}", H1),
          Paragraph("Resumen de inspección visual automatizada para clientes, auditorías y trazabilidad.", PEQ),
          Spacer(1, 8),
          _tabla_kv([("Empresa", empresa or "—"), ("Lote", lote), ("Número(s) de parte", ", ".join(partes)),
                     ("Periodo de inspección", f"{fechas[0]} a {fechas[-1]}" if fechas else "—"),
                     ("Generado por", generado_por or "—"),
                     ("Umbral de confianza", f"{umbral * 100:.0f}%"),
                     ("Dictamen", f'<font color="{col}"><b>{dictamen}</b></font>')])]

    el.append(Paragraph("Indicadores del lote", H2))
    kpi = Table([[_kpi("Inspeccionadas", n), _kpi("Aprobadas", ap), _kpi("Defectuosas", de),
                  _kpi("Revisión manual", rv), _kpi("First Pass Yield", f"{fpy * 100:.1f}%")]],
                colWidths=[3.36 * cm] * 5)
    kpi.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, BORDE), ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDE),
                             ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                             ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    el.append(kpi)

    conteo = Counter()
    for f in filas:
        if f["resultado"] == "Defectuoso" and f.get("tipo_defecto"):
            for t in str(f["tipo_defecto"]).split(", "):
                conteo[t] += 1
    if conteo:
        el.append(Paragraph("Defectos encontrados (Pareto)", H2))
        el.append(_grafica_pareto(conteo))

    el.append(Paragraph("Detalle de inspecciones", H2))
    tab = [["ID", "Fecha", "No. parte", "Resultado", "Defecto", "Confianza"]]
    for f in sorted(filas, key=lambda x: x["id"]):
        tab.append([f"INS-{f['id']:04d}", f["fecha_hora"], f.get("numero_parte") or "—",
                    _resultado(f["resultado"]), Paragraph(f.get("tipo_defecto") or "—", TXT),
                    _fmt_conf(f.get("confianza"))])
    el.append(_tabla_simple(tab, [2 * cm, 3.2 * cm, 2.3 * cm, 2.9 * cm, 4.6 * cm, 1.8 * cm]))

    malas = [f for f in filas if f["resultado"] != "Aprobado" and f.get("ruta_marcada")][:6]
    if malas:
        titulo_ev = Paragraph("Evidencia visual (tarjetas no aprobadas)", H2)
        celdas = [[_img(f["ruta_marcada"], 5.3 * cm),
                   Paragraph(f"INS-{f['id']:04d} · {f['resultado']}<br/>{f.get('tipo_defecto') or ''}", PEQ)]
                  for f in malas]
        grid = []
        for i in range(0, len(celdas), 3):
            fila = celdas[i:i + 3] + [["", ""]] * (3 - len(celdas[i:i + 3]))
            grid.append([c[0] for c in fila])
            grid.append([c[1] for c in fila])
        t = Table(grid, colWidths=[5.6 * cm] * 3)
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        el.append(KeepTogether([titulo_ev, t]))
    el.append(Spacer(1, 10))
    el.append(Paragraph("Este certificado resume los resultados emitidos por el modelo de IA. Las tarjetas en "
                        "revisión manual no se liberan automáticamente. Documento generado por VisionAI Inspect.", PEQ))
    doc.build(el, onFirstPage=_encabezado, onLaterPages=_encabezado)
    return buf.getvalue()


def _kpi(titulo, valor):
    return Paragraph(f'<font size="7.5" color="#64748b">{titulo}</font><br/>'
                     f'<font size="14" color="#1e3a8a"><b>{valor}</b></font>',
                     ParagraphStyle("k", parent=TXT, alignment=1, leading=17))

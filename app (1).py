"""VisionAI Inspect - PCB Edition  |  MVP en Streamlit
Instituto Tecnológico de Sonora - Global Project

Pantallas del Entregable 3:
  P01 Login · P02 Dashboard · P03 Nueva inspección · P04 Resultado · P05 Historial/Detalle
  P06 Administración (Usuarios / Suscripciones / Configuración) · Mi perfil
Sección Premium = plan Profesional (clientes con suscripción):
  Inspección por lote · Analítica de calidad · Reportes y certificados · Revisión humana · Mi plan
"""
import io
import json
import os
import time
import uuid
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import db
import model as ai
import reportes

st.set_page_config(page_title="VisionAI Inspect", page_icon="🔍", layout="wide",
                   initial_sidebar_state="expanded")

SESSION_MINUTES = 60
MAX_MB = 10
MAX_LOTE = 25
ROLES = ["Operador", "Administrador"]
RESULTADOS = ["Aprobado", "Defectuoso", "Revisión manual"]
COLOR = {"Aprobado": "#16a34a", "Defectuoso": "#dc2626", "Revisión manual": "#d97706"}

NAV = {
    "Operador": [
        ("Operación", ["Dashboard", "Nueva inspección", "Historial"]),
        ("Premium", ["Inspección por lote", "Analítica", "Reportes de calidad"]),
        ("Cuenta", ["Mi plan", "Mi perfil"]),
    ],
    "Administrador": [
        ("Operación", ["Dashboard", "Nueva inspección", "Inspecciones"]),
        ("Premium", ["Inspección por lote", "Analítica", "Reportes de calidad"]),
        ("Administración", ["Usuarios", "Suscripciones", "Configuración"]),
    ],
}
PREMIUM = {"Inspección por lote", "Analítica", "Reportes de calidad"}
ICON = {
    "Dashboard": ":material/space_dashboard:", "Nueva inspección": ":material/add_a_photo:",
    "Historial": ":material/history:", "Inspecciones": ":material/fact_check:",
    "Inspección por lote": ":material/burst_mode:", "Analítica": ":material/insights:",
    "Reportes de calidad": ":material/workspace_premium:", "Mi plan": ":material/card_membership:",
    "Mi perfil": ":material/person:", "Usuarios": ":material/group:",
    "Suscripciones": ":material/payments:", "Configuración": ":material/settings:",
}


# ------------------------------------------------------------------ arranque
def _secret(key, default):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


@st.cache_resource
def _init():
    db.init_db(admin_email=_secret("ADMIN_EMAIL", "admin@visionai.com"),
               admin_password=_secret("ADMIN_PASSWORD", "Admin123!"))
    return True


@st.cache_resource(show_spinner="Cargando modelo de IA…")
def get_model():
    return ai.load_model()


@st.cache_data
def miniatura_ref(parte, _mtime):
    im = Image.open(os.path.join(ai.REF_DIR, f"{parte}.png")).convert("RGB")
    im.thumbnail((480, 360))
    return im


_init()

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    /* deja espacio para la barra superior de Streamlit (Share, estrella, lápiz) */
    .block-container {padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1280px;}
    h1, h2, h3 {letter-spacing: -.01em;}

    /* ---- barra lateral ---- */
    section[data-testid="stSidebar"] {background: #0f1e3d;}
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div, section[data-testid="stSidebar"] small {color: #dbe4f3;}
    section[data-testid="stSidebar"] .stButton button {
        width: 100%; justify-content: flex-start; background: transparent; border: 0;
        color: #cbd5e1; padding: .42rem .8rem; border-radius: .55rem; box-shadow: none;}
    section[data-testid="stSidebar"] .stButton button:hover {background: rgba(255,255,255,.08); color: #fff;}
    section[data-testid="stSidebar"] .stButton button[kind="primary"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {background: #2563eb; color: #fff;}
    section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.12);}
    .brand {display:flex; align-items:center; gap:.6rem; margin:.2rem 0 1rem 0;}
    .brand .logo {width:38px; height:38px; border-radius:10px; display:flex; align-items:center;
        justify-content:center; background:linear-gradient(135deg,#3b82f6,#1d4ed8); font-size:1.2rem;}
    .brand .name {font-weight:800; font-size:1.05rem; color:#fff !important; line-height:1.1;}
    .brand .sub {font-size:.72rem; color:#93a4c3 !important;}
    .nav-sec {font-size:.68rem; letter-spacing:.09em; text-transform:uppercase; color:#8ea0c2 !important;
        margin:.9rem 0 .25rem .55rem; font-weight:700;}
    .user-box {background:rgba(255,255,255,.06); border-radius:.7rem; padding:.6rem .75rem; margin-bottom:.4rem;}
    .user-box b {color:#fff !important;}

    /* ---- componentes ---- */
    .page-head {margin-bottom: 1.1rem;}
    .page-head .t {font-size: 1.65rem; font-weight: 800; color: #0f172a; display:flex; gap:.6rem; align-items:center;}
    .page-head .s {color: #64748b; font-size: .95rem; margin-top: .15rem;}
    .kpi {background:#fff; border:1px solid #e5e9f0; border-radius:14px; padding:.95rem 1.1rem;
          box-shadow: 0 1px 2px rgba(15,23,42,.04);}
    .kpi .lbl {color:#64748b; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em;}
    .kpi .val {font-size:1.75rem; font-weight:800; color:#0f172a; margin-top:.15rem;}
    .kpi .sub {color:#94a3b8; font-size:.78rem;}
    .badge {display:inline-block; padding:.35rem .95rem; border-radius:999px; color:#fff; font-weight:800;
            font-size:1rem; letter-spacing:.03em;}
    .chip {display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.72rem; font-weight:700;}
    .chip-premium {background:linear-gradient(90deg,#f59e0b,#d97706); color:#fff !important;}
    .chip-basico {background:#e2e8f0; color:#334155 !important;}
    .plan-card {background:#fff; border:1px solid #e5e9f0; border-radius:16px; padding:1.3rem 1.4rem;}
    .plan-card.destacado {border:2px solid #2563eb; box-shadow:0 8px 24px rgba(37,99,235,.12);}
    .plan-card .precio {font-size:2rem; font-weight:800; color:#0f172a;}
    .plan-card ul {padding-left:1.1rem; margin:.6rem 0 0 0;} .plan-card li {margin:.25rem 0; color:#334155;}
    .upsell {background:linear-gradient(135deg,#0f1e3d,#1d4ed8); color:#fff; border-radius:18px; padding:1.8rem 2rem;}
    .upsell h3 {color:#fff; margin:0 0 .4rem 0;} .upsell p, .upsell li {color:#dbe4f3;}
    .hero {background:linear-gradient(135deg,#0f1e3d 0%,#1e3a8a 60%,#2563eb 100%); color:#fff;
           border-radius:20px; padding:2.2rem 2.2rem;}
    .hero h1 {color:#fff; font-size:2rem; margin:.4rem 0 .6rem 0;} .hero p, .hero li {color:#dbe4f3;}
    .muted {color:#64748b; font-size:.9rem;}
    div[data-testid="stMetric"] {background:#fff; border:1px solid #e5e9f0; padding:.8rem 1rem; border-radius:12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers de interfaz
def head(titulo, sub="", premium=False):
    chip = ' <span class="chip chip-premium">PREMIUM</span>' if premium else ""
    st.markdown(f'<div class="page-head"><div class="t">{titulo}{chip}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def kpis(items):
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        lbl, val = it[0], it[1]
        sub = it[2] if len(it) > 2 else ""
        color = it[3] if len(it) > 3 else "#0f172a"
        col.markdown(f'<div class="kpi"><div class="lbl">{lbl}</div>'
                     f'<div class="val" style="color:{color}">{val}</div><div class="sub">{sub}</div></div>',
                     unsafe_allow_html=True)


def badge(resultado):
    return f'<span class="badge" style="background:{COLOR.get(resultado, "#6b7280")}">{resultado.upper()}</span>'


def plan_chip(user):
    if db.es_premium(user) and user["rol"] != "Administrador":
        return '<span class="chip chip-premium">PROFESIONAL · PREMIUM</span>'
    if user["rol"] == "Administrador":
        return '<span class="chip chip-premium">ADMIN · TODO INCLUIDO</span>'
    return '<span class="chip chip-basico">BÁSICO</span>'


def fmt_conf(c):
    return "—" if c is None or pd.isna(c) else f"{c*100:.1f}%"


def pct(a, b):
    return f"{(a / b * 100):.1f}%" if b else "—"


# ------------------------------------------------------------------ sesión
def logout(msg=None):
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    if msg:
        st.session_state["login_msg"] = msg
    st.rerun()


def current_user():
    u = st.session_state.get("user")
    if not u:
        return None
    if time.time() - st.session_state.get("last_activity", 0) > SESSION_MINUTES * 60:
        logout("Tu sesión expiró. Inicia sesión de nuevo.")
    fresh = db.get_user(u["id"])  # si lo desactivaron o cambiaron su rol/plan, se aplica de inmediato
    if not fresh or not fresh["activo"]:
        logout("Tu cuenta fue desactivada.")
    st.session_state["user"] = fresh
    st.session_state["last_activity"] = time.time()
    return fresh


def require_role(user, *roles):
    """Validación en la lógica (no solo ocultando el menú)."""
    if user["rol"] not in roles:
        st.error("⛔ Acceso no autorizado.")
        st.session_state["page"] = "Dashboard"
        if st.button("Ir al dashboard"):
            st.rerun()
        st.stop()


def require_premium(user, funcion):
    if db.es_premium(user):
        return True
    upsell(funcion)
    return False


def go(page):
    st.session_state["page"] = page
    st.rerun()


def upsell(funcion):
    cfg = db.get_config()
    head(funcion, "Función exclusiva del plan Profesional (Premium).", premium=True)
    c1, c2 = st.columns([1.5, 1])
    c1.markdown(
        f"""<div class="upsell"><h3>🔒 Desbloquea {funcion} con el plan Profesional</h3>
        <p>Lleva la inspección de tu planta al siguiente nivel:</p>
        <ul><li><b>Inspección por lote:</b> analiza hasta {MAX_LOTE} tarjetas en una sola carga.</li>
        <li><b>Analítica de calidad:</b> First Pass Yield, Pareto de defectos y tendencias.</li>
        <li><b>Certificados de calidad en PDF</b> por lote para tus clientes y auditorías.</li>
        <li><b>Revisión humana</b> trazable y exportación a Excel.</li>
        <li><b>Hasta {int(cfg['limite_profesional_mes']):,} inspecciones al mes</b> (Básico: {int(cfg['limite_basico_mes']):,}) y multiusuario.</li></ul>
        <p style="margin-top:.8rem"><b>${int(float(cfg['precio_profesional'])):,} MXN por planta al mes</b></p></div>""",
        unsafe_allow_html=True)
    with c2:
        st.write("")
        st.write("")
        if st.button("Ver planes y cambiar a Profesional", type="primary", icon=":material/workspace_premium:"):
            go("Mi plan")
        st.caption("La activación la realiza el administrador de tu cuenta.")


# ------------------------------------------------------------------ P01 Login
def page_login():
    st.write("")
    izq, der = st.columns([1.25, 1], gap="large")
    with izq:
        st.markdown(
            """<div class="hero"><span class="chip chip-premium">PCB EDITION</span>
            <h1>🔍 VisionAI Inspect</h1>
            <p style="font-size:1.05rem">Inspección visual automatizada de tarjetas electrónicas con
            inteligencia artificial, desde tu navegador y con la cámara de un celular.</p>
            <ul>
              <li>Resultado en segundos: estado, tipo de defecto y nivel de confianza.</li>
              <li>Evidencia digital trazable por lote, usuario y número de parte.</li>
              <li>Sin la inversión de un equipo AOI tradicional.</li>
            </ul></div>""",
            unsafe_allow_html=True)
    with der:
        st.markdown("### Iniciar sesión")
        st.markdown('<p class="muted">Accede con la cuenta que te asignó el administrador.</p>',
                    unsafe_allow_html=True)
        if st.session_state.get("login_msg"):
            st.warning(st.session_state.pop("login_msg"))
        with st.form("login"):
            correo = st.text_input("Correo electrónico", placeholder="nombre@empresa.com")
            pwd = st.text_input("Contraseña", type="password")
            ok = st.form_submit_button("Iniciar sesión", type="primary")
        if ok:
            if not correo.strip() or not pwd:
                st.error("Captura tu correo y contraseña.")
            else:
                user, msg = db.authenticate(correo, pwd)
                if not user:
                    st.error(msg)
                else:
                    st.session_state["user"] = user
                    st.session_state["last_activity"] = time.time()
                    st.session_state["page"] = "Dashboard"
                    st.rerun()
        with st.expander("Cuentas de demostración"):
            st.markdown("| Perfil | Correo | Contraseña |\n|---|---|---|\n"
                        "| Administrador | admin@visionai.com | Admin123! |\n"
                        "| Operador (Básico) | operador@visionai.com | Operador123! |\n"
                        "| Cliente Profesional (Premium) | premium@visionai.com | Premium123! |")


# ------------------------------------------------------------------ P02 Dashboard
def page_dashboard(user):
    admin = user["rol"] == "Administrador"
    head(("Dashboard administrativo" if admin else f"Hola, {user['nombre'].split()[0]}") + " " + plan_chip(user),
         "Resumen global de inspecciones de la plataforma." if admin else
         f"{user.get('empresa') or 'Tu planta'} · resumen de tus inspecciones.")
    uid = None if admin else user["id"]
    s = db.stats(uid)
    kpis([("Total inspecciones", s["total"]),
          ("Aprobadas", s["aprobadas"], pct(s["aprobadas"], s["total"]) + " del total", COLOR["Aprobado"]),
          ("Defectuosas", s["defectuosas"], pct(s["defectuosas"], s["total"]) + " del total", COLOR["Defectuoso"]),
          ("Revisión manual", s["revision"], "no se liberan automáticamente", COLOR["Revisión manual"])])
    st.write("")

    if not admin:
        lim = db.limite_mensual(user)
        usadas = db.inspecciones_mes(user["id"])
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**Plan {db.NOMBRE_PLAN.get(user['plan'], 'Básico') if db.es_premium(user) else 'Básico'}:** "
                        f"{usadas:,} de {lim:,} inspecciones usadas este mes.")
            c1.progress(min(usadas / lim, 1.0) if lim else 1.0)
            if not db.es_premium(user) and c2.button("Cambiar a Profesional", icon=":material/workspace_premium:"):
                go("Mi plan")
    if admin:
        pend = [x for x in db.list_suscripciones() if x["estado"] == "Pendiente"]
        if pend:
            st.info(f"Tienes **{len(pend)}** solicitud(es) de cambio al plan Profesional pendientes.")
            if st.button("Revisar suscripciones", icon=":material/payments:"):
                go("Suscripciones")

    b1, b2, b3, _ = st.columns([1.1, 1.1, 1.2, 2])
    if b1.button("Nueva inspección", type="primary", icon=":material/add_a_photo:"):
        go("Nueva inspección")
    if b2.button("Ver historial", icon=":material/history:"):
        go("Inspecciones" if admin else "Historial")
    if b3.button("Inspección por lote", icon=":material/burst_mode:"):
        go("Inspección por lote")

    izq, der = st.columns([1.6, 1], gap="large")
    with izq:
        st.subheader("Últimas inspecciones")
        rows = db.list_inspections(usuario_id=uid, limit=8)
        if not rows:
            st.info("Aún no hay inspecciones registradas. Empieza con **Nueva inspección**.")
        else:
            st.dataframe(_table(rows, admin), hide_index=True)
    with der:
        st.subheader("Defectos más frecuentes")
        todas = pd.DataFrame(db.list_inspections(usuario_id=uid))
        d = (todas[todas["resultado"] == "Defectuoso"]["tipo_defecto"].str.split(", ").explode()
             if len(todas) else pd.Series(dtype=str))
        if len(d):
            st.bar_chart(d.value_counts(), horizontal=True, color="#2563eb")
        else:
            st.caption("Sin defectos registrados todavía.")


def _table(rows, show_user):
    df = pd.DataFrame(rows)
    df["ID"] = df["id"].apply(db.fmt_id)
    df["Confianza"] = df["confianza"].apply(fmt_conf)
    cols = {"fecha_hora": "Fecha", "ID": "ID", "lote": "Lote", "numero_parte": "No. parte",
            "resultado": "Resultado", "tipo_defecto": "Defecto", "Confianza": "Confianza"}
    if show_user:
        cols["usuario"] = "Usuario"
    return df[list(cols)].rename(columns=cols)


# ------------------------------------------------------------------ P03 Nueva inspección
def _modelo_listo():
    if not ai.model_available() or not ai.partes():
        st.error("⛔ El modelo de IA no está disponible (falta `models/visionai_pcb.npz` o las imágenes de "
                 "`referencias/`). No es posible ejecutar inspecciones.")
        return False
    return True


def _abrir_imagen(up):
    if up.size > MAX_MB * 1024 * 1024:
        return None, f"{up.name}: la imagen supera {MAX_MB} MB."
    try:
        img = Image.open(up)
        img.load()
        return img, None
    except (UnidentifiedImageError, OSError):
        return None, f"{up.name}: el archivo está dañado o no es una imagen JPG/PNG válida."


def _limite_alcanzado(user):
    lim = db.limite_mensual(user)
    return lim is not None and db.inspecciones_mes(user["id"]) >= lim


def page_new(user):
    if st.session_state.get("pending"):
        page_result(user)
        return
    head("Nueva inspección", "Captura el lote, carga la foto de la tarjeta y presiona Analizar.")
    cfg = db.get_config()
    umbral = float(cfg["umbral_confianza"])
    if not _modelo_listo():
        return
    if _limite_alcanzado(user):
        st.warning(f"Alcanzaste el límite de {db.limite_mensual(user):,} inspecciones de este mes de tu plan.")
        if not db.es_premium(user) and st.button("Ver plan Profesional (hasta 3,000 al mes)", type="primary"):
            go("Mi plan")
        return

    form_v = st.session_state.get("form_v", 0)
    izq, der = st.columns([1, 1.15], gap="large")
    with izq:
        with st.container(border=True):
            lote = st.text_input("Número de lote *", key=f"lote_{form_v}", placeholder="Ej. L-2026-118")
            parte = st.selectbox("Número de parte *", [ai.AUTO] + ai.partes(), key=f"parte_{form_v}",
                                 help="Con 'Detectar automáticamente' el sistema identifica la tarjeta "
                                      "comparándola contra las referencias registradas.")
            up = st.file_uploader("Imagen de la PCB * (JPG o PNG)", type=["jpg", "jpeg", "png"],
                                  key=f"img_{form_v}")
            b1, b2 = st.columns(2)
            analizar = b1.button("Analizar", type="primary", icon=":material/search:")
            if b2.button("Limpiar", icon=":material/restart_alt:"):
                st.session_state["form_v"] = form_v + 1
                st.rerun()
        st.caption("Recomendación: toma la foto desde arriba, con la tarjeta en el fixture y la luz LED encendida.")
    img = None
    with der:
        if up is not None:
            img, err = _abrir_imagen(up)
            if err:
                st.error(err)
            else:
                st.image(img, caption="Vista previa")
        else:
            st.markdown('<div class="kpi" style="text-align:center;padding:3.5rem 1rem;">'
                        '<div style="font-size:2.4rem">📷</div><div class="muted">La vista previa aparecerá aquí.'
                        '</div></div>', unsafe_allow_html=True)

    if analizar:
        faltan = [n for n, v in (("Número de lote", lote.strip()), ("Imagen", img)) if not v]
        if faltan:
            st.error("Falta: " + ", ".join(faltan))
            return
        with st.spinner("Analizando la PCB con el modelo de IA…"):
            try:
                r = ai.predict(get_model(), img, umbral, parte)
            except Exception as e:  # error del modelo: no se guarda nada
                st.error(f"Ocurrió un error al procesar la imagen. Intenta nuevamente. ({e})")
                return
        r.update({"lote": lote.strip(), "numero_parte": r.get("parte") or ("" if parte == ai.AUTO else parte),
                  "original": img.convert("RGB"), "version_modelo": cfg["version_modelo"], "umbral": umbral})
        st.session_state["pending"] = r
        st.rerun()


def _guardar(user, r):
    fname = uuid.uuid4().hex
    p_orig = os.path.join(db.IMG_DIR, f"{fname}.jpg")
    p_mark = os.path.join(db.IMG_DIR, f"{fname}_marcada.jpg")
    r["original"].save(p_orig, quality=90)
    r["imagen_marcada"].convert("RGB").save(p_mark, quality=90)
    return db.save_inspection(user["id"], r["lote"], r["numero_parte"], r["resultado"], r["tipo_defecto"],
                              r["confianza"], p_orig, p_mark, r["version_modelo"],
                              {"detecciones": r["detecciones"], "umbral": r["umbral"], "tarea": r["tarea"],
                               "archivo": r.get("archivo")})


# ------------------------------------------------------------------ P04 Resultado
def page_result(user):
    r = st.session_state["pending"]
    saved_id = r.get("saved_id")
    head("Resultado de inspección",
         f"Inspección {db.fmt_id(saved_id) if saved_id else '(sin guardar)'} · Lote {r['lote']} · "
         f"No. parte {r['numero_parte'] or '—'}")
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1.6, 1])
        c1.markdown('<div class="muted">Estado</div>' + badge(r["resultado"]), unsafe_allow_html=True)
        c2.markdown(f'<div class="muted">Tipo de defecto</div><div style="font-size:1.15rem;font-weight:700">'
                    f'{r["tipo_defecto"]}</div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="muted">Confianza</div><div style="font-size:1.6rem;font-weight:800">'
                    f'{fmt_conf(r["confianza"])}</div>', unsafe_allow_html=True)
    if r.get("motivo"):
        st.warning("⚠️ Requiere revisión manual: " + r["motivo"])
    elif r["resultado"] == "Revisión manual":
        st.warning(f"⚠️ Requiere revisión manual: la confianza está por debajo del umbral "
                   f"({r['umbral']*100:.0f}%). La inspección no se libera automáticamente.")

    i1, i2 = st.columns(2)
    i1.image(r["original"], caption="Imagen original")
    i2.image(r["imagen_marcada"], caption="Zona marcada (alineada a la referencia)")
    if r["detecciones"]:
        with st.expander(f"Hallazgos del modelo ({len(r['detecciones'])})"):
            st.dataframe(pd.DataFrame(r["detecciones"]), hide_index=True)
    st.caption(f"Modelo: {r['version_modelo']} · Método: {r['tarea']}")

    b1, b2, b3, _ = st.columns([1, 1.1, 1, 2.5])
    if not saved_id:
        if b1.button("Guardar", type="primary", icon=":material/save:"):
            new_id = _guardar(user, r)
            r["saved_id"] = new_id
            st.session_state["flash"] = f"✅ Inspección guardada correctamente: {db.fmt_id(new_id)}"
            st.rerun()
    else:
        st.success(st.session_state.pop("flash", f"Inspección guardada: {db.fmt_id(saved_id)}"))
        if b1.button("Ver detalle", icon=":material/visibility:"):
            st.session_state.pop("pending")
            st.session_state["detail_id"] = saved_id
            go("Inspecciones" if user["rol"] == "Administrador" else "Historial")
    if b2.button("Nueva inspección", icon=":material/add_a_photo:"):
        st.session_state.pop("pending")
        st.session_state["form_v"] = st.session_state.get("form_v", 0) + 1
        st.rerun()
    if b3.button("Ver historial", icon=":material/history:"):
        st.session_state.pop("pending")
        go("Inspecciones" if user["rol"] == "Administrador" else "Historial")


# ------------------------------------------------------------------ P05 Historial y detalle
def page_history(user, global_view=False):
    if global_view:
        require_role(user, "Administrador")
    if st.session_state.get("detail_id"):
        show_detail(user, st.session_state["detail_id"])
        return
    head("Inspecciones (todas)" if global_view else "Mi historial",
         "Consulta, filtra y descarga la evidencia de cada inspección.")
    uid = None if global_view else user["id"]

    fv = st.session_state.get("filt_v", 0)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1])
        rango = c1.date_input("Fecha", value=(date.today() - timedelta(days=30), date.today()), key=f"f_{fv}")
        lote = c2.text_input("Lote", key=f"l_{fv}")
        res = c3.selectbox("Resultado", ["Todos"] + RESULTADOS, key=f"r_{fv}")
        c4.write("")
        if c4.button("Limpiar filtros"):
            st.session_state["filt_v"] = fv + 1
            st.rerun()
    ini, fin = _rango(rango)
    rows = db.list_inspections(usuario_id=uid, fecha_ini=ini, fecha_fin=fin, lote=lote, resultado=res)
    if not rows:
        st.info("No se encontraron inspecciones con los filtros seleccionados.")
        return

    df = _table(rows, global_view)
    st.dataframe(df, hide_index=True)
    st.download_button("Descargar reporte (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="reporte_inspecciones.csv", mime="text/csv", icon=":material/download:")

    opciones = {db.fmt_id(r["id"]) + f" · {r['lote']} · {r['resultado']}": r["id"] for r in rows}
    d1, d2 = st.columns([3, 1])
    sel = d1.selectbox("Selecciona una inspección", list(opciones))
    d2.write("")
    if d2.button("Ver detalle", type="primary", icon=":material/visibility:"):
        st.session_state["detail_id"] = opciones[sel]
        st.rerun()


def _rango(rango):
    if isinstance(rango, (list, tuple)):
        return (rango[0] if len(rango) > 0 else None), (rango[1] if len(rango) > 1 else None)
    return rango, None


def show_detail(user, insp_id):
    r = db.get_inspection(insp_id)
    # Regla de propiedad: el operador solo ve sus registros.
    if not r or (user["rol"] != "Administrador" and r["usuario_id"] != user["id"]):
        st.session_state.pop("detail_id", None)
        st.error("⛔ Acceso no autorizado.")
        return
    if st.button("Regresar", icon=":material/arrow_back:"):
        st.session_state.pop("detail_id", None)
        st.rerun()
    head(f"Detalle {db.fmt_id(r['id'])}",
         f"{r['fecha_hora']} · Usuario: {r['usuario']} · Modelo: {r['version_modelo']}")
    st.markdown(badge(r["resultado"]), unsafe_allow_html=True)
    st.write("")
    kpis([("Lote", r["lote"]), ("No. parte", r["numero_parte"] or "—"),
          ("Defecto", r["tipo_defecto"] or "—"), ("Confianza", fmt_conf(r["confianza"]))])
    st.write("")
    i1, i2 = st.columns(2)
    for col, path, cap in ((i1, r["ruta_imagen"], "Imagen original"), (i2, r["ruta_marcada"], "Zona marcada")):
        if path and os.path.exists(path):
            col.image(path, caption=cap)
        else:
            col.info(f"{cap}: archivo no disponible.")
    det = json.loads(r["detalles"] or "{}")
    if det.get("detecciones"):
        with st.expander("Hallazgos del modelo"):
            st.dataframe(pd.DataFrame(det["detecciones"]), hide_index=True)

    revs = db.list_revisiones(r["id"])
    dueno = db.get_user(r["usuario_id"]) or {}
    try:
        pdf = reportes.reporte_inspeccion(r, det.get("detecciones", []), revs, dueno.get("empresa") or "")
        st.download_button("Descargar reporte PDF", pdf, file_name=f"{db.fmt_id(r['id'])}.pdf",
                           mime="application/pdf", type="primary", icon=":material/picture_as_pdf:")
    except Exception as e:
        st.warning(f"No se pudo generar el PDF ({e}).")

    st.subheader("Revisión humana")
    st.caption("El resultado original de la IA no se modifica: cada corrección queda como un registro separado.")
    if revs:
        st.dataframe(pd.DataFrame(revs)[["fecha_hora", "usuario", "resultado_revisado", "defecto_revisado",
                                         "comentario"]]
                     .rename(columns={"fecha_hora": "Fecha", "usuario": "Revisó", "resultado_revisado": "Resultado",
                                      "defecto_revisado": "Defecto", "comentario": "Comentario"}), hide_index=True)
    if db.es_premium(user):
        with st.form(f"rev_{r['id']}", clear_on_submit=True):
            c1, c2 = st.columns(2)
            res = c1.selectbox("Resultado confirmado por el inspector", ["Aprobado", "Defectuoso"])
            defecto = c2.selectbox("Defecto", ["Ninguno"] + [ai.nombre_es(c) for c in ai.V.CLASES_DEFECTO])
            com = st.text_area("Comentario", placeholder="Ej. Se verificó con lupa: capacitor C12 invertido.")
            if st.form_submit_button("Registrar revisión", type="primary"):
                db.add_revision(r["id"], user["id"], res, defecto, com)
                st.success("Revisión registrada.")
                time.sleep(0.5)
                st.rerun()
    else:
        st.info("🔒 Registrar revisiones humanas es parte del plan **Profesional (Premium)**.")


# ------------------------------------------------------------------ PREMIUM · Inspección por lote
def page_batch(user):
    if not require_premium(user, "Inspección por lote"):
        return
    head("Inspección por lote", f"Carga hasta {MAX_LOTE} fotos del mismo lote y analízalas en una sola corrida.",
         premium=True)
    if not _modelo_listo():
        return
    cfg = db.get_config()
    umbral = float(cfg["umbral_confianza"])
    bv = st.session_state.get("batch_v", 0)

    if not st.session_state.get("batch"):
        with st.container(border=True):
            c1, c2 = st.columns(2)
            lote = c1.text_input("Número de lote *", key=f"bl_{bv}", placeholder="Ej. L-2026-118")
            parte = c2.selectbox("Número de parte *", [ai.AUTO] + ai.partes(), key=f"bp_{bv}",
                                 help="Con 'Detectar automáticamente' se identifica con la primera foto y se usa "
                                      "para todo el lote.")
            ups = st.file_uploader("Fotos del lote * (JPG o PNG)", type=["jpg", "jpeg", "png"],
                                   accept_multiple_files=True, key=f"bu_{bv}")
            go_btn = st.button("Analizar lote", type="primary", icon=":material/play_arrow:")
        if ups:
            st.caption(f"{len(ups)} archivo(s) seleccionados.")
        if go_btn:
            if not lote.strip() or not ups:
                st.error("Falta: " + ", ".join(n for n, v in (("Número de lote", lote.strip()), ("Fotos", ups)) if not v))
                return
            if len(ups) > MAX_LOTE:
                st.error(f"El máximo por lote es {MAX_LOTE} fotos.")
                return
            lim = db.limite_mensual(user)
            if lim is not None and db.inspecciones_mes(user["id"]) + len(ups) > lim:
                st.error(f"El lote supera las {lim:,} inspecciones al mes incluidas en tu plan.")
                return
            resultados, errores = [], []
            barra = st.progress(0.0, text="Preparando…")
            parte_lote = None if parte == ai.AUTO else parte
            for i, up in enumerate(ups, 1):
                barra.progress((i - 1) / len(ups), text=f"Analizando {up.name} ({i}/{len(ups)})")
                img, err = _abrir_imagen(up)
                if err:
                    errores.append(err)
                    continue
                try:
                    r = ai.predict(get_model(), img, umbral, parte_lote or ai.AUTO)
                except Exception as e:
                    errores.append(f"{up.name}: error del modelo ({e}).")
                    continue
                if parte_lote is None and r.get("parte"):
                    parte_lote = r["parte"]
                r.update({"lote": lote.strip(), "numero_parte": r.get("parte") or (parte_lote or ""),
                          "original": img.convert("RGB"), "version_modelo": cfg["version_modelo"],
                          "umbral": umbral, "archivo": up.name})
                resultados.append(r)
            barra.progress(1.0, text="Análisis terminado")
            st.session_state["batch"] = {"lote": lote.strip(), "res": resultados, "errores": errores}
            st.rerun()
        return

    b = st.session_state["batch"]
    res = b["res"]
    for e in b["errores"]:
        st.error(e)
    n = len(res)
    ap = sum(r["resultado"] == "Aprobado" for r in res)
    de = sum(r["resultado"] == "Defectuoso" for r in res)
    rv = n - ap - de
    kpis([("Lote", b["lote"]), ("Tarjetas analizadas", n),
          ("First Pass Yield", pct(ap, n), f"{ap} aprobadas", COLOR["Aprobado"]),
          ("Defectuosas", de, "", COLOR["Defectuoso"]), ("Revisión manual", rv, "", COLOR["Revisión manual"])])
    st.write("")
    tabla = pd.DataFrame([{"Archivo": r["archivo"], "No. parte": r["numero_parte"] or "—",
                           "Resultado": r["resultado"], "Defecto": r["tipo_defecto"],
                           "Confianza": fmt_conf(r["confianza"])} for r in res])
    if len(tabla):
        st.dataframe(tabla, hide_index=True)

    malas = [r for r in res if r["resultado"] != "Aprobado"]
    if malas:
        st.subheader("Tarjetas con hallazgos")
        cols = st.columns(3)
        for i, r in enumerate(malas):
            cols[i % 3].image(r["imagen_marcada"], caption=f"{r['archivo']} · {r['resultado']} · {r['tipo_defecto']}")

    c1, c2, c3, _ = st.columns([1.2, 1.4, 1, 2])
    if not b.get("guardado"):
        if c1.button("Guardar lote", type="primary", icon=":material/save:", disabled=not res):
            ids = [_guardar(user, r) for r in res]
            b["guardado"] = ids
            st.rerun()
    else:
        st.success(f"✅ Se guardaron {len(b['guardado'])} inspecciones del lote {b['lote']} "
                   f"({db.fmt_id(min(b['guardado']))} a {db.fmt_id(max(b['guardado']))}).")
        if c2.button("Generar certificado", type="primary", icon=":material/picture_as_pdf:"):
            st.session_state["rep_lote"] = b["lote"]
            st.session_state.pop("batch")
            go("Reportes de calidad")
    if c3.button("Nuevo lote", icon=":material/restart_alt:"):
        st.session_state.pop("batch")
        st.session_state["batch_v"] = bv + 1
        st.rerun()


# ------------------------------------------------------------------ PREMIUM · Analítica
def page_analytics(user):
    if not require_premium(user, "Analítica"):
        return
    admin = user["rol"] == "Administrador"
    head("Analítica de calidad", "Indicadores para la mejora continua de tu línea SMT.", premium=True)
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1.3, 1.3])
        rango = c1.date_input("Periodo", value=(date.today() - timedelta(days=30), date.today()), key="an_f")
        parte = c2.selectbox("Número de parte", ["Todos"] + ai.partes(), key="an_p")
        uid = user["id"]
        if admin:
            usuarios = {"Todos": None} | {u["nombre"]: u["id"] for u in db.list_users()}
            uid = usuarios[c3.selectbox("Usuario", list(usuarios), key="an_u")]
    ini, fin = _rango(rango)
    rows = db.list_inspections(usuario_id=uid, fecha_ini=ini, fecha_fin=fin, numero_parte=parte)
    if not rows:
        st.info("No hay inspecciones en el periodo seleccionado. Ajusta los filtros.")
        return
    df = pd.DataFrame(rows)
    n = len(df)
    ap = int((df["resultado"] == "Aprobado").sum())
    de = int((df["resultado"] == "Defectuoso").sum())
    rv = int((df["resultado"] == "Revisión manual").sum())
    conf = df["confianza"].dropna()
    kpis([("Inspecciones", n), ("First Pass Yield", pct(ap, n), "aprobadas a la primera", COLOR["Aprobado"]),
          ("Tasa de defectos", pct(de, n), f"{de} tarjetas", COLOR["Defectuoso"]),
          ("Revisión manual", pct(rv, n), f"{rv} tarjetas", COLOR["Revisión manual"]),
          ("Confianza promedio", fmt_conf(conf.mean() if len(conf) else None), "del modelo")])
    st.write("")

    izq, der = st.columns(2, gap="large")
    with izq:
        st.subheader("Tendencia diaria")
        df["dia"] = pd.to_datetime(df["fecha_hora"]).dt.date
        tend = df.pivot_table(index="dia", columns="resultado", values="id", aggfunc="count", fill_value=0)
        for r in RESULTADOS:
            if r not in tend:
                tend[r] = 0
        st.line_chart(tend[RESULTADOS], color=[COLOR[r] for r in RESULTADOS])
    with der:
        st.subheader("Pareto de defectos")
        d = df[df["resultado"] == "Defectuoso"]["tipo_defecto"].str.split(", ").explode()
        if len(d):
            par = d.value_counts().rename("Frecuencia").to_frame()
            par["% acumulado"] = (par["Frecuencia"].cumsum() / par["Frecuencia"].sum() * 100).round(1)
            st.bar_chart(par["Frecuencia"], horizontal=True, color="#2563eb")
            st.dataframe(par, column_config={"% acumulado": st.column_config.NumberColumn(format="%.1f %%")})
        else:
            st.caption("Sin defectos en el periodo.")

    izq, der = st.columns(2, gap="large")
    with izq:
        st.subheader("Resultados por número de parte")
        pp = df.assign(numero_parte=df["numero_parte"].replace("", "—")).pivot_table(
            index="numero_parte", columns="resultado", values="id", aggfunc="count", fill_value=0)
        cols_ok = [r for r in RESULTADOS if r in pp]
        st.bar_chart(pp[cols_ok], color=[COLOR[r] for r in cols_ok])
    with der:
        st.subheader("Desempeño por lote")
        g = df.groupby("lote").agg(Inspecciones=("id", "count"),
                                   Aprobadas=("resultado", lambda s: int((s == "Aprobado").sum())),
                                   Defectuosas=("resultado", lambda s: int((s == "Defectuoso").sum())),
                                   Revisión=("resultado", lambda s: int((s == "Revisión manual").sum())),
                                   Última=("fecha_hora", "max"))
        g["FPY"] = g["Aprobadas"] / g["Inspecciones"] * 100
        st.dataframe(g.sort_values("Última", ascending=False),
                     column_config={"FPY": st.column_config.ProgressColumn("FPY", format="%.0f %%",
                                                                           min_value=0, max_value=100)})


# ------------------------------------------------------------------ PREMIUM · Reportes y certificados
def page_reports(user):
    if not require_premium(user, "Reportes de calidad"):
        return
    admin = user["rol"] == "Administrador"
    head("Reportes y certificados", "Evidencia lista para entregar a tus clientes o a una auditoría.", premium=True)
    uid = None if admin else user["id"]
    t1, t2 = st.tabs(["Certificado de calidad por lote", "Exportar a Excel"])
    with t1:
        lts = db.lotes(uid)
        if not lts:
            st.info("Aún no hay lotes inspeccionados.")
        else:
            nombres = [l["lote"] for l in lts]
            pre = st.session_state.pop("rep_lote", None)
            idx = nombres.index(pre) if pre in nombres else 0
            lote = st.selectbox("Lote", nombres, index=idx,
                                format_func=lambda x: f"{x}  ·  {next(l['n'] for l in lts if l['lote'] == x)} inspecciones")
            filas = db.list_inspections(usuario_id=uid, lote_exacto=lote)
            n = len(filas)
            ap = sum(f["resultado"] == "Aprobado" for f in filas)
            de = sum(f["resultado"] == "Defectuoso" for f in filas)
            kpis([("Inspecciones", n), ("First Pass Yield", pct(ap, n), "", COLOR["Aprobado"]),
                  ("Defectuosas", de, "", COLOR["Defectuoso"]),
                  ("Revisión manual", n - ap - de, "", COLOR["Revisión manual"])])
            st.write("")
            empresa = st.text_input("Empresa que aparece en el certificado",
                                    value=user.get("empresa") or "", key=f"emp_{lote}")
            try:
                pdf = reportes.reporte_lote(lote, filas, empresa, f"{user['nombre']} ({user['correo']})",
                                            float(db.get_config()["umbral_confianza"]))
                st.download_button("Descargar certificado PDF", pdf, file_name=f"certificado_{lote}.pdf",
                                   mime="application/pdf", type="primary", icon=":material/picture_as_pdf:")
            except Exception as e:
                st.error(f"No se pudo generar el certificado ({e}).")
    with t2:
        rango = st.date_input("Periodo", value=(date.today() - timedelta(days=30), date.today()), key="xl_f")
        ini, fin = _rango(rango)
        rows = db.list_inspections(usuario_id=uid, fecha_ini=ini, fecha_fin=fin)
        if not rows:
            st.info("No hay inspecciones en el periodo.")
        else:
            df = _table(rows, admin)
            res = pd.DataFrame(rows).groupby("lote").agg(
                Inspecciones=("id", "count"), Aprobadas=("resultado", lambda s: int((s == "Aprobado").sum())),
                Defectuosas=("resultado", lambda s: int((s == "Defectuoso").sum())),
                Revision_manual=("resultado", lambda s: int((s == "Revisión manual").sum())))
            res["FPY"] = (res["Aprobadas"] / res["Inspecciones"]).round(3)
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as xw:
                df.to_excel(xw, sheet_name="Inspecciones", index=False)
                res.to_excel(xw, sheet_name="Resumen por lote")
            st.caption(f"{len(df)} inspecciones en el periodo.")
            st.download_button("Descargar Excel", buf.getvalue(), file_name="visionai_inspecciones.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               type="primary", icon=":material/table_view:")


# ------------------------------------------------------------------ Mi plan (suscripción)
def page_plan(user):
    if user["rol"] == "Administrador":
        go("Suscripciones")
    cfg = db.get_config()
    pb, pp, impl = float(cfg["precio_basico"]), float(cfg["precio_profesional"]), float(cfg["cuota_implementacion"])
    lb, lp = int(cfg["limite_basico_mes"]), int(cfg["limite_profesional_mes"])
    premium = db.es_premium(user)
    head("Mi plan " + plan_chip(user), "Suscripción mensual por planta. Precios en MXN, sin IVA.")
    usadas = db.inspecciones_mes(user["id"])
    if premium:
        st.success(f"Plan **Profesional** vigente hasta el **{user.get('plan_vence') or '—'}** · "
                   f"{usadas:,} de {lp:,} inspecciones usadas este mes.")
    else:
        st.info(f"Plan **Básico** · {usadas:,} de {lb:,} inspecciones usadas este mes.")

    c1, c2 = st.columns(2, gap="large")
    c1.markdown(
        f"""<div class="plan-card"><div class="muted">BÁSICO</div>
        <div class="precio">${pb:,.0f} <span class="muted">MXN/mes</span></div>
        <div class="muted">Para iniciar la inspección con IA en una línea.</div><ul>
        <li>✅ Inspección individual con IA</li><li>✅ Resultado, defecto, confianza y zona marcada</li>
        <li>✅ Historial propio y reporte PDF por inspección</li><li>✅ Hasta {lb:,} inspecciones al mes</li>
        <li>❌ Inspección por lote</li><li>❌ Analítica de calidad</li><li>❌ Certificados por lote y Excel</li>
        <li>❌ Revisión humana trazable</li></ul></div>""", unsafe_allow_html=True)
    c2.markdown(
        f"""<div class="plan-card destacado"><span class="chip chip-premium">PREMIUM</span>
        <div class="muted" style="margin-top:.4rem">PROFESIONAL</div>
        <div class="precio">${pp:,.0f} <span class="muted">MXN/mes</span></div>
        <div class="muted">Para plantas con varios operadores y clientes que piden evidencia.</div><ul>
        <li>✅ Todo lo del plan Básico</li><li>✅ <b>Hasta {lp:,} inspecciones al mes</b> y multiusuario</li>
        <li>✅ Inspección por lote (hasta {MAX_LOTE} fotos)</li>
        <li>✅ Analítica: FPY, Pareto, tendencias y desempeño por lote</li>
        <li>✅ Certificado de calidad PDF por lote</li><li>✅ Exportación a Excel</li>
        <li>✅ Revisión humana trazable</li></ul></div>""", unsafe_allow_html=True)
    st.caption(f"Ambos planes incluyen una cuota única de implementación de ${impl:,.0f} MXN por cliente nuevo "
               "(kit de cámara, iluminación LED y fixture, ajuste del modelo y capacitación de 1 día).")

    st.write("")
    if not premium:
        st.subheader("Solicitar cambio al plan Profesional")
        with st.form("suscribir"):
            empresa = st.text_input("Empresa *", value=user.get("empresa") or "")
            nota = st.text_input("Comentario (opcional)", placeholder="Ej. Tenemos 2 líneas SMT y 4 inspectores.")
            ok = st.checkbox("Entiendo que es una suscripción de demostración: no se realiza ningún cobro y el "
                             "administrador activa el plan.")
            if st.form_submit_button("Enviar solicitud", type="primary"):
                if not empresa.strip():
                    st.error("Captura el nombre de la empresa.")
                elif not ok:
                    st.error("Confirma la casilla para continuar.")
                else:
                    good, msg = db.solicitar_suscripcion(user["id"], "Mensual", pp, empresa, nota)
                    (st.success if good else st.warning)(msg)
    hist = db.list_suscripciones(user["id"])
    if hist:
        st.subheader("Mis solicitudes y suscripciones")
        h = pd.DataFrame(hist)
        h["plan"] = h["plan"].map(lambda x: db.NOMBRE_PLAN.get(x, x))
        st.dataframe(h[["fecha_solicitud", "plan", "periodo", "monto", "estado", "fecha_inicio", "fecha_fin"]]
                     .rename(columns={"fecha_solicitud": "Solicitud", "plan": "Plan", "periodo": "Periodo",
                                      "monto": "Monto (MXN/mes)", "estado": "Estado", "fecha_inicio": "Inicio",
                                      "fecha_fin": "Vence"}), hide_index=True)


# ------------------------------------------------------------------ P06 Administración
def page_users(user):
    require_role(user, "Administrador")
    head("Usuarios", "Crea cuentas, asigna roles y activa o desactiva accesos.")
    users = db.list_users()
    df = pd.DataFrame(users)
    df["Estado"] = df["activo"].map({1: "Activo", 0: "Inactivo"})
    df["Plan"] = [("Profesional" if db.es_premium(u) and u["rol"] != "Administrador" else
                   ("Todo incluido" if u["rol"] == "Administrador" else "Básico")) for u in users]
    st.dataframe(df[["id", "nombre", "correo", "empresa", "rol", "Plan", "Estado", "creado"]]
                 .rename(columns={"id": "ID", "nombre": "Nombre", "correo": "Correo", "empresa": "Empresa",
                                  "rol": "Rol", "creado": "Creado"}), hide_index=True)

    t1, t2 = st.tabs(["Crear usuario", "Editar / Activar-Desactivar"])
    with t1:
        with st.form("crear", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            nombre = c1.text_input("Nombre *")
            correo = c2.text_input("Correo *")
            empresa = c3.text_input("Empresa")
            c4, c5, c6, c7 = st.columns(4)
            rol = c4.selectbox("Rol *", ROLES)
            activo = c5.selectbox("Estado *", ["Activo", "Inactivo"]) == "Activo"
            plan = c6.selectbox("Plan", db.PLANES)
            pwd = c7.text_input("Contraseña inicial *", type="password")
            if st.form_submit_button("Guardar", type="primary"):
                faltan = [n for n, v in (("Nombre", nombre.strip()), ("Correo", correo.strip()),
                                         ("Contraseña", pwd)) if not v]
                if faltan:
                    st.error("Campos obligatorios vacíos: " + ", ".join(faltan))
                elif "@" not in correo:
                    st.error("Correo no válido.")
                elif len(pwd) < 6:
                    st.error("La contraseña debe tener al menos 6 caracteres.")
                else:
                    ok, msg = db.create_user(nombre, correo, pwd, rol, activo, plan, empresa)
                    (st.success if ok else st.error)(msg)
                    if ok:
                        time.sleep(0.6)
                        st.rerun()
    with t2:
        opciones = {f"{u['nombre']} · {u['correo']}": u for u in users}
        sel = opciones[st.selectbox("Usuario", list(opciones))]
        with st.form("editar"):
            k = sel["id"]
            c1, c2, c3, c4 = st.columns(4)
            nombre = c1.text_input("Nombre", value=sel["nombre"], key=f"en_{k}")
            empresa = c2.text_input("Empresa", value=sel.get("empresa") or "", key=f"ee_{k}")
            rol = c3.selectbox("Rol", ROLES, index=ROLES.index(sel["rol"]), key=f"er_{k}")
            activo = c4.selectbox("Estado", ["Activo", "Inactivo"], index=0 if sel["activo"] else 1,
                                  key=f"ea_{k}") == "Activo"
            nueva = st.text_input("Restablecer contraseña (opcional)", type="password", key=f"ep_{k}")
            if st.form_submit_button("Guardar cambios", type="primary"):
                quita_admin = sel["rol"] == "Administrador" and sel["activo"] and (rol != "Administrador" or not activo)
                if not nombre.strip():
                    st.error("El nombre no puede quedar vacío.")
                elif quita_admin and db.count_active_admins() <= 1:
                    st.error("Debe quedar al menos un administrador activo.")
                elif nueva and len(nueva) < 6:
                    st.error("La contraseña debe tener al menos 6 caracteres.")
                else:
                    db.update_user(sel["id"], nombre, rol, activo, empresa)
                    if nueva:
                        db.change_password(sel["id"], nueva)
                    st.success("Usuario actualizado.")
                    time.sleep(0.6)
                    st.rerun()


def page_subscriptions(user):
    require_role(user, "Administrador")
    head("Suscripciones", "Aprueba cambios al plan Profesional (Premium) y administra los planes de tus clientes.")
    cfg = db.get_config()
    subs = db.list_suscripciones()
    activas = [s for s in subs if s["estado"] == "Activa" and (s["fecha_fin"] or "") >= date.today().isoformat()]
    pend = [s for s in subs if s["estado"] == "Pendiente"]
    mrr = sum(s["monto"] / (12 if s["periodo"] == "Anual" else 1) for s in activas)
    kpis([("Clientes Profesional activos", len(activas)), ("Solicitudes pendientes", len(pend)),
          ("MRR del plan Profesional", f"${mrr:,.0f}", "MXN/mes (suscripciones activas)"),
          ("Precio Profesional", f"${float(cfg['precio_profesional']):,.0f}", "MXN / mes por planta")])
    st.write("")
    st.subheader("Solicitudes pendientes")
    if not pend:
        st.caption("No hay solicitudes pendientes.")
    for s in pend:
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.markdown(f"**{s['usuario']}** · {s['correo']}  \n{s['empresa'] or '—'} · Plan {db.NOMBRE_PLAN.get(s['plan'], s['plan'])} "
                        f"{s['periodo']} · ${s['monto']:,.0f} MXN · solicitado {s['fecha_solicitud']}"
                        + (f"  \n_{s['nota']}_" if s.get("nota") else ""))
            if c2.button("Aprobar", key=f"ap_{s['id']}", type="primary", icon=":material/check:"):
                ok, msg = db.resolver_suscripcion(s["id"], True)
                st.toast(msg)
                st.rerun()
            if c3.button("Rechazar", key=f"re_{s['id']}", icon=":material/close:"):
                ok, msg = db.resolver_suscripcion(s["id"], False)
                st.toast(msg)
                st.rerun()

    st.subheader("Historial de suscripciones")
    if subs:
        st.dataframe(pd.DataFrame(subs)[["id", "usuario", "empresa", "plan", "periodo", "monto", "estado",
                                         "fecha_inicio", "fecha_fin"]]
                     .rename(columns={"id": "ID", "usuario": "Cliente", "empresa": "Empresa", "plan": "Plan",
                                      "periodo": "Periodo", "monto": "Monto (MXN)", "estado": "Estado",
                                      "fecha_inicio": "Inicio", "fecha_fin": "Vence"}), hide_index=True)
    if activas:
        with st.form("cancelar"):
            op = {f"#{s['id']} · {s['usuario']} · vence {s['fecha_fin']}": s["id"] for s in activas}
            sel = st.selectbox("Cancelar una suscripción activa", list(op))
            if st.form_submit_button("Cancelar suscripción"):
                db.cancelar_suscripcion(op[sel])
                st.success("Suscripción cancelada; el cliente regresa al plan Básico.")
                time.sleep(0.6)
                st.rerun()

    st.subheader("Asignar plan manualmente")
    ops = {f"{u['nombre']} · {u['correo']}": u for u in db.list_users() if u["rol"] == "Operador"}
    if ops:
        with st.form("asignar"):
            c1, c2 = st.columns([2, 1])
            u = ops[c1.selectbox("Cliente", list(ops))]
            plan = c2.selectbox("Plan", ["Profesional · 30 días", "Profesional · 365 días", "Básico"])
            if st.form_submit_button("Aplicar", type="primary"):
                if plan.startswith("Profesional"):
                    db.set_plan(u["id"], "Premium", 30 if "30" in plan else 365)
                else:
                    db.set_plan(u["id"], "Básico")
                st.success("Plan actualizado.")


def page_config(user):
    require_role(user, "Administrador")
    head("Configuración", "Parámetros del modelo, del plan Básico y referencias por número de parte.")
    cfg = db.get_config()
    with st.form("cfg"):
        c1, c2 = st.columns(2)
        umbral = c1.slider("Umbral de confianza", 0.30, 0.99, float(cfg["umbral_confianza"]), 0.01,
                           help="Por debajo de este valor el resultado queda en 'Revisión manual'.")
        version = c2.text_input("Versión del modelo", value=cfg["version_modelo"])
        c3, c4, c5 = st.columns(3)
        pb = c3.number_input("Precio plan Básico (MXN/mes)", 0, 100000, int(float(cfg["precio_basico"])), 10)
        pp = c4.number_input("Precio plan Profesional (MXN/mes)", 0, 100000, int(float(cfg["precio_profesional"])), 10)
        impl = c5.number_input("Cuota de implementación (MXN, única)", 0, 100000,
                               int(float(cfg["cuota_implementacion"])), 100)
        c6, c7 = st.columns(2)
        lb = c6.number_input("Inspecciones al mes · Básico", 1, 100000, int(cfg["limite_basico_mes"]))
        lp = c7.number_input("Inspecciones al mes · Profesional", 1, 100000, int(cfg["limite_profesional_mes"]))
        if st.form_submit_button("Guardar", type="primary"):
            db.set_config("umbral_confianza", round(umbral, 2))
            db.set_config("version_modelo", version.strip() or "visionai-mlp-v2")
            for k, v in (("precio_basico", pb), ("precio_profesional", pp), ("cuota_implementacion", impl),
                         ("limite_basico_mes", lb), ("limite_profesional_mes", lp)):
                db.set_config(k, int(v))
            st.success("Configuración guardada.")

    st.subheader("Estado del modelo")
    if ai.model_available():
        m = get_model()
        st.success(f"Modelo cargado: `{m.version}` · clases: "
                   + ", ".join(ai.nombre_es(c) for c in m.clases if c != "ruido"))
        met = ai.metricas()
        if met:
            items = [("Exactitud por imagen (test)", f"{met['nivel_imagen']['exactitud']*100:.1f}%"),
                     ("Defectos bien localizados", f"{met['deteccion_defectos']['tasa']*100:.1f}%"),
                     ("Imágenes de entrenamiento", met["imagenes"]["train"] + met["imagenes"]["val"])]
            kpis(items)
            if met.get("por_dataset"):
                st.write("")
                pdset = pd.DataFrame({k: {"Imágenes de prueba": v["imagenes"],
                                          "Exactitud por imagen": f"{v['exactitud']*100:.1f}%",
                                          "Defectos bien clasificados": f"{v['deteccion_defectos']['tasa']*100:.1f}%"}
                                      for k, v in met["por_dataset"].items()}).T
                st.dataframe(pdset)
            pc = pd.DataFrame(met["por_clase"]).T.rename(index=ai.nombre_es)
            pc.columns = ["Precisión", "Recall", "F1", "Soporte"]
            with st.expander("Métricas por clase (conjunto de prueba)"):
                st.dataframe(pc)
    else:
        st.error("No se encontró `models/visionai_pcb.npz`. Ejecuta `entrenar_modelo.py`.")

    st.subheader("Referencias por número de parte")
    st.caption("La IA compara cada foto contra la imagen de referencia (tarjeta sin defectos) de su número de parte.")
    refs = ai.partes()
    if refs:
        cols = st.columns(min(5, len(refs)))
        for i, p in enumerate(refs):
            path = os.path.join(ai.REF_DIR, f"{p}.png")
            cols[i % len(cols)].image(miniatura_ref(p, os.path.getmtime(path)), caption=p)
    with st.form("nueva_ref", clear_on_submit=True):
        st.markdown("**Agregar referencia**")
        c1, c2 = st.columns([1, 2])
        nombre = c1.text_input("Número de parte *", placeholder="PCB-E500")
        up = c2.file_uploader("Foto de la tarjeta sin defectos (JPG/PNG) *", type=["jpg", "jpeg", "png"])
        if st.form_submit_button("Guardar referencia"):
            limpio = "".join(ch for ch in nombre.strip().upper() if ch.isalnum() or ch in "-_")
            if not limpio or up is None:
                st.error("Captura el número de parte y la imagen.")
            else:
                try:
                    ai.guardar_referencia(limpio, Image.open(up))
                    st.success(f"Referencia {limpio} guardada.")
                except (UnidentifiedImageError, OSError):
                    st.error("La imagen no es válida.")


def page_profile(user):
    head("Mi perfil " + plan_chip(user), "Datos de tu cuenta y cambio de contraseña.")
    with st.container(border=True):
        st.markdown(f"**Nombre:** {user['nombre']}  \n**Correo:** {user['correo']}  \n**Rol:** {user['rol']}  \n"
                    f"**Empresa:** {user.get('empresa') or '—'}")
    with st.form("pwd", clear_on_submit=True):
        st.subheader("Cambiar contraseña")
        actual = st.text_input("Contraseña actual", type="password")
        nueva = st.text_input("Nueva contraseña", type="password")
        conf = st.text_input("Confirmar nueva contraseña", type="password")
        if st.form_submit_button("Guardar", type="primary"):
            ok_user, _ = db.authenticate(user["correo"], actual)
            if not ok_user:
                st.error("La contraseña actual no es correcta.")
            elif len(nueva) < 6:
                st.error("La nueva contraseña debe tener al menos 6 caracteres.")
            elif nueva != conf:
                st.error("Las contraseñas no coinciden.")
            else:
                db.change_password(user["id"], nueva)
                st.success("Contraseña actualizada.")


# ------------------------------------------------------------------ router
def main():
    user = current_user()
    if not user:
        page_login()
        return

    secciones = NAV[user["rol"]]
    menu = [p for _, items in secciones for p in items]
    page = st.session_state.get("page", "Dashboard")
    premium = db.es_premium(user)
    with st.sidebar:
        st.markdown('<div class="brand"><div class="logo">🔍</div><div><div class="name">VisionAI Inspect</div>'
                    '<div class="sub">PCB Edition</div></div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="user-box"><b>{user["nombre"]}</b><br><small>{user["rol"]}'
                    f'{" · " + user["empresa"] if user.get("empresa") else ""}</small><br>{plan_chip(user)}</div>',
                    unsafe_allow_html=True)
        for sec, items in secciones:
            st.markdown(f'<div class="nav-sec">{sec}{" ⭐" if sec == "Premium" else ""}</div>',
                        unsafe_allow_html=True)
            for item in items:
                etiqueta = item + ("  🔒" if item in PREMIUM and not premium else "")
                if st.button(etiqueta, key=f"nav_{item}", icon=ICON.get(item),
                             type="primary" if item == page else "secondary"):
                    st.session_state.pop("detail_id", None)
                    if st.session_state.get("pending", {}).get("saved_id"):
                        st.session_state.pop("pending")
                    go(item)
        st.divider()
        if st.button("Cerrar sesión", icon=":material/logout:"):
            logout()
        if not ai.model_available():
            st.caption("⚠️ Modelo no disponible")

    routes = {
        "Dashboard": lambda: page_dashboard(user),
        "Nueva inspección": lambda: page_new(user),
        "Historial": lambda: page_history(user, global_view=False),
        "Inspecciones": lambda: page_history(user, global_view=True),
        "Inspección por lote": lambda: page_batch(user),
        "Analítica": lambda: page_analytics(user),
        "Reportes de calidad": lambda: page_reports(user),
        "Mi plan": lambda: page_plan(user),
        "Usuarios": lambda: page_users(user),
        "Suscripciones": lambda: page_subscriptions(user),
        "Configuración": lambda: page_config(user),
        "Mi perfil": lambda: page_profile(user),
    }
    if page not in menu:
        st.error("⛔ Acceso no autorizado.")
        page = "Dashboard"
        st.session_state["page"] = page
    routes[page]()


main()

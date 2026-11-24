"""VisionAI Inspect - PCB Edition  |  MVP en Streamlit
Instituto Tecnológico de Sonora - Global Project

Pantallas: P01 Login · P02 Dashboard · P03 Nueva inspección · P04 Resultado
           P05 Historial/Detalle · P06 Administración (Usuarios / Configuración) · Mi perfil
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

st.set_page_config(page_title="VisionAI Inspect", page_icon="🔍", layout="wide")

SESSION_MINUTES = 60
MAX_MB = 10
ROLES = ["Operador", "Administrador"]
COLOR = {"Aprobado": "#16a34a", "Defectuoso": "#dc2626", "Revisión manual": "#d97706"}

MENU = {
    "Operador": ["Dashboard", "Nueva inspección", "Historial", "Mi perfil"],
    "Administrador": ["Dashboard", "Nueva inspección", "Inspecciones", "Usuarios", "Configuración"],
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
    from PIL import Image as _I
    return _I.open(os.path.join(ai.REF_DIR, f"{parte}.png")).convert("RGB")


_init()

st.markdown(
    """
    <style>
    .badge {display:inline-block;padding:.35rem .9rem;border-radius:999px;color:#fff;
            font-weight:700;font-size:1.1rem;}
    .muted {color:#6b7280;font-size:.9rem;}
    div[data-testid="stMetric"] {background:rgba(127,127,127,.08);padding:.8rem 1rem;border-radius:.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def badge(resultado):
    return f'<span class="badge" style="background:{COLOR.get(resultado, "#6b7280")}">{resultado.upper()}</span>'


def fmt_conf(c):
    return "—" if c is None or pd.isna(c) else f"{c*100:.1f}%"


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
    # Revalida contra la base: si lo desactivaron o cambiaron su rol, se aplica de inmediato.
    fresh = db.get_user(u["id"])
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


def go(page):
    st.session_state["page"] = page
    st.rerun()


# ------------------------------------------------------------------ P01 Login
def page_login():
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown("## 🔍 VisionAI Inspect")
        st.markdown('<p class="muted">PCB Edition · Inspección visual con IA</p>', unsafe_allow_html=True)
        if st.session_state.get("login_msg"):
            st.warning(st.session_state.pop("login_msg"))
        with st.form("login"):
            correo = st.text_input("Correo electrónico")
            pwd = st.text_input("Contraseña", type="password")
            ok = st.form_submit_button("Iniciar sesión", type="primary")
        if ok:
            if not correo.strip() or not pwd:
                st.error("Captura tu correo y contraseña.")
                return
            user, msg = db.authenticate(correo, pwd)
            if not user:
                st.error(msg)
                return
            st.session_state["user"] = user
            st.session_state["last_activity"] = time.time()
            st.session_state["page"] = "Dashboard"
            st.rerun()
        with st.expander("Cuentas de prueba"):
            st.caption("Administrador: admin@visionai.com · Admin123!\n\n"
                       "Operador: operador@visionai.com · Operador123!\n\n"
                       "Cámbialas en Mi perfil / Usuarios antes de compartir el link.")


# ------------------------------------------------------------------ P02 Dashboard
def page_dashboard(user):
    admin = user["rol"] == "Administrador"
    st.title("Dashboard administrativo" if admin else "Mi dashboard")
    uid = None if admin else user["id"]
    s = db.stats(uid)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total inspecciones", s["total"])
    c2.metric("Aprobadas", s["aprobadas"])
    c3.metric("Defectuosas", s["defectuosas"])
    c4.metric("Revisión manual", s["revision"])

    b1, b2, b3 = st.columns([1, 1, 3])
    if b1.button("➕ Nueva inspección", type="primary"):
        go("Nueva inspección")
    if b2.button("📋 " + ("Inspecciones" if admin else "Ver historial")):
        go("Inspecciones" if admin else "Historial")

    st.subheader("Últimas inspecciones")
    rows = db.list_inspections(usuario_id=uid, limit=8)
    if not rows:
        st.info("Aún no hay inspecciones registradas. Empieza con **Nueva inspección**.")
        return
    df = _table(rows, admin)
    st.dataframe(df, hide_index=True)

    if admin and s["total"]:
        st.subheader("Defectos más frecuentes")
        todas = pd.DataFrame(db.list_inspections())
        d = todas[todas["resultado"] == "Defectuoso"]["tipo_defecto"].str.split(", ").explode()
        if len(d):
            st.bar_chart(d.value_counts())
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
def page_new(user):
    st.title("Nueva inspección")
    cfg = db.get_config()
    umbral = float(cfg["umbral_confianza"])
    if not ai.model_available() or not ai.partes():
        st.error("⛔ El modelo de IA no está disponible (falta `models/visionai_pcb.npz` o las imágenes de "
                 "`referencias/`). No es posible ejecutar inspecciones.")
        return

    if st.session_state.get("pending"):
        page_result(user)
        return

    form_v = st.session_state.get("form_v", 0)
    c1, c2 = st.columns(2)
    lote = c1.text_input("Número de lote *", key=f"lote_{form_v}", placeholder="PCB-001")
    parte = c2.selectbox("Número de parte *", [ai.AUTO] + ai.partes(), key=f"parte_{form_v}",
                         help="Si eliges 'Detectar automáticamente', el sistema compara contra todas las referencias.")
    up = st.file_uploader("Cargar imagen * (JPG o PNG)", type=["jpg", "jpeg", "png"], key=f"img_{form_v}")

    img = None
    if up is not None:
        if up.size > MAX_MB * 1024 * 1024:
            st.error(f"La imagen supera {MAX_MB} MB. Usa una imagen más ligera.")
        else:
            try:
                img = Image.open(up)
                img.load()
                st.image(img, caption="Vista previa", width=520)
            except (UnidentifiedImageError, OSError):
                st.error("El archivo está dañado o no es una imagen JPG/PNG válida.")

    b1, b2, _ = st.columns([1, 1, 4])
    analizar = b1.button("🔍 Analizar", type="primary")
    if b2.button("Limpiar"):
        st.session_state["form_v"] = form_v + 1
        st.rerun()

    if analizar:
        faltan = [n for n, v in (("Número de lote", lote.strip()), ("Imagen", img)) if not v]
        if faltan:
            st.error("Falta: " + ", ".join(faltan))
            return
        with st.spinner("Analizando la PCB con el modelo…"):
            try:
                r = ai.predict(get_model(), img, umbral, parte)
            except Exception as e:  # error del modelo: no se guarda nada
                st.error(f"Ocurrió un error al procesar la imagen. Intenta nuevamente. ({e})")
                return
        r.update({"lote": lote.strip(), "numero_parte": r.get("parte") or ("" if parte == ai.AUTO else parte),
                  "original": img.convert("RGB"), "version_modelo": cfg["version_modelo"], "umbral": umbral})
        st.session_state["pending"] = r
        st.rerun()


# ------------------------------------------------------------------ P04 Resultado
def page_result(user):
    r = st.session_state["pending"]
    saved_id = r.get("saved_id")
    st.subheader("Resultado de inspección")
    st.markdown(f"**Inspección:** {db.fmt_id(saved_id) if saved_id else 'sin guardar'} · "
                f"**Lote:** {r['lote']} · **No. parte:** {r['numero_parte'] or '—'}")
    c1, c2, c3 = st.columns(3)
    c1.markdown("Estado<br>" + badge(r["resultado"]), unsafe_allow_html=True)
    c2.metric("Tipo de defecto", r["tipo_defecto"])
    c3.metric("Confianza", fmt_conf(r["confianza"]))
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
    st.caption(f"Modelo: {r['version_modelo']} · Tarea: {r['tarea']}")

    b1, b2, b3, _ = st.columns([1, 1, 1, 3])
    if not saved_id:
        if b1.button("💾 Guardar", type="primary"):
            fname = uuid.uuid4().hex
            p_orig = os.path.join(db.IMG_DIR, f"{fname}.jpg")
            p_mark = os.path.join(db.IMG_DIR, f"{fname}_marcada.jpg")
            r["original"].save(p_orig, quality=90)
            r["imagen_marcada"].convert("RGB").save(p_mark, quality=90)
            new_id = db.save_inspection(user["id"], r["lote"], r["numero_parte"], r["resultado"],
                                        r["tipo_defecto"], r["confianza"], p_orig, p_mark,
                                        r["version_modelo"],
                                        {"detecciones": r["detecciones"], "umbral": r["umbral"],
                                         "tarea": r["tarea"]})
            r["saved_id"] = new_id
            st.session_state["flash"] = f"✅ Inspección guardada correctamente: {db.fmt_id(new_id)}"
            st.rerun()
    else:
        st.success(st.session_state.pop("flash", f"Inspección guardada: {db.fmt_id(saved_id)}"))
        if b1.button("Ver detalle"):
            st.session_state.pop("pending")
            st.session_state["detail_id"] = saved_id
            go("Inspecciones" if user["rol"] == "Administrador" else "Historial")
    if b2.button("Nueva inspección"):
        st.session_state.pop("pending")
        st.session_state["form_v"] = st.session_state.get("form_v", 0) + 1
        st.rerun()
    if b3.button("Ver historial"):
        st.session_state.pop("pending")
        go("Inspecciones" if user["rol"] == "Administrador" else "Historial")


# ------------------------------------------------------------------ P05 Historial y detalle
def page_history(user, global_view=False):
    if global_view:
        require_role(user, "Administrador")
    st.title("Inspecciones (todas)" if global_view else "Mi historial")
    uid = None if global_view else user["id"]

    if st.session_state.get("detail_id"):
        show_detail(user, st.session_state["detail_id"])
        return

    fv = st.session_state.get("filt_v", 0)
    c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1])
    rango = c1.date_input("Fecha", value=(date.today() - timedelta(days=30), date.today()), key=f"f_{fv}")
    lote = c2.text_input("Lote", key=f"l_{fv}")
    res = c3.selectbox("Resultado", ["Todos", "Aprobado", "Defectuoso", "Revisión manual"], key=f"r_{fv}")
    c4.write("")
    if c4.button("Limpiar filtros"):
        st.session_state["filt_v"] = fv + 1
        st.rerun()
    if isinstance(rango, (list, tuple)):
        ini = rango[0] if len(rango) > 0 else None
        fin = rango[1] if len(rango) > 1 else None
    else:
        ini, fin = rango, None

    rows = db.list_inspections(usuario_id=uid, fecha_ini=ini, fecha_fin=fin, lote=lote, resultado=res)
    if not rows:
        st.info("No se encontraron inspecciones con los filtros seleccionados.")
        return

    df = _table(rows, global_view)
    st.dataframe(df, hide_index=True)
    st.download_button("⬇️ Descargar reporte (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="reporte_inspecciones.csv", mime="text/csv")

    opciones = {db.fmt_id(r["id"]) + f" · {r['lote']} · {r['resultado']}": r["id"] for r in rows}
    d1, d2 = st.columns([3, 1])
    sel = d1.selectbox("Selecciona una inspección", list(opciones))
    d2.write("")
    if d2.button("Ver detalle", type="primary"):
        st.session_state["detail_id"] = opciones[sel]
        st.rerun()


def show_detail(user, insp_id):
    r = db.get_inspection(insp_id)
    # Regla de propiedad: el operador solo ve sus registros.
    if not r or (user["rol"] != "Administrador" and r["usuario_id"] != user["id"]):
        st.session_state.pop("detail_id", None)
        st.error("⛔ Acceso no autorizado.")
        return
    if st.button("← Regresar"):
        st.session_state.pop("detail_id", None)
        st.rerun()
    st.subheader(f"Detalle {db.fmt_id(r['id'])}")
    st.markdown(badge(r["resultado"]), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lote", r["lote"])
    c2.metric("No. parte", r["numero_parte"] or "—")
    c3.metric("Defecto", r["tipo_defecto"] or "—")
    c4.metric("Confianza", fmt_conf(r["confianza"]))
    st.caption(f"Fecha: {r['fecha_hora']} · Usuario: {r['usuario']} · Modelo: {r['version_modelo']}")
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

    reporte = io.StringIO()
    reporte.write("VisionAI Inspect - Reporte de inspección\n")
    for k, v in (("ID", db.fmt_id(r["id"])), ("Fecha", r["fecha_hora"]), ("Usuario", r["usuario"]),
                 ("Lote", r["lote"]), ("Número de parte", r["numero_parte"] or "—"),
                 ("Resultado", r["resultado"]), ("Tipo de defecto", r["tipo_defecto"]),
                 ("Confianza", fmt_conf(r["confianza"])), ("Umbral", fmt_conf(det.get("umbral"))),
                 ("Versión del modelo", r["version_modelo"])):
        reporte.write(f"{k}: {v}\n")
    st.download_button("⬇️ Descargar reporte", reporte.getvalue().encode("utf-8"),
                       file_name=f"{db.fmt_id(r['id'])}.txt", mime="text/plain")


# ------------------------------------------------------------------ P06 Administración
def page_users(user):
    require_role(user, "Administrador")
    st.title("Usuarios")
    users = db.list_users()
    df = pd.DataFrame(users)
    df["Estado"] = df["activo"].map({1: "Activo", 0: "Inactivo"})
    st.dataframe(df[["id", "nombre", "correo", "rol", "Estado", "creado"]]
                 .rename(columns={"id": "ID", "nombre": "Nombre", "correo": "Correo", "rol": "Rol",
                                  "creado": "Creado"}), hide_index=True)

    t1, t2 = st.tabs(["➕ Crear usuario", "✏️ Editar / Activar-Desactivar"])
    with t1:
        with st.form("crear", clear_on_submit=True):
            c1, c2 = st.columns(2)
            nombre = c1.text_input("Nombre *")
            correo = c2.text_input("Correo *")
            c3, c4, c5 = st.columns(3)
            rol = c3.selectbox("Rol *", ROLES)
            activo = c4.selectbox("Estado *", ["Activo", "Inactivo"]) == "Activo"
            pwd = c5.text_input("Contraseña inicial *", type="password")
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
                    ok, msg = db.create_user(nombre, correo, pwd, rol, activo)
                    (st.success if ok else st.error)(msg)
                    if ok:
                        time.sleep(0.6)
                        st.rerun()
    with t2:
        opciones = {f"{u['nombre']} · {u['correo']}": u for u in users}
        sel = opciones[st.selectbox("Usuario", list(opciones))]
        with st.form("editar"):
            c1, c2, c3 = st.columns(3)
            k = sel["id"]
            nombre = c1.text_input("Nombre", value=sel["nombre"], key=f"en_{k}")
            rol = c2.selectbox("Rol", ROLES, index=ROLES.index(sel["rol"]), key=f"er_{k}")
            activo = c3.selectbox("Estado", ["Activo", "Inactivo"], index=0 if sel["activo"] else 1,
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
                    db.update_user(sel["id"], nombre, rol, activo)
                    if nueva:
                        db.change_password(sel["id"], nueva)
                    st.success("Usuario actualizado.")
                    time.sleep(0.6)
                    st.rerun()


def page_config(user):
    require_role(user, "Administrador")
    st.title("Configuración")
    cfg = db.get_config()
    with st.form("cfg"):
        umbral = st.slider("Umbral de confianza", 0.30, 0.99, float(cfg["umbral_confianza"]), 0.01,
                           help="Por debajo de este valor el resultado queda en 'Revisión manual'.")
        version = st.text_input("Versión del modelo", value=cfg["version_modelo"])
        if st.form_submit_button("Guardar", type="primary"):
            db.set_config("umbral_confianza", round(umbral, 2))
            db.set_config("version_modelo", version.strip() or "visionai-mlp-v1")
            st.success("Configuración guardada.")

    st.subheader("Estado del modelo")
    if ai.model_available():
        m = get_model()
        st.success(f"Modelo cargado: `{m.version}` · clases: "
                   + ", ".join(ai.nombre_es(c) for c in m.clases if c != "ruido"))
        met = ai.metricas()
        if met:
            c1, c2, c3 = st.columns(3)
            c1.metric("Exactitud por imagen (test)", f"{met['nivel_imagen']['exactitud']*100:.1f}%")
            c2.metric("Defectos localizados y bien clasificados", f"{met['deteccion_defectos']['tasa']*100:.1f}%")
            c3.metric("Imágenes de entrenamiento", met["imagenes"]["train"] + met["imagenes"]["val"])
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
        cols = st.columns(min(4, len(refs)))
        for i, p in enumerate(refs):
            path = os.path.join(ai.REF_DIR, f"{p}.png")
            cols[i % len(cols)].image(miniatura_ref(p, os.path.getmtime(path)), caption=p)
    with st.form("nueva_ref", clear_on_submit=True):
        st.markdown("**Agregar referencia**")
        c1, c2 = st.columns([1, 2])
        nombre = c1.text_input("Número de parte *", placeholder="PCB-E500")
        up = c2.file_uploader("Imagen de la tarjeta sin defectos (JPG/PNG) *", type=["jpg", "jpeg", "png"])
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
    st.title("Mi perfil")
    st.write(f"**Nombre:** {user['nombre']}  \n**Correo:** {user['correo']}  \n**Rol:** {user['rol']}")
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

    menu = MENU[user["rol"]]
    page = st.session_state.get("page", "Dashboard")
    with st.sidebar:
        st.markdown("### 🔍 VisionAI Inspect")
        st.caption(f"{user['nombre']} · {user['rol']}")
        for item in menu:
            if st.button(item, key=f"nav_{item}", type="primary" if item == page else "secondary"):
                st.session_state.pop("detail_id", None)
                if st.session_state.get("pending", {}).get("saved_id"):
                    st.session_state.pop("pending")
                go(item)
        st.divider()
        if st.button("Cerrar sesión"):
            logout()
        if not ai.model_available():
            st.caption("⚠️ Modelo no disponible")

    routes = {
        "Dashboard": lambda: page_dashboard(user),
        "Nueva inspección": lambda: page_new(user),
        "Historial": lambda: page_history(user, global_view=False),
        "Inspecciones": lambda: page_history(user, global_view=True),
        "Usuarios": lambda: page_users(user),
        "Configuración": lambda: page_config(user),
        "Mi perfil": lambda: page_profile(user),
    }
    if page not in menu:
        st.error("⛔ Acceso no autorizado.")
        page = "Dashboard"
        st.session_state["page"] = page
    routes[page]()


main()

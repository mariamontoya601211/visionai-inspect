"""Capa de persistencia (SQLite) para VisionAI Inspect - PCB Edition.

Tablas: usuarios, inspecciones, configuracion, bitacora_acceso, suscripciones y revisiones.
Las contraseñas se guardan como hash PBKDF2-SHA256 con sal (nunca en texto visible).
"""
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from datetime import date, datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMG_DIR = os.path.join(DATA_DIR, "images")
DB_PATH = os.path.join(DATA_DIR, "visionai.db")

DEFAULT_CONFIG = {
    "umbral_confianza": "0.80",
    "version_modelo": "visionai-mlp-v2",
    # Precios y límites del modelo financiero (VisionAI_Inspect_Modelo_Financiero.xlsx, hoja Supuestos)
    "precio_basico": "2990",            # MXN por planta al mes
    "precio_profesional": "5990",       # MXN por planta al mes (plan Profesional = funciones Premium)
    "cuota_implementacion": "5000",     # MXN, pago único por cliente nuevo
    "limite_basico_mes": "1000",        # inspecciones al mes
    "limite_profesional_mes": "3000",   # inspecciones al mes
}
PLANES = ["Básico", "Premium"]          # "Premium" se muestra como plan Profesional
NOMBRE_PLAN = {"Básico": "Básico", "Premium": "Profesional"}


def _conn():
    os.makedirs(IMG_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


# ---------------------------------------------------------------- contraseñas
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return f"pbkdf2${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return hmac.compare_digest(dk.hex(), digest)


# ---------------------------------------------------------------- esquema
def init_db(admin_email="admin@visionai.com", admin_password="Admin123!",
            demo_operator=True):
    con = _conn()
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS usuarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nombre TEXT NOT NULL,
            correo TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            rol TEXT NOT NULL CHECK (rol IN ('Operador', 'Administrador')),
            activo INTEGER NOT NULL DEFAULT 1,
            creado TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS inspecciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha_hora TEXT NOT NULL,
            usuario_id INTEGER NOT NULL REFERENCES usuarios(id),
            lote TEXT NOT NULL,
            numero_parte TEXT,
            resultado TEXT NOT NULL,
            tipo_defecto TEXT,
            confianza REAL,
            ruta_imagen TEXT,
            ruta_marcada TEXT,
            version_modelo TEXT,
            detalles TEXT
        );
        CREATE TABLE IF NOT EXISTS configuracion (
            clave TEXT PRIMARY KEY,
            valor TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS bitacora_acceso (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha_hora TEXT NOT NULL,
            correo TEXT,
            resultado TEXT
        );
        CREATE TABLE IF NOT EXISTS suscripciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            usuario_id INTEGER NOT NULL REFERENCES usuarios(id),
            plan TEXT NOT NULL,
            periodo TEXT NOT NULL,
            monto REAL NOT NULL,
            empresa TEXT,
            estado TEXT NOT NULL,            -- Pendiente, Activa, Rechazada, Cancelada
            fecha_solicitud TEXT NOT NULL,
            fecha_inicio TEXT,
            fecha_fin TEXT,
            nota TEXT
        );
        CREATE TABLE IF NOT EXISTS revisiones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspeccion_id INTEGER NOT NULL REFERENCES inspecciones(id),
            usuario_id INTEGER NOT NULL REFERENCES usuarios(id),
            fecha_hora TEXT NOT NULL,
            resultado_revisado TEXT NOT NULL,
            defecto_revisado TEXT,
            comentario TEXT
        );
        """
    )
    # migración: columnas de plan en usuarios (bases creadas con la versión anterior)
    cols = {r["name"] for r in con.execute("PRAGMA table_info(usuarios)")}
    if "plan" not in cols:
        con.execute("ALTER TABLE usuarios ADD COLUMN plan TEXT NOT NULL DEFAULT 'Básico'")
    if "plan_vence" not in cols:
        con.execute("ALTER TABLE usuarios ADD COLUMN plan_vence TEXT")
    if "empresa" not in cols:
        con.execute("ALTER TABLE usuarios ADD COLUMN empresa TEXT")
    for k, v in DEFAULT_CONFIG.items():
        con.execute("INSERT OR IGNORE INTO configuracion (clave, valor) VALUES (?, ?)", (k, v))

    # Cuentas iniciales: se crea cada una que no exista (también en bases de la versión anterior).
    def existe(correo):
        return con.execute("SELECT 1 FROM usuarios WHERE correo = ?", (correo,)).fetchone() is not None

    now = _now()
    if con.execute("SELECT COUNT(*) FROM usuarios").fetchone()[0] == 0:
        con.execute(
            "INSERT INTO usuarios (nombre, correo, password_hash, rol, activo, creado) VALUES (?,?,?,?,1,?)",
            ("Administrador", admin_email.lower(), hash_password(admin_password), "Administrador", now),
        )
    if demo_operator:
        if not existe("operador@visionai.com"):
            con.execute(
                "INSERT INTO usuarios (nombre, correo, password_hash, rol, activo, creado, plan, empresa) "
                "VALUES (?,?,?,?,1,?,?,?)",
                ("Operador Demo", "operador@visionai.com", hash_password("Operador123!"), "Operador", now,
                 "Básico", "Electrónica del Norte"),
            )
        if not existe("premium@visionai.com"):
            vence = (date.today() + timedelta(days=30)).isoformat()
            cur = con.execute(
                "INSERT INTO usuarios (nombre, correo, password_hash, rol, activo, creado, plan, plan_vence, empresa) "
                "VALUES (?,?,?,?,1,?,?,?,?)",
                ("Cliente Premium", "premium@visionai.com", hash_password("Premium123!"), "Operador", now,
                 "Premium", vence, "Manufacturas SMT del Pacífico"),
            )
            con.execute(
                "INSERT INTO suscripciones (usuario_id, plan, periodo, monto, empresa, estado, fecha_solicitud, "
                "fecha_inicio, fecha_fin, nota) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (cur.lastrowid, "Premium", "Mensual", float(DEFAULT_CONFIG["precio_profesional"]),
                 "Manufacturas SMT del Pacífico", "Activa", now, date.today().isoformat(), vence,
                 "Cuenta de demostración"),
            )
    # la versión anterior guardaba otra versión del modelo
    con.execute("UPDATE configuracion SET valor = ? WHERE clave = 'version_modelo' AND valor = 'visionai-mlp-v1'",
                (DEFAULT_CONFIG["version_modelo"],))
    con.commit()
    con.close()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- usuarios
def authenticate(correo: str, password: str):
    """Devuelve (usuario_dict | None, mensaje)."""
    correo = (correo or "").strip().lower()
    con = _conn()
    row = con.execute("SELECT * FROM usuarios WHERE correo = ?", (correo,)).fetchone()
    if row is None or not verify_password(password, row["password_hash"]):
        res, user, msg = "credenciales_invalidas", None, "Correo o contraseña incorrectos."
    elif not row["activo"]:
        res, user, msg = "cuenta_inactiva", None, "La cuenta está desactivada. Contacta al administrador."
    else:
        res, user, msg = "exito", dict(row), "ok"
    con.execute("INSERT INTO bitacora_acceso (fecha_hora, correo, resultado) VALUES (?,?,?)",
                (_now(), correo, res))
    con.commit()
    con.close()
    if user:
        user.pop("password_hash", None)
    return user, msg


_CAMPOS_USUARIO = "id, nombre, correo, rol, activo, creado, plan, plan_vence, empresa"


def get_user(user_id: int):
    con = _conn()
    row = con.execute(f"SELECT {_CAMPOS_USUARIO} FROM usuarios WHERE id = ?", (user_id,)).fetchone()
    con.close()
    return dict(row) if row else None


def list_users():
    con = _conn()
    rows = con.execute(f"SELECT {_CAMPOS_USUARIO} FROM usuarios ORDER BY id").fetchall()
    con.close()
    return [dict(r) for r in rows]


def create_user(nombre, correo, password, rol, activo=True, plan="Básico", empresa=""):
    con = _conn()
    try:
        vence = (date.today() + timedelta(days=30)).isoformat() if plan == "Premium" else None
        con.execute(
            "INSERT INTO usuarios (nombre, correo, password_hash, rol, activo, creado, plan, plan_vence, empresa) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (nombre.strip(), correo.strip().lower(), hash_password(password), rol, int(activo), _now(),
             plan, vence, (empresa or "").strip()),
        )
        con.commit()
        return True, "Usuario creado correctamente."
    except sqlite3.IntegrityError:
        return False, "Ya existe un usuario con ese correo."
    finally:
        con.close()


def update_user(user_id, nombre, rol, activo, empresa=None):
    con = _conn()
    con.execute("UPDATE usuarios SET nombre = ?, rol = ?, activo = ? WHERE id = ?",
                (nombre.strip(), rol, int(activo), user_id))
    if empresa is not None:
        con.execute("UPDATE usuarios SET empresa = ? WHERE id = ?", (empresa.strip(), user_id))
    con.commit()
    con.close()


# ---------------------------------------------------------------- planes y suscripciones
def es_premium(user) -> bool:
    """El administrador siempre tiene las funciones Premium; el operador, si su plan está vigente."""
    if not user:
        return False
    if user.get("rol") == "Administrador":
        return True
    if user.get("plan") != "Premium":
        return False
    vence = user.get("plan_vence")
    return not vence or vence >= date.today().isoformat()


def set_plan(user_id, plan, dias=None):
    vence = (date.today() + timedelta(days=dias)).isoformat() if plan == "Premium" and dias else None
    con = _conn()
    con.execute("UPDATE usuarios SET plan = ?, plan_vence = ? WHERE id = ?", (plan, vence, user_id))
    con.commit()
    con.close()


def solicitar_suscripcion(usuario_id, periodo, monto, empresa, nota=""):
    con = _conn()
    abierta = con.execute("SELECT COUNT(*) FROM suscripciones WHERE usuario_id = ? AND estado = 'Pendiente'",
                          (usuario_id,)).fetchone()[0]
    if abierta:
        con.close()
        return False, "Ya tienes una solicitud pendiente de aprobación."
    con.execute("INSERT INTO suscripciones (usuario_id, plan, periodo, monto, empresa, estado, fecha_solicitud, nota) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (usuario_id, "Premium", periodo, float(monto), (empresa or "").strip(), "Pendiente", _now(), nota))
    if empresa:
        con.execute("UPDATE usuarios SET empresa = ? WHERE id = ?", (empresa.strip(), usuario_id))
    con.commit()
    con.close()
    return True, "Solicitud enviada. El administrador la activará en breve."


def list_suscripciones(usuario_id=None):
    q = ("SELECT s.*, u.nombre AS usuario, u.correo FROM suscripciones s JOIN usuarios u ON u.id = s.usuario_id")
    p = []
    if usuario_id is not None:
        q += " WHERE s.usuario_id = ?"
        p.append(usuario_id)
    con = _conn()
    rows = con.execute(q + " ORDER BY s.id DESC", p).fetchall()
    con.close()
    return [dict(r) for r in rows]


def resolver_suscripcion(sus_id, aprobar: bool):
    con = _conn()
    s = con.execute("SELECT * FROM suscripciones WHERE id = ?", (sus_id,)).fetchone()
    if not s or s["estado"] != "Pendiente":
        con.close()
        return False, "La solicitud ya no está pendiente."
    if aprobar:
        dias = 365 if s["periodo"] == "Anual" else 30
        ini, fin = date.today(), date.today() + timedelta(days=dias)
        con.execute("UPDATE suscripciones SET estado='Activa', fecha_inicio=?, fecha_fin=? WHERE id=?",
                    (ini.isoformat(), fin.isoformat(), sus_id))
        con.execute("UPDATE usuarios SET plan='Premium', plan_vence=? WHERE id=?", (fin.isoformat(), s["usuario_id"]))
        msg = "Suscripción activada."
    else:
        con.execute("UPDATE suscripciones SET estado='Rechazada' WHERE id=?", (sus_id,))
        msg = "Solicitud rechazada."
    con.commit()
    con.close()
    return True, msg


def cancelar_suscripcion(sus_id):
    con = _conn()
    s = con.execute("SELECT * FROM suscripciones WHERE id = ?", (sus_id,)).fetchone()
    if s:
        con.execute("UPDATE suscripciones SET estado='Cancelada', fecha_fin=? WHERE id=?",
                    (date.today().isoformat(), sus_id))
        con.execute("UPDATE usuarios SET plan='Básico', plan_vence=NULL WHERE id=?", (s["usuario_id"],))
        con.commit()
    con.close()


def limite_mensual(user):
    """Inspecciones al mes incluidas en el plan (None = sin límite para el administrador)."""
    if user.get("rol") == "Administrador":
        return None
    cfg = get_config()
    return int(cfg["limite_profesional_mes"] if es_premium(user) else cfg["limite_basico_mes"])


def inspecciones_mes(usuario_id):
    con = _conn()
    n = con.execute("SELECT COUNT(*) FROM inspecciones WHERE usuario_id = ? AND "
                    "strftime('%Y-%m', fecha_hora) = strftime('%Y-%m', 'now', 'localtime')", (usuario_id,)).fetchone()[0]
    con.close()
    return n


def change_password(user_id, new_password):
    con = _conn()
    con.execute("UPDATE usuarios SET password_hash = ? WHERE id = ?", (hash_password(new_password), user_id))
    con.commit()
    con.close()


def count_active_admins():
    con = _conn()
    n = con.execute("SELECT COUNT(*) FROM usuarios WHERE rol='Administrador' AND activo=1").fetchone()[0]
    con.close()
    return n


# ---------------------------------------------------------------- configuración
def get_config():
    con = _conn()
    rows = con.execute("SELECT clave, valor FROM configuracion").fetchall()
    con.close()
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({r["clave"]: r["valor"] for r in rows})
    return cfg


def set_config(clave, valor):
    con = _conn()
    con.execute("INSERT INTO configuracion (clave, valor) VALUES (?, ?) "
                "ON CONFLICT(clave) DO UPDATE SET valor = excluded.valor", (clave, str(valor)))
    con.commit()
    con.close()


# ---------------------------------------------------------------- inspecciones
def fmt_id(n: int) -> str:
    return f"INS-{n:04d}"


def save_inspection(usuario_id, lote, numero_parte, resultado, tipo_defecto, confianza,
                    ruta_imagen, ruta_marcada, version_modelo, detalles):
    con = _conn()
    cur = con.execute(
        """INSERT INTO inspecciones (fecha_hora, usuario_id, lote, numero_parte, resultado, tipo_defecto,
               confianza, ruta_imagen, ruta_marcada, version_modelo, detalles)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), usuario_id, lote.strip(), (numero_parte or "").strip(), resultado, tipo_defecto,
         confianza, ruta_imagen, ruta_marcada, version_modelo, json.dumps(detalles, ensure_ascii=False)),
    )
    con.commit()
    new_id = cur.lastrowid
    con.close()
    return new_id


def list_inspections(usuario_id=None, fecha_ini=None, fecha_fin=None, lote=None, resultado=None, limit=None,
                     lote_exacto=None, numero_parte=None):
    """usuario_id=None devuelve todas (solo para Administrador)."""
    q = ["SELECT i.*, u.nombre AS usuario FROM inspecciones i JOIN usuarios u ON u.id = i.usuario_id WHERE 1=1"]
    p = []
    if usuario_id is not None:
        q.append("AND i.usuario_id = ?"); p.append(usuario_id)
    if fecha_ini:
        q.append("AND date(i.fecha_hora) >= date(?)"); p.append(str(fecha_ini))
    if fecha_fin:
        q.append("AND date(i.fecha_hora) <= date(?)"); p.append(str(fecha_fin))
    if lote:
        q.append("AND i.lote LIKE ?"); p.append(f"%{lote.strip()}%")
    if resultado and resultado != "Todos":
        q.append("AND i.resultado = ?"); p.append(resultado)
    if lote_exacto:
        q.append("AND i.lote = ?"); p.append(lote_exacto)
    if numero_parte and numero_parte != "Todos":
        q.append("AND i.numero_parte = ?"); p.append(numero_parte)
    q.append("ORDER BY i.id DESC")
    if limit:
        q.append("LIMIT ?"); p.append(int(limit))
    con = _conn()
    rows = con.execute(" ".join(q), p).fetchall()
    con.close()
    return [dict(r) for r in rows]


def get_inspection(insp_id):
    con = _conn()
    row = con.execute("SELECT i.*, u.nombre AS usuario FROM inspecciones i JOIN usuarios u "
                      "ON u.id = i.usuario_id WHERE i.id = ?", (insp_id,)).fetchone()
    con.close()
    return dict(row) if row else None


def stats(usuario_id=None):
    con = _conn()
    where, p = ("WHERE usuario_id = ?", [usuario_id]) if usuario_id is not None else ("", [])
    rows = con.execute(f"SELECT resultado, COUNT(*) n FROM inspecciones {where} GROUP BY resultado", p).fetchall()
    con.close()
    d = {r["resultado"]: r["n"] for r in rows}
    return {
        "total": sum(d.values()),
        "aprobadas": d.get("Aprobado", 0),
        "defectuosas": d.get("Defectuoso", 0),
        "revision": d.get("Revisión manual", 0),
    }


# ---------------------------------------------------------------- revisiones humanas (Premium)
def add_revision(inspeccion_id, usuario_id, resultado, defecto, comentario):
    """La corrección queda como un registro separado: el resultado original de la IA no se modifica."""
    con = _conn()
    con.execute("INSERT INTO revisiones (inspeccion_id, usuario_id, fecha_hora, resultado_revisado, "
                "defecto_revisado, comentario) VALUES (?,?,?,?,?,?)",
                (inspeccion_id, usuario_id, _now(), resultado, defecto, (comentario or "").strip()))
    con.commit()
    con.close()


def list_revisiones(inspeccion_id):
    con = _conn()
    rows = con.execute("SELECT r.*, u.nombre AS usuario FROM revisiones r JOIN usuarios u ON u.id = r.usuario_id "
                       "WHERE r.inspeccion_id = ? ORDER BY r.id DESC", (inspeccion_id,)).fetchall()
    con.close()
    return [dict(r) for r in rows]


def lotes(usuario_id=None):
    con = _conn()
    q, p = "SELECT lote, COUNT(*) n, MAX(fecha_hora) ultima FROM inspecciones", []
    if usuario_id is not None:
        q += " WHERE usuario_id = ?"
        p.append(usuario_id)
    rows = con.execute(q + " GROUP BY lote ORDER BY ultima DESC", p).fetchall()
    con.close()
    return [dict(r) for r in rows]

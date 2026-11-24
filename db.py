"""Capa de persistencia (SQLite) para VisionAI Inspect - PCB Edition.

Tablas: usuarios, inspecciones, configuracion y bitacora_acceso.
Las contraseñas se guardan como hash PBKDF2-SHA256 con sal (nunca en texto visible).
"""
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMG_DIR = os.path.join(DATA_DIR, "images")
DB_PATH = os.path.join(DATA_DIR, "visionai.db")

DEFAULT_CONFIG = {
    "umbral_confianza": "0.80",
    "version_modelo": "visionai-mlp-v1",
}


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
        """
    )
    for k, v in DEFAULT_CONFIG.items():
        con.execute("INSERT OR IGNORE INTO configuracion (clave, valor) VALUES (?, ?)", (k, v))

    if con.execute("SELECT COUNT(*) FROM usuarios").fetchone()[0] == 0:
        now = _now()
        con.execute(
            "INSERT INTO usuarios (nombre, correo, password_hash, rol, activo, creado) VALUES (?,?,?,?,1,?)",
            ("Administrador", admin_email.lower(), hash_password(admin_password), "Administrador", now),
        )
        if demo_operator:
            con.execute(
                "INSERT INTO usuarios (nombre, correo, password_hash, rol, activo, creado) VALUES (?,?,?,?,1,?)",
                ("Operador Demo", "operador@visionai.com", hash_password("Operador123!"), "Operador", now),
            )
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


def get_user(user_id: int):
    con = _conn()
    row = con.execute("SELECT id, nombre, correo, rol, activo, creado FROM usuarios WHERE id = ?",
                      (user_id,)).fetchone()
    con.close()
    return dict(row) if row else None


def list_users():
    con = _conn()
    rows = con.execute("SELECT id, nombre, correo, rol, activo, creado FROM usuarios ORDER BY id").fetchall()
    con.close()
    return [dict(r) for r in rows]


def create_user(nombre, correo, password, rol, activo=True):
    con = _conn()
    try:
        con.execute(
            "INSERT INTO usuarios (nombre, correo, password_hash, rol, activo, creado) VALUES (?,?,?,?,?,?)",
            (nombre.strip(), correo.strip().lower(), hash_password(password), rol, int(activo), _now()),
        )
        con.commit()
        return True, "Usuario creado correctamente."
    except sqlite3.IntegrityError:
        return False, "Ya existe un usuario con ese correo."
    finally:
        con.close()


def update_user(user_id, nombre, rol, activo):
    con = _conn()
    con.execute("UPDATE usuarios SET nombre = ?, rol = ?, activo = ? WHERE id = ?",
                (nombre.strip(), rol, int(activo), user_id))
    con.commit()
    con.close()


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


def list_inspections(usuario_id=None, fecha_ini=None, fecha_fin=None, lote=None, resultado=None, limit=None):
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

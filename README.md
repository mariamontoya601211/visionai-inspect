# VisionAI Inspect – PCB Edition (MVP)

App en Streamlit del Entregable 3: login con roles, nueva inspección con IA, resultado con confianza y zona marcada, historial con filtros y administración de usuarios. Los datos se guardan en SQLite. **El modelo ya viene entrenado**: no hay modo demo.

## ¿En qué orden corro todo?

El dataset ya está generado y el modelo ya está entrenado, así que **solo tienes que publicar la app**. Los pasos 0A y 0B son opcionales y sirven solo si quieres volver a generar todo desde cero.

| Paso | Qué haces | Dónde |
|---|---|---|
| 0A (opcional) | `python generar_dataset.py` → crea `dataset/` (800 imágenes) | tu computadora |
| 0B (opcional) | `pip install -r requirements-entrenamiento.txt` y luego `python entrenar_modelo.py` → crea `models/visionai_pcb.npz` y `models/metricas.json` | tu computadora |
| 1 | Sube esta carpeta a un repositorio de GitHub (**sin** la carpeta `dataset/`) | github.com |
| 2 | Publica en Streamlit Community Cloud (ver abajo) | share.streamlit.io |
| 3 | Entra con el link y prueba con las fotos de `imagenes_prueba/` | navegador |

### Publicar con un link fijo (gratis)

1. En GitHub crea un repositorio nuevo, por ejemplo `visionai-inspect`.
2. Sube todos los archivos de esta carpeta: `app.py`, `db.py`, `model.py`, `vision.py`, `requirements.txt`, `.streamlit/`, `models/`, `referencias/` e `imagenes_prueba/`. Desde la web de GitHub: *Add file → Upload files*, arrastra todo y confirma con *Commit*.
3. Entra a **https://share.streamlit.io**, inicia sesión con GitHub y elige **Create app → Deploy a public app from GitHub**.
4. Elige tu repositorio, la rama `main` y el archivo `app.py`. Si quieres, personaliza el subdominio, por ejemplo `visionai-inspect.streamlit.app`.
5. Presiona **Deploy** y espera 2 o 3 minutos.

Listo: el link siempre es el mismo y funciona desde computadora o celular. Cada cambio que subas a GitHub se publica solo.

### Probar en tu computadora (opcional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cuentas iniciales

| Rol | Correo | Contraseña |
|---|---|---|
| Administrador | admin@visionai.com | Admin123! |
| Operador | operador@visionai.com | Operador123! |

## Cómo probarla

1. Inicia sesión y abre **Nueva inspección**.
2. Captura un número de lote y elige el número de parte. Puedes dejar **Detectar automáticamente**.
3. Sube una foto de `imagenes_prueba/` y presiona **Analizar**. En `imagenes_prueba/respuestas.csv` está el defecto real de cada foto, para que puedas comparar.
4. Revisa el resultado y presiona **Guardar**. Después consúltalo en **Historial**.

`PCB-B200_186.jpg` es un caso difícil a propósito: la IA no alcanza el 80 % de confianza y la manda a **Revisión manual**. Sirve para demostrar el manejo de incertidumbre.

## Cómo funciona la IA

Se usa la misma idea que el dataset DeepPCB, que compara una plantilla contra la placa inspeccionada:

1. **Referencia:** cada número de parte tiene una foto de la tarjeta sin defectos ("golden board") en `referencias/`.
2. **Alineación:** la foto del celular se alinea con la referencia (algoritmo ECC), lo que corrige giro, desplazamiento y escala.
3. **Corrección de luz:** se igualan el brillo, el color, las sombras y la viñeta.
4. **Diferencias:** se marcan las zonas que cambiaron, con una tolerancia de 1 px para ignorar bordes.
5. **Red neuronal (MLP 256-128):** clasifica cada zona como uno de los 5 defectos o como "ruido" (falsa alarma), y entrega su probabilidad.
6. **Reglas del entregable:**
   - Un defecto con confianza ≥ umbral (80 %) → **Defectuoso**.
   - Hallazgos con confianza menor → **Revisión manual**.
   - Una foto que no coincide con la referencia → **Revisión manual**.
   - Sin hallazgos → **Aprobado**.

### Dataset (sintético)

`generar_dataset.py` dibuja 4 PCB ensambladas (PCB-A100, B200, C300 y D400) con resistencias, capacitores, diodos, LEDs, electrolíticos e ICs. Luego crea 200 fotos de cada una:

- **22 % sin defecto.** El resto con 1 a 3 defectos de estas clases: componente faltante, componente desplazado, orientación o polaridad incorrecta, problema de soldadura (puentes o exceso) y componente dañado (quemado, grieta o astillado).
- **Simulación de foto con celular:** giro de ±3°, desplazamiento, escala, brillo, temperatura de color, sombras, viñeta, ruido y desenfoque.
- **División:** 560 de entrenamiento, 120 de validación y 120 de prueba.
- **Etiquetas:** cajas en formato YOLO (`dataset/labels`, `data.yaml`), por si después quieren entrenar YOLOv8.

### Resultados en el conjunto de prueba (120 fotos que el modelo nunca vio)

| Métrica | Valor |
|---|---|
| Exactitud por imagen (Aprobado / Defectuoso) | **98.3 %** |
| Tarjetas buenas aprobadas correctamente | 34 / 34 |
| Tarjetas defectuosas detectadas | 84 / 86 (1 en revisión manual, 1 no detectada) |
| Defectos localizados y bien clasificados | 142 / 148 (95.9 %) |

| Clase | Precisión | Recall |
|---|---|---|
| Componente faltante | 92.9 % | 92.9 % |
| Componente desplazado | 97.4 % | 92.5 % |
| Orientación incorrecta | 100 % | 100 % |
| Problema de soldadura | 100 % | 100 % |
| Componente dañado | 87.9 % | 93.5 % |

El detalle está en `models/metricas.json` y en la pantalla **Configuración** (solo para el administrador).

## Limitaciones (para mencionarlas en la presentación)

- **Dataset sintético.** El modelo está entrenado con placas dibujadas por computadora. Con fotos de tarjetas reales habría que tomar fotos, agregar su referencia y volver a entrenar. Es justo el "dataset principal" que plantea el entregable.
- **Nuevas referencias.** Desde **Configuración**, el administrador puede subir la referencia de un número de parte nuevo, por ejemplo la foto de una tarjeta real buena. Las fotos de esa tarjeta deben tomarse con el mismo encuadre aproximado.
- **Plan gratuito de Streamlit:** las inspecciones guardadas y los usuarios nuevos se borran cuando la app se reinicia, por ejemplo al subir cambios o tras días sin uso. Además, la app se "duerme" si nadie la abre en varios días; ábranla unos minutos antes de presentar.

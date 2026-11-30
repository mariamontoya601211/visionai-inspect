# VisionAI Inspect – PCB Edition

App en Streamlit del Entregable 3 (Global Project, ITSON): inspección visual de tarjetas electrónicas (PCBA) con IA, desde el navegador y con la foto de un celular.

- **MVP (todos los planes):** inicio de sesión con roles, nueva inspección con IA, resultado con confianza y zona marcada, historial con filtros, reporte PDF por inspección y administración de usuarios.
- **Sección Premium (clientes con suscripción):** inspección por lote, analítica de calidad, certificado de calidad PDF por lote, exportación a Excel, revisión humana trazable e inspecciones ilimitadas.

El modelo **ya viene entrenado**: solo hay que publicar la app.

---

## 1. Publicar la app (link fijo y gratis)

1. En **github.com** crea un repositorio nuevo, por ejemplo `visionai-inspect` (público).
2. Sube **todo el contenido de esta carpeta** (*Add file → Upload files*, arrastra los archivos y carpetas y confirma con *Commit changes*). Debe quedar así en la raíz del repositorio:

   ```
   app.py  db.py  model.py  vision.py  reportes.py  requirements.txt
   .streamlit/config.toml
   models/  referencias/  imagenes_prueba/  datos_placa_real/
   generar_dataset_real.py  generar_dataset.py  entrenar_modelo.py  requirements-entrenamiento.txt
   ```

   > La carpeta `.streamlit` empieza con punto y en algunas computadoras está oculta. Si no se sube al arrastrar, créala en GitHub con *Add file → Create new file* y escribe como nombre `.streamlit/config.toml`; luego pega su contenido.

3. Entra a **https://share.streamlit.io**, inicia sesión con GitHub y elige **Create app → Deploy a public app from GitHub**.
4. Selecciona tu repositorio, la rama `main` y el archivo `app.py`. En *App URL* puedes escribir `visionai-inspect` para que el link sea `https://visionai-inspect.streamlit.app`.
5. Presiona **Deploy** y espera de 2 a 4 minutos.

**¿Ya tenías la app publicada en ese link?** Solo reemplaza los archivos del repositorio por los de esta carpeta (*Upload files* sobrescribe los que tienen el mismo nombre) y Streamlit se actualiza solo en uno o dos minutos. Si la app aparece "dormida", ábrela y presiona *Yes, get this app back up!*.

## 2. Cuentas de demostración

| Perfil | Correo | Contraseña | Qué ve |
|---|---|---|---|
| Administrador | admin@visionai.com | Admin123! | Todo, incluido Premium, Usuarios, Suscripciones y Configuración |
| Operador – plan Básico | operador@visionai.com | Operador123! | MVP; las opciones Premium aparecen con candado |
| Cliente Premium | premium@visionai.com | Premium123! | MVP + sección Premium |

## 3. Guion sugerido para la demostración

1. **Operador Básico:** Nueva inspección → lote `L-001` → sube `imagenes_prueba/PCB-Q100_…jpg` → **Analizar** → **Guardar** → Ver detalle → Descargar reporte PDF. Abre *Analítica* y observa la invitación a Premium.
2. **Suscripción:** como operador, en *Mi plan* envía la solicitud Premium (modo demostración, sin cobro). Como administrador, en *Suscripciones* presiona **Aprobar**. El operador ya ve las funciones Premium.
3. **Cliente Premium:** *Inspección por lote* → sube varias fotos de `imagenes_prueba/` → **Analizar lote** → **Guardar lote** → **Generar certificado** (PDF). Luego revisa *Analítica* (FPY, Pareto, tendencia y desempeño por lote) y registra una *Revisión humana* desde el detalle de una inspección.

En `imagenes_prueba/respuestas.csv` está el defecto real de cada foto, para comparar con el resultado de la IA. `imagenes_prueba/sinteticas/` trae fotos de las placas sintéticas de la versión anterior (PCB-A100 a D400), que también reconoce el modelo.

## 4. Planes

| | Básico | Premium |
|---|---|---|
| Precio | $0 | $1,499 MXN/mes o $14,990 MXN/año (editable en Configuración) |
| Inspección individual con IA, historial y PDF por inspección | ✅ | ✅ |
| Inspecciones al mes | 50 (editable) | Ilimitadas |
| Inspección por lote (hasta 25 fotos) | ❌ | ✅ |
| Analítica: FPY, Pareto, tendencias, desempeño por lote y por número de parte | ❌ | ✅ |
| Certificado de calidad PDF por lote y exportación a Excel | ❌ | ✅ |
| Revisión humana trazable (no modifica el resultado de la IA) | ❌ | ✅ |

Reglas: el usuario **no puede activarse el plan solo**; envía una solicitud y el administrador la aprueba (también puede asignar o cancelar planes). El acceso Premium se valida en la lógica de cada pantalla, no solo ocultando el menú. No se procesan pagos reales.

## 5. Cómo funciona la IA

Sigue la idea de DeepPCB: comparar la tarjeta inspeccionada contra una tarjeta de referencia sin defectos ("golden board") del mismo número de parte.

1. **Identificación:** si eliges *Detectar automáticamente*, se busca la referencia más parecida.
2. **Alineación:** la foto del celular se alinea con la referencia mediante puntos clave (ORB) y ECC con homografía. Así se corrigen el giro, el desplazamiento, la escala y la perspectiva.
3. **Corrección de luz:** se igualan el brillo, el color, las sombras y la viñeta.
4. **Diferencias:** se marcan las zonas que cambiaron, con una tolerancia de 1 px.
5. **Red neuronal (ensamble de 3 MLP):** clasifica cada zona como uno de los 5 defectos del Entregable o como "ruido" (falsa alarma), con su probabilidad. Usa el parche de referencia, el parche inspeccionado, el mapa de diferencias y pistas geométricas (giro de 180°, desplazamiento y pads expuestos).
6. **Reglas del Entregable:** confianza ≥ 80 % → **Defectuoso**; por debajo → **Revisión manual**; foto que no coincide con la referencia → **Revisión manual**; sin hallazgos → **Aprobado**.

## 6. Dataset principal: placa real PCB-Q100

`generar_dataset_real.py` construye el dataset a partir de la **foto real** de una tarjeta controladora de LCD (`datos_placa_real/placa_q_original.jpg`). Los 65 componentes reales están ubicados en `datos_placa_real/componentes.json`: circuitos integrados, capacitores electrolíticos, inductores, cristales y el BGA.

**Defectos inyectados sobre componentes reales** (las 5 categorías del Entregable):

| Categoría | Cómo se simula |
|---|---|
| Missing Component | Se borra el componente y quedan sus pads estañados |
| Misaligned Component | El componente se desplaza de 5 a 14 px y/o gira de 8° a 20° |
| Wrong Orientation | El componente gira 180° (pin 1 o polaridad invertidos) |
| Solder Issue | Puente de soldadura entre patas o bola/exceso de soldadura, con brillo metálico |
| Damaged Component | Quemadura, grieta, esquina astillada o capacitor abollado |

**Simulación de la estación de inspección** (celular sobre fixture con iluminación LED): giro de ±2.5°, perspectiva leve, escala de ±5 % y desplazamiento; además, exposición, balance de blancos, degradado de luz, viñeta, reflejo del LED, sombra, ruido del sensor, desenfoque o movimiento y compresión JPEG.

**División:** 1,500 imágenes (70 % entrenamiento, 15 % validación y 15 % prueba). El 22 % no tiene defectos y el resto tiene de 1 a 3. Las etiquetas vienen en formato YOLO (`labels/`, `data.yaml`), listas para entrenar YOLOv8 más adelante, como plantea el Entregable. El dataset se entrega aparte (`visionai_dataset_real.zip`) y **no se sube a GitHub**.

El modelo también se entrenó con el dataset sintético anterior (800 imágenes de PCB-A100 a D400).

### Resultados en el conjunto de prueba (imágenes que el modelo nunca vio)

**Placa real PCB-Q100 (225 fotos de prueba):**

| Métrica | Valor |
|---|---|
| Tarjetas buenas aprobadas correctamente | **43 / 43 (100 %)** |
| Tarjetas defectuosas que **no** se liberaron (Defectuoso o Revisión manual) | **181 / 182 (99.5 %)** |
| — detectadas como Defectuoso con confianza ≥ 80 % | 169 |
| — enviadas a Revisión manual por baja confianza | 12 |
| Defectos localizados y bien clasificados | **279 / 293 (95.2 %)** |

**Por clase (todas las placas):**

| Clase | Precisión | Recall |
|---|---|---|
| Componente faltante | 96.6 % | 97.7 % |
| Componente desplazado | 85.7 % | 92.8 % |
| Orientación incorrecta | 96.4 % | 90.6 % |
| Problema de soldadura | 98.9 % | 100 % |
| Componente dañado | 96.2 % | 90.4 % |

El detalle completo está en `models/metricas.json` y en **Configuración** (solo para el administrador).

**Robustez probada:** la misma foto girada hasta 15°, con escala de 0.8 a 1.1 o tomada a 4032×3024 px (celular de 12 MP) se diagnostica igual. Una foto de otra tarjeta, una imagen negra o una de ruido se mandan a **Revisión manual** ("Imagen no coincide con la referencia").

## 7. Volver a generar y entrenar (opcional)

```bash
pip install -r requirements-entrenamiento.txt
python generar_dataset_real.py      # crea dataset_real/  (≈ 2 min)
python generar_dataset.py           # opcional: dataset sintético en dataset/
python entrenar_modelo.py           # crea models/visionai_pcb.npz y models/metricas.json (≈ 15 min)
```

Para usar **otra tarjeta real**: toma una foto de la tarjeta buena en el fixture y súbela en *Configuración → Agregar referencia*. Para que el modelo aprenda sus defectos, reemplaza `datos_placa_real/placa_q_original.jpg`, actualiza las cajas de `componentes.json` y vuelve a correr los dos scripts.

## 8. Limitaciones (para mencionarlas en la presentación)

- Los defectos de la placa PCB-Q100 son **simulados sobre una foto real**, no defectos físicos. Con fotos de tarjetas realmente defectuosas habría que etiquetarlas y volver a entrenar.
- El modelo compara contra una referencia: las fotos deben tomarse con un encuadre parecido (para eso sirve el fixture). Si la foto no coincide, la app la manda a **Revisión manual** en lugar de inventar un resultado.
- El Entregable menciona YOLOv8. En el MVP se usa una red neuronal ligera porque Streamlit Community Cloud no tiene GPU y necesita respuestas rápidas. Las etiquetas YOLO ya están listas para migrar.
- **Plan gratuito de Streamlit:** las inspecciones, los usuarios nuevos y las suscripciones se borran cuando la app se reinicia (al subir cambios o tras días sin uso). Para producción se usaría una base de datos externa. Abre la app unos minutos antes de presentar.

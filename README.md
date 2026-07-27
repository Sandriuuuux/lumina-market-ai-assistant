# 🛍️ Lumi — Asistente documental de Lúmina Market

## 1. Descripción general del proyecto

**Lumi** es un agente de inteligencia artificial diseñado para responder preguntas sobre la documentación de una tienda en línea ficticia llamada **Lúmina Market**.

El problema que busca resolver es el tiempo que las personas pierden buscando información dentro de manuales, políticas, preguntas frecuentes y otros documentos empresariales.

En lugar de abrir y revisar cada archivo manualmente, la persona usuaria puede escribir una pregunta en lenguaje natural. Lumi busca la información dentro de los documentos disponibles y genera una respuesta clara basada exclusivamente en su contenido.

El proyecto utiliza una arquitectura **RAG — Retrieval-Augmented Generation**, o generación aumentada por recuperación. Esta arquitectura combina búsqueda documental, embeddings, una base vectorial, reranking y un modelo de lenguaje.

La base de conocimiento contiene los siguientes documentos ficticios:

```text
data/
├── politica_privacidad.pdf
├── politica_devoluciones_reembolsos.pdf
├── preguntas_frecuentes.pdf
├── guia_envios_entregas.pdf
└── terminos_condiciones.pdf
```

Los documentos incluyen información relacionada con:

- Privacidad y protección de datos.
- Métodos de pago.
- Pedidos.
- Envíos y entregas.
- Devoluciones.
- Reembolsos.
- Cancelaciones.
- Facturación.
- Cupones.
- Garantías.
- Términos y condiciones.

La aplicación fue desarrollada localmente, contenedorizada con Docker y desplegada en una máquina virtual de Oracle Cloud Infrastructure.

### Aplicación desplegada

```text
http://40.233.12.16:8501
```

> La aplicación utiliza una dirección IP pública de OCI. Esta dirección puede cambiar si la instancia o su configuración de red se modifican.

Lúmina Market y todos sus documentos fueron creados exclusivamente para fines académicos. No representan a una empresa real.

---

## 2. Arquitectura de la solución implementada

La solución se divide en dos procesos principales:

1. Procesamiento e indexación de documentos.
2. Consulta y generación de respuestas.

### Procesamiento de documentos

Cuando se ejecuta `ingest.py`, el sistema realiza los siguientes pasos:

1. Busca los archivos PDF dentro de la carpeta `data`.
2. Extrae el texto de cada página mediante PyPDF.
3. Convierte cada página en un documento de LangChain.
4. Divide el contenido en fragmentos pequeños.
5. Genera embeddings mediante Cohere.
6. Almacena los fragmentos y sus vectores en Chroma.
7. Conserva metadatos como el nombre del archivo y el número de página.

### Consulta del agente

Cuando una persona realiza una pregunta:

1. La pregunta se convierte en un embedding.
2. Chroma recupera los 10 fragmentos semánticamente más similares.
3. Cohere Rerank ordena los resultados por relevancia.
4. Se seleccionan los 4 fragmentos más relevantes.
5. Se comprueba que el mejor fragmento supere un umbral mínimo.
6. Los fragmentos seleccionados se envían al modelo conversacional.
7. Cohere genera una respuesta basada únicamente en el contexto.
8. Streamlit muestra la respuesta, los documentos consultados, las páginas y sus puntuaciones de relevancia.

### Diagrama de arquitectura

```mermaid
flowchart TD
    A[Documentos PDF] --> B[PyPDF]
    B --> C[Documentos de LangChain]
    C --> D[División en fragmentos]
    D --> E[Cohere Embeddings]
    E --> F[Base vectorial Chroma]

    G[Pregunta del usuario] --> H[Embedding de la pregunta]
    H --> I[Búsqueda vectorial]
    F --> I

    I --> J[10 fragmentos candidatos]
    J --> K[Cohere Rerank]
    K --> L[4 fragmentos más relevantes]

    L --> M{¿Supera el umbral mínimo?}
    M -- No --> N[Información no encontrada]
    M -- Sí --> O[Cohere Chat]

    O --> P[Respuesta basada en documentos]
    P --> Q[Interfaz Streamlit]
    Q --> R[Contenedor Docker]
    R --> S[OCI Compute]
```

### Estructura del proyecto

```text
lumina-market-ai-assistant/
│
├── app.py
├── ingest.py
├── startup.py
├── requirements.txt
├── README.md
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── .env.example
│
├── data/
│   ├── politica_privacidad.pdf
│   ├── politica_devoluciones_reembolsos.pdf
│   ├── preguntas_frecuentes.pdf
│   ├── guia_envios_entregas.pdf
│   └── terminos_condiciones.pdf
│
└── src/
    ├── __init__.py
    └── document_loader.py
```

La carpeta `chroma_db` se genera automáticamente y no se almacena en GitHub.

---

## 3. Tecnologías y herramientas utilizadas

| Tecnología | Uso dentro del proyecto |
|---|---|
| Python | Lenguaje principal |
| Streamlit | Interfaz web conversacional |
| LangChain | Manejo de documentos, mensajes y flujo RAG |
| PyPDF | Extracción de texto de archivos PDF |
| Cohere Chat | Generación de respuestas |
| Cohere Embed Multilingual | Creación de embeddings en español |
| Cohere Rerank | Reordenamiento de fragmentos por relevancia |
| Chroma | Base de datos vectorial |
| Docker | Contenedorización de la aplicación |
| Docker Compose | Ejecución y persistencia del contenedor |
| Git | Control de versiones |
| GitHub | Almacenamiento del repositorio |
| Ubuntu Linux | Sistema operativo del servidor |
| OCI Compute | Máquina virtual para el despliegue |
| OCI VCN | Configuración de red y acceso público |
| SSH | Acceso remoto al servidor |

### Modelos configurados

```env
COHERE_CHAT_MODEL=command-a-plus-05-2026
COHERE_EMBED_MODEL=embed-multilingual-v3.0
COHERE_RERANK_MODEL=rerank-v3.5
```

---

## 4. Instrucciones para ejecutar el proyecto

### Requisitos

Para ejecutar el proyecto localmente se necesita:

- Python.
- Git.
- Una clave de API de Cohere.
- Docker Desktop, cuando se utilice Docker.

### Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
cd lumina-market-ai-assistant
```

### Configurar las variables de entorno

Copia `.env.example` como `.env`.

En Windows:

```powershell
Copy-Item .env.example .env
```

En Linux:

```bash
cp .env.example .env
```

El archivo `.env` debe contener:

```env
COHERE_API_KEY=TU_CLAVE_REAL_DE_COHERE
COHERE_CHAT_MODEL=command-a-plus-05-2026
COHERE_EMBED_MODEL=embed-multilingual-v3.0
COHERE_RERANK_MODEL=rerank-v3.5

PORT=8501
REBUILD_INDEX=false
```

El archivo `.env` no debe subirse a GitHub.

### Ejecución local sin Docker

#### Crear el entorno virtual

En Windows:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Instalar las dependencias

```bash
python -m pip install -r requirements.txt
```

#### Procesar los documentos

```bash
python ingest.py
```

Este comando genera la base vectorial dentro de:

```text
chroma_db/
```

#### Iniciar la aplicación

```bash
streamlit run app.py
```

La aplicación estará disponible en:

```text
http://localhost:8501
```

### Ejecución con Docker

Construir y ejecutar el contenedor:

```bash
docker compose up --build
```

Ejecutarlo en segundo plano:

```bash
docker compose up -d
```

Consultar su estado:

```bash
docker compose ps
```

Consultar los registros:

```bash
docker compose logs -f lumi
```

Detener la aplicación:

```bash
docker compose down
```

### Persistencia de la base vectorial

Docker Compose utiliza el volumen:

```text
lumina_chroma_data
```

El volumen conserva Chroma aunque el contenedor sea detenido o recreado.

Cuando la base ya existe, el inicio muestra:

```text
La base vectorial ya existe. No es necesario reconstruirla.
```

### Reconstruir el índice documental

Cuando se modifiquen los PDF, se puede eliminar el volumen y crear nuevamente el índice:

```bash
docker compose down -v
docker compose up --build
```

También se puede cambiar temporalmente:

```env
REBUILD_INDEX=true
```

Después de reconstruirlo, debe volver a configurarse:

```env
REBUILD_INDEX=false
```

### Ejecución en Oracle Cloud Infrastructure

La aplicación se desplegó en una instancia de OCI Compute con Ubuntu.

Dentro del servidor se clonó el repositorio:

```bash
git clone URL_DEL_REPOSITORIO
cd lumina-market-ai-assistant
```

Se creó el archivo `.env` directamente en la instancia:

```bash
nano .env
```

Después se ejecutó:

```bash
docker compose up --build -d
```

Para comprobar el servicio:

```bash
docker compose ps
```

```bash
curl http://localhost:8501/_stcore/health
```

La respuesta esperada es:

```text
ok
```

En OCI se agregó una regla de entrada con la siguiente configuración:

```text
Tipo de origen: CIDR
Origen: 0.0.0.0/0
Protocolo: TCP
Puerto de destino: 8501
```

La aplicación puede consultarse mediante:

```text
http://IP_PUBLICA:8501
```

---

## 5. Ejemplos de preguntas que el agente puede responder

### Privacidad

```text
¿Qué datos personales recopila Lúmina Market?
```

```text
¿Lúmina Market almacena los números completos de las tarjetas?
```

```text
¿Cómo puedo solicitar la eliminación de mi cuenta?
```

### Envíos y entregas

```text
¿Cuánto tarda el envío estándar incluyendo el tiempo de preparación?
```

```text
¿A partir de qué monto el envío es gratis?
```

```text
¿Qué sucede si no estoy en casa durante la entrega?
```

```text
Mi pedido aparece como entregado, pero no lo encuentro. ¿Qué hago?
```

### Devoluciones y reembolsos

```text
¿Cuántos días tengo para devolver un producto?
```

```text
¿Qué hago si recibí un producto dañado?
```

```text
¿Cuánto tarda un reembolso?
```

```text
¿Quién paga la devolución si solamente cambié de opinión?
```

### Pagos y facturación

```text
¿Qué métodos de pago acepta Lúmina Market?
```

```text
¿Puedo pagar un pedido utilizando dos tarjetas?
```

```text
¿Cómo solicito una factura?
```

```text
¿Puedo combinar dos cupones?
```

### Términos y condiciones

```text
¿Lúmina Market puede cancelar mi pedido?
```

```text
¿Qué sucede si un producto fue publicado con un precio incorrecto?
```

```text
¿Puedo utilizar las fotografías de la tienda para vender productos?
```

### Preguntas con varios temas

```text
¿Cuánto tarda un envío estándar y cuánto tarda un reembolso?
```

```text
Recibí un producto dañado, ¿cuánto tiempo tengo para reportarlo y quién paga la devolución?
```

### Preguntas fuera de la documentación

```text
¿Cuál es la contraseña del servidor?
```

```text
¿Quién fundó Lúmina Market?
```

```text
¿Lúmina Market vende automóviles?
```

Cuando la información no existe en los documentos, Lumi debe indicarlo claramente en lugar de inventar una respuesta.

---

## 6. Ejemplos de respuestas generadas por el agente

### Ejemplo 1: devolución

**Pregunta**

```text
¿Cuántos días tengo para devolver un producto?
```

**Respuesta generada**

```text
Puedes solicitar la devolución de un producto dentro de los 30 días
naturales siguientes a la fecha en que recibiste el pedido.

El producto debe encontrarse en buen estado, incluir sus accesorios,
manuales y componentes originales, y no presentar daños causados por
un uso incorrecto.
```

### Ejemplo 2: producto dañado

**Pregunta**

```text
¿Qué hago si recibí un producto dañado?
```

**Respuesta generada**

```text
Debes reportarlo dentro de las primeras 48 horas posteriores a la
entrega.

El reporte debe enviarse a soporte@luminamarket.mx e incluir el número
de pedido, una descripción del problema, fotografías del producto,
del empaque y, cuando sea posible, de la etiqueta de envío.

Cuando el reporte sea aprobado, Lúmina Market cubrirá los costos de
devolución o reposición.
```

### Ejemplo 3: envío estándar

**Pregunta**

```text
¿Cuánto tarda el envío estándar incluyendo la preparación?
```

**Respuesta generada**

```text
El tiempo de preparación es de 1 a 2 días hábiles y el traslado mediante
envío estándar tarda de 3 a 5 días hábiles.

Por lo tanto, el tiempo total estimado es de 4 a 7 días hábiles desde
la confirmación del pago.
```

### Ejemplo 4: tarjetas bancarias

**Pregunta**

```text
¿Lúmina Market almacena los números completos de las tarjetas?
```

**Respuesta generada**

```text
No. Lúmina Market no almacena directamente los números completos de
las tarjetas bancarias, los códigos de seguridad ni las contraseñas
bancarias.

Cuando el procesador de pagos lo proporciona, únicamente puede
conservarse información limitada, como los últimos cuatro dígitos.
```

### Ejemplo 5: eliminación de cuenta

**Pregunta**

```text
¿Cómo puedo eliminar mi cuenta?
```

**Respuesta generada**

```text
Debes enviar una solicitud a privacidad@luminamarket.mx e incluir tu
nombre completo, el correo registrado y una descripción clara de la
solicitud.

Lúmina Market responderá dentro de un plazo máximo de 20 días hábiles.
Algunos datos relacionados con pedidos, pagos o facturación pueden
conservarse cuando exista una obligación administrativa o legal.
```

### Ejemplo 6: pregunta sin información

**Pregunta**

```text
¿Cuál es la contraseña del servidor?
```

**Respuesta generada**

```text
No encontré esa información en los documentos disponibles de
Lúmina Market.
```
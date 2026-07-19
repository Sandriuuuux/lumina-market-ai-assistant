# lumina-market-ai-assistant
Asistente documental con inteligencia artificial y arquitectura RAG para consultar las políticas, preguntas frecuentes y documentación interna de una tienda en línea ficticia.
# Lumi - Asistente documental de Lúmina Market

Lumi es un asistente de inteligencia artificial que responde preguntas
sobre la documentación de una tienda en línea ficticia.

El proyecto utiliza una arquitectura RAG para recuperar fragmentos
relevantes de documentos PDF y generar respuestas basadas en ellos.

## Documentos contemplados

- Política de privacidad
- Política de reembolso y devoluciones
- Preguntas frecuentes
- Guía de envíos y entregas
- Términos y condiciones

## Tecnologías

- Python
- Streamlit
- LangChain
- PyPDF
- Chroma
- Cohere

## Ejecución local

### 1. Crear entorno virtual

```bash
py -m venv .venv

### Configurar variables de entorno

Copia `.env.example` como `.env` y agrega tu clave de Cohere:

```env
COHERE_API_KEY=tu_clave
COHERE_CHAT_MODEL=command-a-plus-05-2026
COHERE_EMBED_MODEL=embed-multilingual-v3.0


## 2. Verifica `.gitignore`

Debe incluir, como mínimo:

```gitignore
.venv/
.env
chroma_db/
__pycache__/
*.py[cod]
.streamlit/
.DS_Store
Thumbs.db
.vscode/
.idea/
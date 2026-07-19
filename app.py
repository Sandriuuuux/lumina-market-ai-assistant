import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_cohere import ChatCohere, CohereEmbeddings


DATABASE_DIRECTORY = Path("chroma_db")
COLLECTION_NAME = "lumina_market_documents"

load_dotenv()

st.set_page_config(
    page_title="Lumi | Lúmina Market",
    page_icon="🛍️",
    layout="centered",
)


@st.cache_resource
def load_services() -> tuple[Chroma, ChatCohere]:
    """
    Carga la base vectorial y el modelo de Cohere una sola vez.
    """

    api_key = os.getenv("COHERE_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "No se encontró COHERE_API_KEY en el archivo .env."
        )

    if not DATABASE_DIRECTORY.exists():
        raise FileNotFoundError(
            "No existe la base vectorial. "
            "Ejecuta primero: python ingest.py"
        )

    embedding_model = os.getenv(
        "COHERE_EMBED_MODEL",
        "embed-multilingual-v3.0",
    )

    chat_model = os.getenv(
        "COHERE_CHAT_MODEL",
        "command-a-plus-05-2026",
    )

    embeddings = CohereEmbeddings(
        model=embedding_model,
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DATABASE_DIRECTORY),
        embedding_function=embeddings,
    )

    llm = ChatCohere(
        model=chat_model,
    )

    return vector_store, llm


def format_context(documents) -> str:
    """
    Convierte los documentos recuperados en un contexto legible
    para el modelo.
    """

    context_parts: list[str] = []

    for document in documents:
        source = document.metadata.get("source", "Documento desconocido")
        page = document.metadata.get("page", "desconocida")

        context_parts.append(
            f"""
FUENTE: {source}
PÁGINA: {page}

{document.page_content}
""".strip()
        )

    return "\n\n---\n\n".join(context_parts)


def answer_question(
    question: str,
    vector_store: Chroma,
    llm: ChatCohere,
) -> tuple[str, list]:
    """
    Busca información relevante y genera una respuesta basada
    únicamente en los documentos.
    """

    relevant_documents = vector_store.similarity_search(
        query=question,
        k=4,
    )

    if not relevant_documents:
        return (
            "No encontré información relacionada en los documentos disponibles.",
            [],
        )

    context = format_context(relevant_documents)

    system_prompt = """
Eres Lumi, el asistente virtual de Lúmina Market.

Tu función es responder preguntas utilizando exclusivamente el contexto
recuperado de los documentos oficiales de la tienda.

Reglas obligatorias:

1. No inventes políticas, fechas, costos, plazos o condiciones.
2. Si la respuesta no aparece en el contexto, indica claramente:
   "No encontré esa información en los documentos disponibles."
3. Responde en español claro y directo.
4. Cuando sea posible, menciona el documento y la página.
5. No digas que tienes conocimiento de información que no aparece
   en el contexto.
6. Puedes resumir y combinar información de varios fragmentos,
   pero sin cambiar su significado.
""".strip()

    user_prompt = f"""
PREGUNTA DEL USUARIO:

{question}

CONTEXTO RECUPERADO:

{context}
""".strip()

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    # Extrae solamente la respuesta final de texto.
    # Ignora bloques de razonamiento y metadatos.
    answer = response.text.strip()

    if not answer:
        answer = "No fue posible generar una respuesta con la información disponible."

    return answer, relevant_documents


st.title("🛍️ Lumi")
st.caption("Asistente documental de Lúmina Market")

st.info(
    "Realiza preguntas sobre privacidad, devoluciones, reembolsos, "
    "envíos, entregas, preguntas frecuentes y términos de la tienda."
)

if st.button("🧹 Limpiar conversación"):
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hola, soy Lumi. Puedo ayudarte a consultar las políticas "
                "y condiciones de Lúmina Market."
            ),
        }
    ]
    st.rerun()

try:
    vector_store, llm = load_services()
except Exception as error:
    st.error(str(error))
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hola, soy Lumi. Puedo ayudarte a consultar las políticas "
                "y condiciones de Lúmina Market."
            ),
        }
    ]


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input(
    "Ejemplo: ¿Cuántos días tengo para devolver un producto?"
)

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Consultando los documentos..."):
            try:
                answer, sources = answer_question(
                    question=question,
                    vector_store=vector_store,
                    llm=llm,
                )

                st.markdown(answer)

                if sources:
                    with st.expander("Ver fragmentos utilizados"):
                        for index, document in enumerate(sources, start=1):
                            source = document.metadata.get(
                                "source",
                                "Documento desconocido",
                            )
                            page = document.metadata.get(
                                "page",
                                "desconocida",
                            )

                            st.markdown(
                                f"**Fuente {index}: {source}, página {page}**"
                            )

                            preview = document.page_content[:800]

                            if len(document.page_content) > 800:
                                preview += "..."

                            st.write(preview)
                            st.divider()

            except Exception as error:
                answer = (
                    "Ocurrió un error al consultar los documentos. "
                    f"Detalle técnico: {error}"
                )
                st.error(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )
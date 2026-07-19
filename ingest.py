import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_loader import load_pdf_documents


DATA_DIRECTORY = Path("data")
DATABASE_DIRECTORY = Path("chroma_db")
COLLECTION_NAME = "lumina_market_documents"


def validate_environment() -> None:
    """
    Comprueba que exista la clave necesaria para utilizar Cohere.
    """

    if not os.getenv("COHERE_API_KEY"):
        raise EnvironmentError(
            "No se encontró COHERE_API_KEY. "
            "Crea el archivo .env y agrega tu clave de Cohere."
        )


def create_vector_database() -> None:
    """
    Lee los archivos PDF, divide su contenido y construye
    la base vectorial utilizando embeddings de Cohere.
    """

    load_dotenv()
    validate_environment()

    print("1. Leyendo documentos PDF...")

    documents = load_pdf_documents(DATA_DIRECTORY)

    print(f"   Páginas con texto encontradas: {len(documents)}")

    print("2. Dividiendo documentos en fragmentos...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)

    print(f"   Fragmentos generados: {len(chunks)}")

    embedding_model = os.getenv(
        "COHERE_EMBED_MODEL",
        "embed-multilingual-v3.0",
    )

    print("3. Generando embeddings con Cohere...")
    print(f"   Modelo utilizado: {embedding_model}")

    embeddings = CohereEmbeddings(
        model=embedding_model,
    )

    # Es necesario reconstruir la base para evitar documentos
    # duplicados o vectores creados con otro proveedor.
    DATABASE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    for item in DATABASE_DIRECTORY.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    print("4. Creando base vectorial Chroma...")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(DATABASE_DIRECTORY),
    )

    print()
    print("Base vectorial creada correctamente.")
    print(f"Ubicación: {DATABASE_DIRECTORY.resolve()}")


if __name__ == "__main__":
    try:
        create_vector_database()
    except Exception as error:
        print()
        print("No fue posible procesar los documentos.")
        print(f"Detalle: {error}")
        raise SystemExit(1)
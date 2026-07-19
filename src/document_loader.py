from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf_documents(data_directory: str | Path) -> list[Document]:
    """
    Lee todos los PDF de una carpeta y genera un documento de LangChain
    por cada página con texto.

    Cada documento conserva:
    - nombre del archivo
    - número de página
    """

    directory = Path(data_directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"La carpeta de documentos no existe: {directory.resolve()}"
        )

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No se encontraron archivos PDF en: {directory.resolve()}"
        )

    documents: list[Document] = []

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(str(pdf_path))
        except Exception as error:
            raise RuntimeError(
                f"No fue posible abrir el archivo {pdf_path.name}: {error}"
            ) from error

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                    },
                )
            )

    if not documents:
        raise ValueError(
            "Los PDF fueron encontrados, pero no contienen texto extraíble."
        )

    return documents
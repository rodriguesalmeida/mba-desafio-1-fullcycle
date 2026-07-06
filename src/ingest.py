import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from search import get_vector_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def _get_pdf_path() -> Path:
    pdf_path = os.getenv("PDF_PATH", "document.pdf")
    path = Path(pdf_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def ingest_pdf():
    pdf_path = _get_pdf_path()

    if not pdf_path.exists():
        print(f"Erro: PDF não encontrado em {pdf_path}")
        return

    vector_store = get_vector_store(pre_delete_collection=True)
    if vector_store is None:
        return

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(documents)

    vector_store.add_documents(chunks)
    print(f"Ingestão concluída: {len(chunks)} chunks salvos a partir de {pdf_path.name}")


if __name__ == "__main__":
    ingest_pdf()

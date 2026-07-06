import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def _get_connection_string() -> str:
    connection = os.getenv("DATABASE_URL")
    if not connection:
        connection = "postgresql+psycopg://postgres:postgres@localhost:5432/rag"
    return connection


def _get_collection_name() -> str:
    return os.getenv("PG_VECTOR_COLLECTION_NAME", "document_chunks")


def get_embeddings():
    openai_api_key = os.getenv("OPENAI_API_KEY")
    google_api_key = os.getenv("GOOGLE_API_KEY")

    if openai_api_key:
        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            api_key=openai_api_key,
        )

    if google_api_key:
        return GoogleGenerativeAIEmbeddings(
            model=os.getenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-001"),
            google_api_key=google_api_key,
        )

    print("Erro: defina OPENAI_API_KEY ou GOOGLE_API_KEY no arquivo .env")
    return None


def get_llm():
    openai_api_key = os.getenv("OPENAI_API_KEY")
    google_api_key = os.getenv("GOOGLE_API_KEY")

    if openai_api_key:
        return ChatOpenAI(
            model=os.getenv("OPENAI_LLM_MODEL", "gpt-5-nano"),
            api_key=openai_api_key,
            temperature=0,
        )

    if google_api_key:
        return ChatGoogleGenerativeAI(
            model=os.getenv("GOOGLE_LLM_MODEL", "gemini-2.5-flash-lite"),
            google_api_key=google_api_key,
            temperature=0,
        )

    print("Erro: defina OPENAI_API_KEY ou GOOGLE_API_KEY no arquivo .env")
    return None


def get_vector_store(*, pre_delete_collection: bool = False):
    embeddings = get_embeddings()
    if embeddings is None:
        return None

    return PGVector(
        embeddings=embeddings,
        collection_name=_get_collection_name(),
        connection=_get_connection_string(),
        use_jsonb=True,
        create_extension=True,
        pre_delete_collection=pre_delete_collection,
    )


def search_prompt():
    vector_store = get_vector_store()
    llm = get_llm()

    if vector_store is None or llm is None:
        return None

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm_chain = prompt | llm

    def ask(user_question: str) -> str:
        results = vector_store.similarity_search_with_score(user_question, k=10)
        context = "\n\n".join(document.page_content for document, _ in results)
        response = llm_chain.invoke({"contexto": context, "pergunta": user_question})
        return response.content.strip()

    return ask

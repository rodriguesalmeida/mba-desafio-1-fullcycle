# Desafio MBA Engenharia de Software com IA - Full Cycle

Sistema de ingestão e busca semântica sobre um PDF usando LangChain, PostgreSQL e pgVector.

## Pré-requisitos

- Python 3.10+
- Docker e Docker Compose
- Chave de API da OpenAI **ou** Google Gemini

## Configuração

1. Clone o repositório e entre na pasta do projeto.

2. Crie e ative o ambiente virtual:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Configure as variáveis de ambiente:

```bash
cp .env.example .env
```

Edite o arquivo `.env` e informe sua chave de API:

- **OpenAI:** defina `OPENAI_API_KEY`
- **Gemini:** defina `GOOGLE_API_KEY`

Se ambas estiverem definidas, a OpenAI será utilizada.

## Execução

### 1. Subir o banco de dados

```bash
docker compose up -d
```

Aguarde o PostgreSQL ficar saudável e a extensão `vector` ser criada.

### 2. Ingerir o PDF

```bash
python src/ingest.py
```

O script divide o `document.pdf` em chunks de 1000 caracteres (overlap de 150), gera embeddings e armazena no pgVector.

### 3. Iniciar o chat

```bash
python src/chat.py
```

Exemplo de interação:

```
Faça sua pergunta:

PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.
```

Para encerrar, digite `sair`, `exit` ou `quit`, ou use `Ctrl+C`.

## Estrutura do projeto

```
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── src/
│   ├── ingest.py    # Ingestão do PDF
│   ├── search.py    # Busca semântica e prompt da LLM
│   └── chat.py      # CLI de interação
├── document.pdf
└── README.md
```

## Variáveis de ambiente

| Variável | Descrição | Padrão |
|---|---|---|
| `OPENAI_API_KEY` | Chave da OpenAI | — |
| `OPENAI_EMBEDDING_MODEL` | Modelo de embeddings OpenAI | `text-embedding-3-small` |
| `OPENAI_LLM_MODEL` | Modelo de chat OpenAI | `gpt-5-nano` |
| `GOOGLE_API_KEY` | Chave do Google Gemini | — |
| `GOOGLE_EMBEDDING_MODEL` | Modelo de embeddings Gemini | `models/embedding-001` |
| `GOOGLE_LLM_MODEL` | Modelo de chat Gemini | `gemini-2.5-flash-lite` |
| `DATABASE_URL` | Conexão PostgreSQL | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` |
| `PG_VECTOR_COLLECTION_NAME` | Nome da coleção vetorial | `document_chunks` |
| `PDF_PATH` | Caminho do PDF | `document.pdf` |

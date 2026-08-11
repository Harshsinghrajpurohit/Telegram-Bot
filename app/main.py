from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


# App settings are read from .env so secrets and runtime choices stay out of code.
class Settings(BaseSettings):
    google_api_key: str = ""
    telegram_bot_token: str = ""
    chat_model: str = "gemini-3.6-flash"
    embedding_model: str = "gemini-embedding-2"
    chunk_size: int = 500
    chunk_overlap: int = 80
    retrieval_k: int = 3
    docs_dir: Path = Path("docs")
    vector_store_dir: Path = Path("storage/faiss_index")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()


# Request and response schemas for the FastAPI endpoint.
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How long does a refund take?"])
    include_sources: bool = False


class SourceDocument(BaseModel):
    source: str
    content: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument] = []


class HealthResponse(BaseModel):
    status: str


# Load every Markdown policy document from docs/.
def load_policy_documents(settings: Settings) -> list[Document]:
    loader = DirectoryLoader(
        str(settings.docs_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    return loader.load()


# Split documents into small chunks so retrieval can find precise policy context.
def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_documents(documents)


def get_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )


# Build and save the FAISS index from the local docs folder.
def build_vector_store(settings: Settings) -> FAISS:
    documents = load_policy_documents(settings)
    if not documents:
        raise ValueError(f"No policy documents found in {settings.docs_dir}")

    chunks = split_documents(documents, settings)
    vector_store = FAISS.from_documents(chunks, get_embeddings(settings))
    Path(settings.vector_store_dir).mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(settings.vector_store_dir))
    return vector_store


# Load the saved FAISS index, or build it the first time the app is used.
def load_vector_store(settings: Settings) -> FAISS:
    index_path = Path(settings.vector_store_dir)
    if not index_path.exists():
        return build_vector_store(settings)

    return FAISS.load_local(
        str(index_path),
        get_embeddings(settings),
        allow_dangerous_deserialization=True,
    )


def format_docs(docs: list[Document]) -> str:
    formatted = []
    for doc in docs:
        source = Path(doc.metadata.get("source", "policy document")).name
        formatted.append(f"Source: {source}\n{doc.page_content}")
    return "\n\n".join(formatted)


class CustomerSupportRAG:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.vector_store = load_vector_store(settings)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful customer support assistant. Answer only from the provided policy context. "
                    "Be concise, friendly, and practical. If the context does not contain the answer, say you do "
                    "not have enough information and ask for the missing customer or order details.",
                ),
                ("human", "Policy context:\n{context}\n\nCustomer question: {question}"),
            ]
        )
        self.llm = ChatGoogleGenerativeAI(
            model=settings.chat_model,
            temperature=0,
            google_api_key=settings.google_api_key,
        )
        self.chain = self.prompt | self.llm

    # Retrieve the closest policy chunks and ask the model to answer from them.
    def answer(self, question: str) -> str:
        docs = self.vector_store.similarity_search(
            question,
            k=self.settings.retrieval_k,
        )
        response = self.chain.invoke(
            {
                "context": format_docs(docs),
                "question": question,
            }
        )
        content = response.content
        if isinstance(content, list):
            texts = []
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    texts.append(part["text"])
                elif hasattr(part, "text"):
                    texts.append(part.text)
            return "\n".join(texts)
        return str(content)

    # Optional source output helps verify which policy docs were used.
    def retrieve_sources(self, question: str) -> list[dict[str, str]]:
        docs = self.vector_store.similarity_search(
            question,
            k=self.settings.retrieval_k,
        )
        return [
            {
                "source": Path(doc.metadata.get("source", "policy document")).name,
                "content": doc.page_content,
            }
            for doc in docs
        ]


@lru_cache()
def get_rag_service() -> CustomerSupportRAG:
    return CustomerSupportRAG(get_settings())


app = FastAPI(
    title="Telegram Customer Service RAG Bot",
    description="FastAPI service for answering customer questions from product policy documents.",
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    rag_service: CustomerSupportRAG = Depends(get_rag_service),
) -> ChatResponse:
    try:
        answer = rag_service.answer(request.question)
        sources = rag_service.retrieve_sources(request.question) if request.include_sources else []
        return ChatResponse(answer=answer, sources=sources)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

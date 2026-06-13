import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables or .env."""

    app_name: str
    openai_api_key: str
    embedding_model: str
    chat_model: str
    milvus_uri: str
    milvus_token: str
    milvus_collection_name: str
    dataset_path: Path
    response_max_tokens: int
    response_temperature: float

    def require_openai_key(self) -> str:
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required. Add it to your .env file.")
        return self.openai_api_key


@lru_cache
def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        app_name=os.getenv("APP_NAME", "Eudora Disease Diagnosis AI"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
        milvus_token=os.getenv("MILVUS_TOKEN", "root:Milvus"),
        milvus_collection_name=os.getenv(
            "MILVUS_COLLECTION_NAME",
            "Disease_Hybrid_Collection_final",
        ),
        dataset_path=Path(os.getenv("DATASET_PATH", "data/disease_diagnosis_dataset.csv")),
        response_max_tokens=int(os.getenv("RESPONSE_MAX_TOKENS", "300")),
        response_temperature=float(os.getenv("RESPONSE_TEMPERATURE", "0.5")),
    )

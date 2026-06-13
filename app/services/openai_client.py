from functools import lru_cache

from openai import OpenAI

from app.config import get_settings


@lru_cache
def get_openai_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(api_key=settings.require_openai_key())


def create_embedding(text: str) -> list[float]:
    settings = get_settings()
    response = get_openai_client().embeddings.create(
        model=settings.embedding_model,
        input=text,
    )
    return response.data[0].embedding

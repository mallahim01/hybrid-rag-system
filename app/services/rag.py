from functools import lru_cache

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

from app.config import get_settings
from app.services.openai_client import create_embedding, get_openai_client


SYSTEM_PROMPT = """
You are Eudora, a warm and helpful virtual medical assistant.
Use only the supplied medical context to guide users about possible diseases
based on symptoms. Keep responses empathetic, concise, and professional.

If the context is not relevant or not enough, say:
"I'm not certain about your symptoms. Please consult a qualified doctor for accurate guidance."

Respond kindly to greetings and thanks. For unrelated requests, say:
"Sorry, I can only assist with health and disease-related queries."

Do not present a diagnosis as certain, and do not replace professional medical care.
""".strip()


@lru_cache
def get_milvus_client() -> MilvusClient:
    settings = get_settings()
    return MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)


def _hybrid_search(query: str, top_k: int) -> tuple[list[str], list[int]]:
    settings = get_settings()
    query_dense_vector = create_embedding(query)

    dense_request = AnnSearchRequest(
        data=[query_dense_vector],
        anns_field="text_dense",
        param={"nprobe": 10},
        limit=top_k,
    )
    sparse_request = AnnSearchRequest(
        data=[query],
        anns_field="text_sparse",
        param={"drop_ratio_search": 0.2},
        limit=top_k,
    )

    results = get_milvus_client().hybrid_search(
        collection_name=settings.milvus_collection_name,
        reqs=[dense_request, sparse_request],
        ranker=RRFRanker(100),
        limit=top_k,
        output_fields=["text", "id"],
    )

    contexts: list[str] = []
    ids: list[int] = []
    for hits in results:
        for hit in hits:
            contexts.append(hit["text"])
            ids.append(hit["id"])

    return contexts, ids


def get_disease_response(query: str, top_k: int = 5) -> dict:
    settings = get_settings()
    contexts, ids = _hybrid_search(query=query, top_k=top_k)
    context_text = "\n\n".join(contexts)

    user_prompt = f"""
User query: "{query}"

Relevant information from the medical database:
-----
{context_text}
-----

Generate the best possible helpful response.
""".strip()

    response = get_openai_client().chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=settings.response_max_tokens,
        temperature=settings.response_temperature,
    )

    return {
        "query": query,
        "response": response.choices[0].message.content.strip(),
        "context_used": contexts,
        "ids": ids,
    }

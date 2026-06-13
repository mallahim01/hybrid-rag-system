from fastapi import FastAPI

from app.config import get_settings
from app.schemas import QueryRequest, QueryResponse

settings = get_settings()
app = FastAPI(title=settings.app_name)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Disease Diagnosis AI API is running."}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=QueryResponse)
def ask_disease_ai(request: QueryRequest) -> dict:
    from app.services.rag import get_disease_response

    return get_disease_response(request.query, top_k=request.top_k)

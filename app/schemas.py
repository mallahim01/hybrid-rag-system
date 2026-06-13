from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User symptom or health-related question.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of retrieved records to use.")


class QueryResponse(BaseModel):
    query: str
    response: str
    context_used: list[str]
    ids: list[int]

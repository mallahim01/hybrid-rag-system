from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from pymilvus import DataType, Function, FunctionType, MilvusClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings
from app.services.openai_client import create_embedding


TEXT_COLUMNS = ["Disease", "Symptoms", "Precautions", "Treatment"]


def format_medical_entry(row: pd.Series) -> str:
    return (
        f"Disease: {row['Disease']}\n"
        f"Symptoms: {row['Symptoms']}\n"
        f"Precautions: {row['Precautions']}\n"
        f"Treatment: {row['Treatment']}"
    ).strip()


def load_dataset(path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(path)
    for column in TEXT_COLUMNS:
        dataframe[column] = dataframe[column].astype(str).fillna("").replace("nan", "")

    dataframe["text"] = dataframe.apply(format_medical_entry, axis=1)
    return dataframe[dataframe["text"].astype(str).str.strip() != ""].reset_index(drop=True)


def recreate_collection(client: MilvusClient, collection_name: str, vector_dim: int) -> None:
    if client.has_collection(collection_name):
        client.drop_collection(collection_name)

    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True, description="Dataset row id")
    schema.add_field("text", DataType.VARCHAR, max_length=8000, enable_analyzer=True)
    schema.add_field("text_dense", DataType.FLOAT_VECTOR, dim=vector_dim)
    schema.add_field("text_sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="text_bm25_emb",
            input_field_names=["text"],
            output_field_names=["text_sparse"],
            function_type=FunctionType.BM25,
        )
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="text_dense",
        index_name="text_dense_index",
        index_type="AUTOINDEX",
        metric_type="IP",
    )
    index_params.add_index(
        field_name="text_sparse",
        index_name="text_sparse_index",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
    )


def main() -> None:
    settings = get_settings()
    dataframe = load_dataset(settings.dataset_path)
    if dataframe.empty:
        raise RuntimeError(f"No usable records found in {settings.dataset_path}.")

    sample_vector = create_embedding("test")
    client = MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)
    recreate_collection(client, settings.milvus_collection_name, len(sample_vector))

    records = [
        {
            "id": int(index),
            "text": row["text"],
            "text_dense": create_embedding(row["text"]),
        }
        for index, row in dataframe.iterrows()
    ]
    client.insert(collection_name=settings.milvus_collection_name, data=records)
    print(f"Inserted {len(records)} records into {settings.milvus_collection_name}.")


if __name__ == "__main__":
    main()

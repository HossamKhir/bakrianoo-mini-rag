import logging

from qdrant_client import QdrantClient, models

from models.db_schemas import RetrievedDocument

from ..vectordb_enum import DistanceMetricEnum
from ..vectordb_interface import VectorDBInterface


class QdrantDBProvider(VectorDBInterface):
    def __init__(
        self,
        db_client: str,
        distance_method: str,
        default_vector_size: int = 786,
        index_threshold: int = 100,
    ):
        self.client = None
        self.db_client = db_client
        self.distance_method = None

        if distance_method.lower() == DistanceMetricEnum.COSINE.value:
            self.distance_method = models.Distance.COSINE
        elif distance_method.lower() == DistanceMetricEnum.DOT.value:
            self.distance_method = models.Distance.DOT
        else:
            raise ValueError(f"Unsupported distance metric: {distance_method}")
        self.logger = logging.getLogger("uvicorn")

    async def connect(self):
        self.client: QdrantClient = QdrantClient(path=self.db_client)

    async def disconnect(self):
        self.client = None

    # def __enter__(self):
    #     self.connect()
    #     return self

    # def __exit__(self, exc_type, exc_value, traceback):
    #     self.disconnect()

    async def collection_exists(self, collection_name: str) -> bool:
        return self.client.collection_exists(collection_name=collection_name)

    async def list_all_collections(self) -> list:
        return self.client.get_collections().collections

    async def collection_info(self, collection_name: str) -> dict:
        return self.client.get_collection(collection_name=collection_name).model_dump()

    async def drop_collection(self, collection_name: str):
        if self.collection_exists(collection_name):
            return self.client.delete_collection(collection_name=collection_name)

    async def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ):
        if do_reset and self.collection_exists(collection_name):
            await self.drop_collection(collection_name)

        if not self.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size, distance=self.distance_method
                ),
            )
            return True
        return False

    async def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict | None = None,
        recordid: str | None = None,
    ) -> bool:
        if not self.collection_exists(collection_name):
            self.logger.error(f"Collection {collection_name} does not exist.")
            return False

        try:
            _ = self.client.upload_records(
                collection_name=collection_name,
                records=[
                    models.Record(
                        id=[recordid],
                        vector=vector,
                        payload={"text": text, "metadata": metadata},
                    )
                ],
            )
            return True
        except Exception as e:
            self.logger.error(f"Error inserting record: {e}")
            return False

    async def insert_many(
        self,
        collection_name: str,
        texts: list[str],
        vectors: list[list],
        metadata: list[dict] | list[None] | None = None,
        recordids: list[str] | list[None] | None = None,
        batch_size: int = 50,
    ) -> bool:
        if not self.collection_exists(collection_name):
            self.logger.error(f"Collection {collection_name} does not exist.")
            return False

        total_records = len(texts)
        metadata = metadata or [None] * total_records
        recordids = recordids or [None] * total_records
        # Pass raw arrays directly; Qdrant handles chunking and schema mapping safely in local mode.
        try:
            self.client.upload_collection(
                collection_name=collection_name,
                ids=recordids,
                vectors=vectors,
                payload=[
                    {
                        "text": text,
                        "metadata": meta if metadata else None
                    }
                    for text, meta in zip(texts, metadata or [None]*len(texts))
                ],
                batch_size=batch_size,  # Native batching engine
                parallel=2              # Safe for local embedded workloads
            )
        except Exception as e:
            self.logger.error(f"Failed to upload collection: {e}")
            return False
        return True

    async def query_by_vector(
        self, collection_name: str, vector: list, limit: int = 5
    ) -> list[RetrievedDocument]:
        if not self.collection_exists(collection_name):
            self.logger.error(f"Collection {collection_name} does not exist.")
            return []

        try:
            results = self.client.query_points(
                collection_name=collection_name,
                query=vector,
                limit=limit,
                with_payload=True,
            )
            if not results or not getattr(results, "points", None):
                return []
            return [
                RetrievedDocument(
                    text=(res.payload or {}).get("text", ""), score=res.score
                )
                for res in results.points
            ]
        except Exception as e:
            self.logger.error(f"Error querying by vector: {e}")
            return []

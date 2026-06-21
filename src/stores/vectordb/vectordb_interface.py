from abc import ABC, abstractmethod

from models.db_schemas import RetrievedDocument


class VectorDBInterface(ABC):
    @abstractmethod
    async def connect(self):
        pass

    @abstractmethod
    async def disconnect(self):
        pass

    @abstractmethod
    async def collection_exists(self, collection_name: str) -> bool:
        pass

    @abstractmethod
    async def list_all_collections(self) -> list:
        pass

    @abstractmethod
    async def collection_info(self, collection_name: str) -> dict:
        pass

    @abstractmethod
    async def drop_collection(self, collection_name: str):
        pass

    @abstractmethod
    async def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ):
        pass

    @abstractmethod
    async def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict | None = None,
        recordid: str | None = None,
    ) -> bool:
        pass

    @abstractmethod
    async def insert_many(
        self,
        collection_name: str,
        texts: list[str],
        vectors: list[list],
        metadata: list[dict] | None = None,
        recordids: list[str] | None = None,
        batch_size: int = 50,
    ) -> bool:
        pass

    @abstractmethod
    async def query_by_vector(
        self, collection_name: str, vector: list, limit: int = 5
    ) -> list[RetrievedDocument]:
        pass

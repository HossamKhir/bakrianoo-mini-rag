from sqlalchemy.orm import sessionmaker

from controllers.base import BaseController
from helpers.config import Settings

from .providers import PGVectorProvider, QdrantDBProvider
from .vectordb_enum import VectorDBEnum
from .vectordb_interface import VectorDBInterface


class VectorDBProviderFactory:
    def __init__(self, config: Settings, db_client: sessionmaker | None = None):
        self.config = config
        self.base_controller = BaseController()
        self.db_client = db_client

    def create(self, provider: str) -> VectorDBInterface | None:
        if provider.upper() == VectorDBEnum.QDRANT.value:
            db_client = self.base_controller.get_database_path(
                self.config.VECTOR_DB_PATH
            )
            return QdrantDBProvider(
                db_client=str(db_client),
                distance_method=self.config.VECTOR_DB_DISTANCE_METRIC,
            )
        elif provider.upper() == VectorDBEnum.PGVECTOR.value:
            return PGVectorProvider(
                db_client=self.db_client,
                distance_method=self.config.VECTOR_DB_DISTANCE_METRIC,
                default_vector_size=self.config.EMBEDDING_MODEL_SIZE,
                index_threshold=self.config.VECTOR_DB_PGVEC_INDEX_THRESHOLD,
            )

        return None

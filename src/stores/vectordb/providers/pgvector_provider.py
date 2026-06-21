import json
import logging

import sqlalchemy.sql as sql

from models.db_schemas import RetrievedDocument

from ..vectordb_enum import (
    DistanceMetricEnum,
    PgVectorDistanceMethodEnum,
    PgVectorIndexTypeEnum,
    PgVectorTableSchemaEnum,
)
from ..vectordb_interface import VectorDBInterface

# from sqlalchemy.sql import text as sql_text


class PGVectorProvider(VectorDBInterface):
    def __init__(
        self,
        db_client,
        distance_method: str | None = None,
        default_vector_size: int = 786,
        index_threshold: int = 100,
    ):
        """ """
        if distance_method == DistanceMetricEnum.COSINE.value:
            distance_method = PgVectorDistanceMethodEnum.COSINE.value
        elif distance_method == DistanceMetricEnum.DOT.value:
            distance_method = PgVectorDistanceMethodEnum.DOT.value
        else:
            raise ValueError(
                f"Distance metric {distance_method} not supported for PGVector",
            )

        self.db_client = db_client
        self.default_vector_size = default_vector_size
        self.distance_method = distance_method
        self.index_threshold = index_threshold

        self.pgvector_table_prefix = PgVectorTableSchemaEnum._PREFIX.value
        self.logger = logging.getLogger("uvicorn")
        self.default_index_name = lambda collection_name: (
            f"{collection_name}_vector_idx"
        )

    # TODO: replace repetitive context management w/ this method
    async def execute(self, statement, **params):
        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(sql.text(statement), params)
                # FIXME: how to get record or records from "result"
                await session.commit()

    async def get_pgvector_index_name(self, collection_name: str) -> str:
        return f"{collection_name}_vector_idx"

    async def connect(self):
        async with self.db_client() as session:
            async with session.begin():
                await session.execute(
                    sql.text("CREATE EXTENSION IF NOT EXISTS vector;")
                )
                await session.commit()

    async def disconnect(self):
        pass

    async def collection_exists(self, collection_name: str) -> bool:
        async with self.db_client() as session:
            async with session.begin():
                # statement = sql_text(
                statement = sql.text(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM pg_tables
                        WHERE tablename = :collection_name
                    );
                    """
                )
                result = await session.execute(
                    statement, {"collection_name": collection_name}
                )
                record = result.scalar_one_or_none()
                return record is not None

        return False

    async def list_all_collections(self) -> list:
        records = []
        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    """
                    SELECT tablename
                    FROM pg_tables
                    WHERE tablename LIKE :prefix
                    """
                )
                results = await session.execute(
                    statement, {"prefix": self.pgvector_table_prefix}
                )
                records = results.scalars().all()
        return records

    async def collection_info(self, collection_name: str) -> dict:
        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    """
                    SELECT schemaname,
                        tablename,
                        tableowner,
                        tablespace,
                        hasindexes,
                        (SELECT COUNT(*) FROM collection_384_1) AS records_count
                    FROM pg_tables
                    WHERE tablename = :collection_name
                    """
                )
                results = await session.execute(
                    statement, {"collection_name": collection_name}
                )
                record = results.fetchone()
                if not record:
                    return {}
                return dict(record._mapping)

    async def drop_collection(self, collection_name: str):
        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    f"""
                    DROP TABLE IF EXISTS {collection_name}
                    """
                )
                self.logger.info(f"DROP_COLLECTION: {collection_name}")
                await session.execute(statement)
                await session.commit()

    async def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ) -> bool:
        if do_reset:
            _ = await self.drop_collection(collection_name)

        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    f"""
                    CREATE TABLE IF NOT EXISTS {collection_name}(
                        {PgVectorTableSchemaEnum.ID.value} BIGSERIAL PRIMARY KEY,
                        {PgVectorTableSchemaEnum.TEXT.value} TEXT,
                        {PgVectorTableSchemaEnum.VECTOR.value} VECTOR({embedding_size}),
                        {PgVectorTableSchemaEnum.CHUNK_ID.value} INTEGER,
                        {PgVectorTableSchemaEnum.METADATA.value} JSONB DEFAULT '{{}}',
                        FOREIGN KEY ({PgVectorTableSchemaEnum.CHUNK_ID.value}) REFERENCES chunks(chunkid)
                    )
                    """
                )
                await session.execute(statement)
                await session.commit()
        return True

    async def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict | None = None,
        recordid: str | None = None,
    ) -> bool:
        if not recordid:
            return False
        collection_exists = await self.collection_exists(collection_name)
        if not collection_exists:
            return False
        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    f"""
                    INSERT INTO {collection_name} (
                        {PgVectorTableSchemaEnum.TEXT.value},
                        {PgVectorTableSchemaEnum.VECTOR.value},
                        {PgVectorTableSchemaEnum.CHUNK_ID.value},
                        {PgVectorTableSchemaEnum.METADATA.value}
                    ) VALUES (
                        :text,
                        :vector,
                        :chunk_id,
                        :metadata
                    )
                    """
                )
                await session.execute(
                    statement,
                    {
                        "text": text,
                        "vector": str(list(vector)),
                        "chunk_id": recordid,
                        "metadata": json.dumps(metadata or {}),
                    },
                )
                await session.commit()
        await self.create_vector_index(collection_name)
        return True

    async def insert_many(
        self,
        collection_name: str,
        texts: list[str],
        vectors: list[list],
        metadata: list[dict] | None = None,
        recordids: list[str] | None = None,
        batch_size: int = 50,
    ) -> bool:
        if len(vectors) != len(recordids):
            return False
        if not metadata or not len(metadata):
            metadata = [{}] * len(texts)
        collection_exists = await self.collection_exists(collection_name)
        if not collection_exists:
            return False

        statement = sql.text(f"""
            INSERT INTO {collection_name} (
                {PgVectorTableSchemaEnum.TEXT.value},
                {PgVectorTableSchemaEnum.VECTOR.value},
                {PgVectorTableSchemaEnum.CHUNK_ID.value},
                {PgVectorTableSchemaEnum.METADATA.value}
            ) VALUES (
                :text,
                :vector,
                :chunk_id,
                :metadata
            )
        """)

        async with self.db_client() as session:
            async with session.begin():
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i : i + batch_size]
                    batch_vectors = vectors[i : i + batch_size]
                    batch_recordids = recordids[i : i + batch_size]
                    batch_metadata = metadata[i : i + batch_size]

                    values = [
                        {
                            "text": i_text,
                            "vector": str(list(i_vector)),
                            "chunk_id": i_recordid,
                            "metadata": json.dumps(i_metadata, ensure_ascii=False),
                        }
                        for i_text, i_vector, i_recordid, i_metadata in zip(
                            batch_texts, batch_vectors, batch_recordids, batch_metadata
                        )
                    ]

                    await session.execute(statement, values)
                await session.commit()
        await self.create_vector_index(collection_name)
        return True

    async def query_by_vector(
        self, collection_name: str, vector: list, limit: int = 5
    ) -> list[RetrievedDocument]:
        collection_exists = await self.collection_exists(collection_name)
        if not collection_exists:
            return None
        vector = str(list(vector))

        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    f"""
                    SELECT {PgVectorTableSchemaEnum.TEXT.value} AS "text",
                        (1 - ({PgVectorTableSchemaEnum.VECTOR.value} <=> :vector)) AS score
                    FROM {collection_name}
                    ORDER BY score DESC
                    LIMIT :limit
                    """
                )
                results = await session.execute(
                    statement,
                    {
                        "limit": limit,
                        "vector": vector,
                    },
                )
                records = results.fetchall()

        return [
            RetrievedDocument(text=record.text, score=record.score)
            for record in records
        ]

    async def index_exists(self, collection_name: str) -> bool:
        index_name = self.default_index_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM pg_indexes
                        WHERE tablename = :collection_name
                            AND indexname = :index_name
                    )
                    """
                )
                result = await session.execute(
                    statement,
                    {"collection_name": collection_name, "index_name": index_name},
                )
                record = result.scalar_one_or_none()
        return bool(record)

    async def create_vector_index(
        self, collection_name: str, index_type: str = PgVectorIndexTypeEnum.HNSW.value
    ) -> bool:
        index_exists = await self.index_exists(collection_name)
        if index_exists:
            return False

        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(
                    f"""
                    SELECT COUNT(*)
                    FROM {collection_name}
                    """
                )
                result = await session.execute(statement)
                count = result.scalar_one()
                if count < self.index_threshold:
                    return False

                index_name = self.default_index_name(collection_name)
                statement = sql.text(
                    f"""
                    CREATE INDEX {index_name}
                    ON {collection_name}
                    USING {index_type} ({PgVectorTableSchemaEnum.VECTOR.value} {self.distance_method})
                    """
                )

                self.logger.info(f"CREATE_VECTOR_INDEX_START: {collection_name}")
                await session.execute(statement)
                await session.commit()
                self.logger.info(f"CREATE_VECTOR_INDEX_END: {collection_name}")

        return True

    async def reset_vector_index(
        self, collection_name, index_type: str = PgVectorIndexTypeEnum.HNSW.value
    ) -> bool:
        index_name = self.default_index_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                statement = sql.text(f"DROP INDEX IF EXISTS {index_name}")
                await session.execute(statement)
        return await self.create_vector_index(collection_name, index_type)

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",  # <-- This will now be successfully picked up and honoured
    )

    APP_NAME: str
    APP_VERSION: str
    DEBUG: bool = False
    FILE_ALLOWED_TYPES: list[str]
    FILE_MAX_SIZE_MB: int
    FILE_DEFAULT_CHUNK_SIZE: int
    MONGODB_URI: str
    MONGODB_DATABASE: str

    OPENAI_API_KEY: str = None
    OPENAI_API_URL: str = None
    COHERE_API_KEY: str = None
    GENERATION_BACKEND: str = None
    EMBEDDING_BACKEND: str = None
    GENERATION_MODEL_ID: str = None
    EMBEDDING_MODEL_ID: str = None
    EMBEDDING_MODEL_SIZE: int = None
    INPUT_DEFAULT_MAX_TOKENS: int = None
    GENERATION_DEFAULT_MAX_TOKENS: int = None
    GENERATION_DEFAULT_TEMPERATURE: float = None

    VECTOR_DB_BACKEND_LITERAL: list[str] = None
    VECTOR_DB_BACKEND: str = None
    VECTOR_DB_PATH: str = None
    VECTOR_DB_DISTANCE_METRIC: str = None
    VECTOR_DB_PGVEC_INDEX_THRESHOLD: int = None

    PRIMARY_LANGUAGE: str = "en"
    DEFAULT_LANGUAGE: str = "en"

    POSTGRES_USER: str = None
    POSTGRES_PASSWORD: str = None
    POSTGRES_ROOT_DB: str = None
    POSTGRES_HOST: str = None
    POSTGRES_PORT: int = None


def get_settings() -> Settings:
    """_summary_

    :return: _description_
    :rtype: Settings
    """
    return Settings()

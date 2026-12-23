from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str
    qdrant_url: str
    qdrant_api_key: str
    # Groq model used for extraction, community summaries and the agents.
    # The graph in data/processed/ was built with llama-3.3-70b-versatile, which Groq has since retired.
    llm_model: str = "qwen/qwen3.8-27b"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()

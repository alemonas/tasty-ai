"""
Configuration management for TastyAI
"""
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # Database settings
    CHROMA_DB_PATH: str = "./chroma_db"
    COLLECTION_NAME: str = "tasty_recipes"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    
    # Dataset settings
    RAW_DATA_PATH: str = "data/raw/recipes.csv"
    PROCESSED_DATA_PATH: str = "data/processed/recipes_sample.csv"
    SAMPLE_SIZE: int = 50000
    
    # API Keys (from environment variables)
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None
    
    # LLM Settings
    DEFAULT_LLM_PROVIDER: str = "openai"  # openai, anthropic, google
    DEFAULT_MODEL: str = "gpt-4o-mini"  # Changed to gpt-4 for better function calling
    MAX_TOKENS: int = 1000
    TEMPERATURE: float = 0.7
    
    # MCP Server Settings
    MCP_SERVER_ENABLED: bool = True
    MCP_TOOL_TIMEOUT: int = 30  # seconds
    MCP_MAX_TOOL_CALLS: int = 5  # per conversation turn
    MCP_ENABLE_STREAMING: bool = False
    
    # Image Generation
    IMAGE_MODEL: str = "dall-e-3"
    IMAGE_SIZE: str = "1024x1024"
    
    # Search Settings
    DEFAULT_SEARCH_RESULTS: int = 5
    MAX_SEARCH_RESULTS: int = 20
    
    # Conversation Settings
    MAX_CONVERSATION_HISTORY: int = 10
    SUPPORTED_LANGUAGES: list = ["en", "es", "fr", "de", "it", "pt", "zh", "ja"]
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# Global settings instance
settings = Settings()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
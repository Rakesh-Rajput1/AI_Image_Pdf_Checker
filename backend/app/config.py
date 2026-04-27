"""Configuration loaded from environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Always load from backend/.env regardless of cwd, and override existing env vars
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)


@dataclass
class Settings:
    hf_model_id: str = os.getenv("HF_MODEL_ID", "Organika/sdxl-detector")
    hf_text_model_id: str = os.getenv("HF_TEXT_MODEL_ID", "Hello-SimpleAI/chatgpt-detector-roberta")
    hf_token: str | None = os.getenv("HF_TOKEN") or None
    poppler_path: str | None = os.getenv("POPPLER_PATH") or None
    tesseract_path: str | None = os.getenv("TESSERACT_PATH") or None
    pdf_max_pages: int = int(os.getenv("PDF_MAX_PAGES", "5"))
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))


settings = Settings()

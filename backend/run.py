"""Run with: python -m backend.run  OR  uvicorn app.main:app --reload (from backend/)"""
import uvicorn
from app.config import settings

if __name__ == "__main__":
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)

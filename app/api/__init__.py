"""Initialize API routes."""
from fastapi import APIRouter
from app.api.routes import search, chat

api_router = APIRouter()

# Include route modules
api_router.include_router(search.router)
api_router.include_router(chat.router)

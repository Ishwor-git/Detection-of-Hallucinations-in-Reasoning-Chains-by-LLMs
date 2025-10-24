from fastapi import APIRouter
from app.api.detetction.router import detection_router

api_router = APIRouter(prefix="/api", tags=["api"])
api_router.include_router(detection_router)

from fastapi import APIRouter
from app.api.detetction.lstm_emb import lstm_emb_router
from app.api.detetction.lstm_attention import lstm_att_router

api_router = APIRouter(prefix="/api", tags=["api"])
api_router.include_router(lstm_emb_router)
api_router.include_router(lstm_att_router)

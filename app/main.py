from fastapi import FastAPI
from app.api.router import api_router
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI(
    title="Hallucination Detection API",
    description="FastAPI backend serving LSTM-based hallucination detection models",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For local testing, allow all; restrict later if deployed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

@app.post("/")
def homepage():
    return {"message":"Hello World"}

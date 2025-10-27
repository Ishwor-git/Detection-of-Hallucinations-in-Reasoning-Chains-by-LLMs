from fastapi import FastAPI
from pydantic import BaseModel
from app.api.router import api_router

app = FastAPI()

app.include_router(api_router)

@app.post("/")
def homepage():
    return {"message":"Hello World"}

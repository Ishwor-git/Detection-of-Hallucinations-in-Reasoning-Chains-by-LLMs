from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


@app.post("/")
def homepage():
    return {"message":"Hello World"}

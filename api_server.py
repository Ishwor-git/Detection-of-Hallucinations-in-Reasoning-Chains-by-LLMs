# api_server.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
import inspect


from app.api.router import api_router  

from injectionModel.injection_heuristics_pipeline import HeuristicInjectionPipeline
from injectionModel.adverserial_pipeline import AdversarialInjectionPipeline
from injectionModel.prompting_pipeline import PromptInjectionPipeline
from injectionModel.sentiment_pipeline import SentimentInjectionPipeline



app = FastAPI(
    title="Hallucination Detection & Injection API",
    description=(
        "Unified API for both LSTM-based hallucination detection "
        "and injection pipelines (heuristic, adversarial, prompting, sentiment-based)."
    ),
    version="2.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



app.include_router(api_router, prefix="/api/detection", tags=["Detection"])




# Initialize Pipelines
heuristic_pipeline = HeuristicInjectionPipeline()
adversarial_pipeline = AdversarialInjectionPipeline()
prompt_pipeline = PromptInjectionPipeline()
sentiment_pipeline = SentimentInjectionPipeline()

# ---------- Request Models ----------
class HeuristicRequest(BaseModel):
    data: dict
    mode: str = "single"      # "single" or "comprehensive"
    pure: bool = False        # Whether to remove metadata


class AdversarialRequest(BaseModel):
    data: dict
    mode: str = "single"
    strategy: str = "random"
    max_edits: int = 1
    num_variants: int = 5
    pure: bool = False



@app.get("/")
def root():
    return {
        "message": "Hallucination Detection & Injection API is running!",
        "available_routes": {
            "Detection": "/api/detection/*",
            "Injection": {
                "Heuristic": "/inject/heuristic",
                "Adversarial": "/inject/adversarial",
                "Sentiment": "/inject/sentiment",
                "Prompting": "/inject/prompting",
            }
        },
    }




@app.post("/inject/heuristic", tags=["Injection"])
def inject_heuristic(request: HeuristicRequest):
    """Inject hallucinations using heuristic rules."""
    try:
        result = heuristic_pipeline.inject(
            data=request.data,
            mode=request.mode,
            pure=request.pure
        )
        return {"status": "success", "type": "heuristic", "result": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/inject/adversarial", tags=["Injection"])
def inject_adversarial(request: AdversarialRequest):
    """Inject hallucinations using adversarial transformations."""
    try:
        result = adversarial_pipeline.inject(
            data=request.data,
            mode=request.mode,
            strategy=request.strategy,
            max_edits=request.max_edits,
            num_variants=request.num_variants,
            pure=request.pure
        )
        return {"status": "success", "type": "adversarial", "result": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/inject/sentiment", tags=["Injection"])
def inject_sentiment(request: HeuristicRequest):
    """Inject hallucinations using sentiment-based flips."""
    try:
        inject_fn = sentiment_pipeline.inject
        sig = inspect.signature(inject_fn)
        kwargs = {"data": request.data, "pure": request.pure}

        # Dynamically include supported args
        if "num_steps_to_alter" in sig.parameters:
            kwargs["num_steps_to_alter"] = 1
        elif "num_flips" in sig.parameters:
            kwargs["num_flips"] = 1
        elif "mode" in sig.parameters:
            kwargs["mode"] = request.mode

        result = inject_fn(**kwargs)
        return {"status": "success", "type": "sentiment", "result": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/inject/prompting", tags=["Injection"])
def inject_prompt(request: HeuristicRequest):
    """Inject hallucinations using prompt-based techniques."""
    try:
        result = prompt_pipeline.inject(
            data=request.data,
            mode=request.mode,
            pure=request.pure
        )
        return {"status": "success", "type": "prompt", "result": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}


#
if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)

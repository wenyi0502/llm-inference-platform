
import time

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Personal AI Inference API")


class PredictRequest(BaseModel):
    prompt: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    start = time.perf_counter()

    response = f"Demo response: {request.prompt}"

    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "prompt": request.prompt,
        "response": response,
        "latency_ms": round(latency_ms, 3),
    }

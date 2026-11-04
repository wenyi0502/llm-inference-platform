
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import inference


app = FastAPI(title="Personal AI Inference API")


class PredictRequest(BaseModel):
    prompt: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    start = time.perf_counter()

    try:
        response = inference.generate_response(
            request.prompt
        )
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="AI inference unavailable",
        )
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="AI provider request failed",
        )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    return {
        "prompt": request.prompt,
        "response": response,
        "latency_ms": round(latency_ms, 3),
    }

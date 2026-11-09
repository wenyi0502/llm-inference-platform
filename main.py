
import json
import logging
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import inference


app = FastAPI(title="Personal AI Inference API")

logger = logging.getLogger("ai_inference")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

logger.propagate = False


class PredictRequest(BaseModel):
    prompt: str


def log_inference(status: str, latency_ms: float):
    logger.info(
        json.dumps(
            {
                "event": "inference_completed",
                "endpoint": "/predict",
                "status": status,
                "latency_ms": round(latency_ms, 3),
            }
        )
    )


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
        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        log_inference("unavailable", latency_ms)

        raise HTTPException(
            status_code=503,
            detail="AI inference unavailable",
        )

    except Exception:
        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        log_inference("provider_error", latency_ms)

        raise HTTPException(
            status_code=502,
            detail="AI provider request failed",
        )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    log_inference("success", latency_ms)

    return {
        "prompt": request.prompt,
        "response": response,
        "latency_ms": round(latency_ms, 3),
    }

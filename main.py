
import json
import logging
import time

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi import File, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

import inference

from document_service import (
    DocumentError,
    MAX_FILE_SIZE,
    extract_document,
)



app = FastAPI(title="Personal AI Inference API")

BASE_DIR = Path(__file__).resolve().parent


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        BASE_DIR / "templates" / "index.html"
    )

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
    
@app.post("/documents/extract")
async def extract_uploaded_document(
    file: UploadFile = File(...),
):
    filename = file.filename or ""

    # Read at most 5 MB + 1 byte.
    content = await file.read(MAX_FILE_SIZE + 1)

    try:
        text = extract_document(
            filename=filename,
            content=content,
        )

    except DocumentError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        await file.close()

    return {
        "filename": filename,
        "characters": len(text),
        "text": text,
    }


@app.post("/documents/summarize")
async def summarize_document(
    file: UploadFile = File(...),
):
    filename = file.filename or ""
    content = await file.read(MAX_FILE_SIZE + 1)
    await file.close()

    try:
        text = extract_document(filename, content)
    except DocumentError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    prompt = (
        "請用繁體中文摘要以下文件，"
        "列出三到五個重點，"
        "並提供一段簡短總結。\n\n"
        f"文件內容：\n{text}"
    )

    start = time.perf_counter()

    try:
        summary = inference.generate_response(prompt)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI inference unavailable",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="AI provider request failed",
        ) from exc

    latency_ms = round(
        (time.perf_counter() - start) * 1000,
        3,
    )

    return {
        "filename": filename,
        "characters": len(text),
        "summary": summary,
        "latency_ms": latency_ms,
    }
BASE_DIR = Path(__file__).resolve().parent

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        BASE_DIR / "templates" / "index.html"
    )

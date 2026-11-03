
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
    return {
        "prompt": request.prompt,
        "response": f"Demo response: {request.prompt}",
    }

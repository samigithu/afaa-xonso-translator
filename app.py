import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_ID = os.getenv("MODEL_ID", "Samuelgesese/afaa-xonso-byt5")
HF_TOKEN = os.getenv("HF_TOKEN")  # Only needed if repo is private

app = FastAPI(title="Afaa Xonso ByT5 API")

tokenizer = None
model = None


@app.on_event("startup")
def load_model():
    global tokenizer, model
    kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kwargs)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, **kwargs)
    model.eval()


class GenerateRequest(BaseModel):
    text: str
    max_new_tokens: int = 128


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}


@app.post("/generate")
def generate(req: GenerateRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    inputs = tokenizer(req.text, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=req.max_new_tokens)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"output": result}

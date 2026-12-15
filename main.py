
import os
import time
import torch

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

BASE_MODEL = "facebook/nllb-200-distilled-600M"
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

ADAPTER_PATH = os.environ.get(
    "ADAPTER_PATH",
    os.path.join(PROJECT_DIR, "03_MODEL", "nllb_caramoran_virac_lora")
)

app = FastAPI(title="Caramoran and Virac Translation API")

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
base_model.resize_token_embeddings(len(tokenizer))

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.to(device)
model.eval()

class TranslationRequest(BaseModel):
    text: str
    target_language: str

@app.get("/")
def home():
    return {"message": "Caramoran and Virac Translation API"}

@app.get("/health")
def health():
    return {"status": "ready", "device": device}

@app.post("/api/v1/translate")
def translate(request: TranslationRequest):
    text = request.text.strip()
    language = request.target_language.strip().lower()

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if language not in ["caramoran", "virac"]:
        raise HTTPException(
            status_code=400,
            detail="Target language must be Caramoran or Virac"
        )

    prompt = f"Translate English to {language}: {text}"

    try:
        start = time.time()

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=4
            )

        translation = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        latency_ms = (time.time() - start) * 1000

        return {
            "source_text": text,
            "target_language": language,
            "translation": translation,
            "latency_ms": round(latency_ms, 2)
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

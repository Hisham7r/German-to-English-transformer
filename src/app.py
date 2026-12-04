from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.serve import load_model, translate

# Input limit in characters, measured with the real tokenizer: general German
# text reaches 90 source tokens (with <sos>/<eos>) at 276-309 characters,
# Multi30k-style text at 381 or more. The positional encoding has only
# max_len = 100 positions, so a longer source cannot be encoded at all.
# The page's textarea maxlength in static/index.html must use the same number.
MAX_INPUT_CHARS = 250

INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)

    @field_validator("text")
    @classmethod
    def not_only_spaces(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or only spaces")
        return value


class TranslateResponse(BaseModel):
    translation: str
    time_taken: float


app = FastAPI(title="German-to-English Translation API")

# Module level on purpose: runs once when the server process starts, not per request.
model, tokenizer, config = load_model()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/translate", response_model=TranslateResponse)
def translate_endpoint(request: TranslateRequest):
    result = translate(request.text, model, tokenizer, config)
    return TranslateResponse(**result)

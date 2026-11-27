FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY configs/ configs/
COPY data/bpe_tokenizer.json data/bpe_tokenizer.json
COPY src/ src/
COPY experiments/best_model_weights.pt experiments/best_model_weights.pt
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]

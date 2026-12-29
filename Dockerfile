FROM python:3.11-slim

WORKDIR /app

ENV HF_HOME=/app/hf_cache

RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import torch; from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('NeuML/pubmedbert-base-embeddings'); CrossEncoder('ncbi/MedCPT-Cross-Encoder', device='cpu', activation_fn=torch.nn.Identity())"

COPY backend ./backend

EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]

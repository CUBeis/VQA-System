# VQA — conversational Vision-Language chat, deployed as a Hugging Face Docker Space.
# Chat runs over NVIDIA NIM (OpenAI-compatible), so the serving image needs no torch.
FROM python:3.11-slim

WORKDIR /app

# Serving dependencies only (FastAPI + openai + Pillow), not the training stack.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY . .

# Hugging Face Spaces provides a writable working dir and expects port 7860.
ENV VQA_PROJECT_ROOT=/app \
    PYTHONUNBUFFERED=1 \
    PORT=7860

EXPOSE 7860

# NVIDIA_API_KEY is provided at runtime as a Space secret (never baked into the image).
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]

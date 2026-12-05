FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/app/.torch

# PyTorch version CPU d'abord (beaucoup plus légère que la version GPU), puis le reste.
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Poids du pré-filtre (MobileNetV3 ImageNet) téléchargés UNE fois, à la construction de l'image :
# le serveur n'a rien à télécharger au démarrage.
RUN python -c "from torchvision import models; models.mobilenet_v3_large(weights='DEFAULT')"

COPY app ./app
COPY src ./src
COPY models ./models
COPY data ./data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Cloud Run impose son port dans la variable PORT (8080) ; en local : 8000
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}

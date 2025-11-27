# Dockerfile - Cloud Worker
# Servidor de classificação com EfficientNet

FROM python:3.11-slim

# Instalar dependências do sistema necessárias para PyTorch e PIL
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Diretório de trabalho
WORKDIR /app

# Copiar requirements
COPY requirements.txt .

# Instalar dependências Python
# PyTorch CPU-only para economizar espaço
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código
COPY inference.py .
COPY worker.py .

# Criar diretório para cache do modelo
RUN mkdir -p /tmp/models

# Expor porta (Render usa PORT env var)
EXPOSE 8000

# Comando para iniciar o servidor
# Render define a variável PORT automaticamente
CMD uvicorn worker:app --host 0.0.0.0 --port ${PORT:-8000}


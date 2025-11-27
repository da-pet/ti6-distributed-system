# Dockerfile - Cloud Master
# Servidor de distribuição round-robin

FROM python:3.11-slim

# Diretório de trabalho
WORKDIR /app

# Copiar requirements
COPY requirements.txt .

# Instalar dependências
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código
COPY master.py .

# Expor porta (Render usa PORT env var)
EXPOSE 8000

# Comando para iniciar o servidor
# Render define a variável PORT automaticamente
CMD uvicorn master:app --host 0.0.0.0 --port ${PORT:-8000}


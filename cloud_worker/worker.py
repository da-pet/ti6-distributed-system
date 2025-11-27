"""
Cloud Worker - Servidor de Classificação
Recebe crops do mestre e classifica usando EfficientNet-B0
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from PIL import Image
import io
import base64
import time
import logging
import os
from inference import EfficientNetClassifier

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Inicializar FastAPI
app = FastAPI(
    title="Worker Classification Service",
    description="Serviço worker para classificação de materiais recicláveis",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configurações
MODEL_PATH = os.getenv("MODEL_PATH", None)  # Se None, baixa do Google Drive
WORKER_ID = os.getenv("WORKER_ID", "worker-unknown")

# Variável global para o classificador (carregado na inicialização)
classifier: Optional[EfficientNetClassifier] = None

# Estatísticas do worker
stats = {
    "total_classifications": 0,
    "total_time_ms": 0,
    "errors": 0,
    "worker_id": WORKER_ID
}


# Modelos Pydantic
class ClassifyRequest(BaseModel):
    """Requisição de classificação"""
    image_data: str  # base64 encoded image


class ClassifyResponse(BaseModel):
    """Resposta de classificação"""
    className: str
    confidence: float
    processing_time_ms: float
    worker_id: str
    alternatives: Optional[list] = None


@app.on_event("startup")
async def startup_event():
    """
    Evento executado na inicialização do worker
    Carrega o modelo EfficientNet-B0
    """
    global classifier
    
    logger.info("="*60)
    logger.info(f"Iniciando Worker: {WORKER_ID}")
    logger.info("="*60)
    
    try:
        logger.info("Carregando modelo EfficientNet-B0...")
        
        # Se MODEL_PATH não foi fornecido, o modelo será baixado do Google Drive
        classifier = EfficientNetClassifier(model_path=MODEL_PATH, device="cpu")
        
        logger.info("✓ Worker pronto para receber requisições!")
        logger.info(f"Classes disponíveis: {classifier.class_names}")
        
    except Exception as e:
        logger.error(f"✗ Erro ao carregar modelo: {e}", exc_info=True)
        logger.error("O worker iniciará, mas não funcionará corretamente!")
        classifier = None
    
    logger.info("="*60)


@app.get("/")
async def root():
    """Endpoint raiz"""
    return {
        "service": "Worker Classification Service",
        "worker_id": WORKER_ID,
        "status": "running" if classifier is not None else "error",
        "model_loaded": classifier is not None
    }


@app.get("/health")
async def health_check():
    """Endpoint de health check"""
    if classifier is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    return {
        "status": "healthy",
        "worker_id": WORKER_ID,
        "model_loaded": True,
        "stats": stats
    }


@app.post("/classify", response_model=ClassifyResponse)
async def classify(request: ClassifyRequest):
    """
    Endpoint principal: classifica uma imagem (crop)
    
    Args:
        request: Dados da imagem em base64
        
    Returns:
        Resultado da classificação
    """
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Classificador não está disponível. Modelo não foi carregado."
        )
    
    start_time = time.time()
    
    try:
        # 1. Decodificar imagem base64
        try:
            image_bytes = base64.b64decode(request.image_data)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            logger.error(f"Erro ao decodificar imagem: {e}")
            raise HTTPException(status_code=400, detail=f"Imagem inválida: {str(e)}")
        
        # 2. Classificar
        predicted_class, confidence, alternatives = classifier.predict(image)
        
        processing_time = (time.time() - start_time) * 1000
        
        # 3. Atualizar estatísticas
        stats["total_classifications"] += 1
        stats["total_time_ms"] += processing_time
        
        logger.info(
            f"Classificação #{stats['total_classifications']}: "
            f"{predicted_class} ({confidence:.2%}) em {processing_time:.2f}ms"
        )
        
        # 4. Retornar resultado
        return ClassifyResponse(
            className=predicted_class,
            confidence=confidence,
            processing_time_ms=processing_time,
            worker_id=WORKER_ID,
            alternatives=[
                {"className": alt_class, "confidence": alt_conf}
                for alt_class, alt_conf in alternatives
            ]
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro na classificação: {e}", exc_info=True)
        stats["errors"] += 1
        raise HTTPException(status_code=500, detail=f"Erro na classificação: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Retorna estatísticas do worker"""
    avg_time = (
        stats["total_time_ms"] / stats["total_classifications"]
        if stats["total_classifications"] > 0
        else 0
    )
    
    return {
        "worker_id": WORKER_ID,
        "stats": stats,
        "average_time_ms": avg_time,
        "model_loaded": classifier is not None,
        "classes": classifier.class_names if classifier else []
    }


@app.post("/reset_stats")
async def reset_stats():
    """Reset das estatísticas (útil para testes)"""
    global stats
    stats = {
        "total_classifications": 0,
        "total_time_ms": 0,
        "errors": 0,
        "worker_id": WORKER_ID
    }
    logger.info("Estatísticas resetadas")
    return {"message": "Estatísticas resetadas", "stats": stats}


@app.get("/classes")
async def get_classes():
    """Retorna as classes disponíveis"""
    if classifier is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    return {
        "classes": classifier.class_names,
        "total": len(classifier.class_names)
    }


if __name__ == "__main__":
    import uvicorn
    
    # Porta configurável via ambiente (para rodar múltiplos workers localmente)
    port = int(os.getenv("PORT", "8001"))
    
    # Rodar servidor
    uvicorn.run(
        "worker:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info"
    )


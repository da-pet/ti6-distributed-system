"""
Cloud Master - Servidor de Distribuição de Carga
Recebe múltiplos crops e distribui entre workers usando round-robin
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import aiohttp
import asyncio
import time
import logging
import os
from itertools import cycle

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Inicializar FastAPI
app = FastAPI(
    title="Master Load Balancer",
    description="Servidor mestre para distribuição de classificações entre workers",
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

# Configurações dos Workers
# Em produção, essas URLs serão configuradas como variáveis de ambiente
WORKER_URLS = [
    os.getenv("WORKER_1_URL", "http://localhost:8001"),
    os.getenv("WORKER_2_URL", "http://localhost:8002"),
]

# Round-robin iterator
worker_cycle = cycle(WORKER_URLS)

# Estatísticas
stats = {
    "total_requests": 0,
    "total_crops_processed": 0,
    "worker_requests": {url: 0 for url in WORKER_URLS},
    "errors": 0
}


# Modelos Pydantic
class CropData(BaseModel):
    """Dados de um crop para classificação"""
    image_data: str  # base64
    crop_id: int
    metadata: dict


class ClassifyBatchRequest(BaseModel):
    """Requisição de classificação em lote"""
    crops: List[CropData]


class ClassificationResult(BaseModel):
    """Resultado de classificação de um crop"""
    className: str
    confidence: float
    processing_time_ms: float
    worker_url: Optional[str] = None


@app.on_event("startup")
async def startup_event():
    """Evento de inicialização"""
    logger.info("="*60)
    logger.info("Iniciando Master Load Balancer...")
    logger.info("="*60)
    logger.info(f"Workers configurados: {len(WORKER_URLS)}")
    for i, url in enumerate(WORKER_URLS, 1):
        logger.info(f"  Worker {i}: {url}")
    logger.info("="*60)
    
    # Verificar saúde dos workers
    await check_workers_health()


@app.get("/")
async def root():
    """Endpoint raiz"""
    return {
        "service": "Master Load Balancer",
        "status": "running",
        "workers": len(WORKER_URLS),
        "algorithm": "round-robin"
    }


@app.get("/health")
async def health_check():
    """Health check do mestre"""
    workers_status = await check_workers_health()
    
    return {
        "status": "healthy",
        "workers": workers_status,
        "stats": stats
    }


async def check_workers_health() -> dict:
    """
    Verifica a saúde de todos os workers
    
    Returns:
        Dicionário com status de cada worker
    """
    workers_status = {}
    
    async with aiohttp.ClientSession() as session:
        for worker_url in WORKER_URLS:
            try:
                async with session.get(
                    f"{worker_url}/health",
                    timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    if response.status == 200:
                        workers_status[worker_url] = "healthy"
                    else:
                        workers_status[worker_url] = "unhealthy"
            except Exception as e:
                logger.warning(f"Worker {worker_url} não respondeu: {e}")
                workers_status[worker_url] = "unreachable"
    
    return workers_status


def get_next_worker() -> str:
    """
    Retorna o próximo worker na rotação round-robin
    
    Returns:
        URL do worker
    """
    return next(worker_cycle)


async def classify_crop_on_worker(
    worker_url: str,
    crop_data: CropData,
    session: aiohttp.ClientSession,
    retry_count: int = 2
) -> dict:
    """
    Classifica um crop em um worker específico
    
    Args:
        worker_url: URL do worker
        crop_data: Dados do crop
        session: Sessão aiohttp
        retry_count: Número de tentativas em caso de falha
        
    Returns:
        Resultado da classificação
    """
    for attempt in range(retry_count):
        try:
            logger.info(f"Enviando crop {crop_data.crop_id} para {worker_url} (tentativa {attempt + 1})")
            
            start_time = time.time()
            
            async with session.post(
                f"{worker_url}/classify",
                json={"image_data": crop_data.image_data},
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    processing_time = (time.time() - start_time) * 1000
                    
                    # Atualizar estatísticas
                    stats["worker_requests"][worker_url] += 1
                    
                    logger.info(
                        f"Crop {crop_data.crop_id} classificado por {worker_url}: "
                        f"{result['className']} ({result['confidence']:.2%}) em {processing_time:.2f}ms"
                    )
                    
                    return {
                        "className": result["className"],
                        "confidence": result["confidence"],
                        "processing_time_ms": processing_time,
                        "worker_url": worker_url
                    }
                else:
                    error_text = await response.text()
                    logger.error(f"Worker {worker_url} retornou erro {response.status}: {error_text}")
                    
                    if attempt < retry_count - 1:
                        # Tentar outro worker
                        worker_url = get_next_worker()
                        continue
                    
        except asyncio.TimeoutError:
            logger.error(f"Timeout ao classificar crop {crop_data.crop_id} em {worker_url}")
            if attempt < retry_count - 1:
                worker_url = get_next_worker()
                continue
                
        except Exception as e:
            logger.error(f"Erro ao classificar crop {crop_data.crop_id}: {e}")
            if attempt < retry_count - 1:
                worker_url = get_next_worker()
                continue
    
    # Se todas as tentativas falharam
    stats["errors"] += 1
    raise Exception(f"Falha ao classificar crop {crop_data.crop_id} após {retry_count} tentativas")


@app.post("/classify_batch")
async def classify_batch(request: ClassifyBatchRequest):
    """
    Classifica múltiplos crops em paralelo, distribuindo entre workers
    
    Args:
        request: Lista de crops para classificar
        
    Returns:
        Lista de resultados de classificação
    """
    start_time = time.time()
    
    logger.info("="*60)
    logger.info(f"Recebida requisição de classificação em lote: {len(request.crops)} crops")
    
    # Atualizar estatísticas
    stats["total_requests"] += 1
    stats["total_crops_processed"] += len(request.crops)
    
    try:
        # Criar sessão HTTP
        async with aiohttp.ClientSession() as session:
            # Criar tasks para classificação paralela
            tasks = []
            
            for crop_data in request.crops:
                # Round-robin: pegar próximo worker
                worker_url = get_next_worker()
                
                # Criar task assíncrona
                task = classify_crop_on_worker(worker_url, crop_data, session)
                tasks.append(task)
            
            # Executar todas as classificações em paralelo
            logger.info(f"Iniciando classificação paralela de {len(tasks)} crops...")
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Processar resultados (verificar erros)
            final_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Erro ao classificar crop {i}: {result}")
                    # Retornar resultado padrão em caso de erro
                    final_results.append({
                        "className": "unknown",
                        "confidence": 0.0,
                        "processing_time_ms": 0,
                        "error": str(result)
                    })
                else:
                    final_results.append(result)
            
            total_time = (time.time() - start_time) * 1000
            
            logger.info(f"Classificação em lote concluída em {total_time:.2f}ms")
            logger.info(f"Tempo médio por crop: {total_time / len(request.crops):.2f}ms")
            logger.info("="*60)
            
            return {
                "success": True,
                "total_crops": len(request.crops),
                "results": final_results,
                "total_time_ms": total_time,
                "average_time_ms": total_time / len(request.crops)
            }
    
    except Exception as e:
        logger.error(f"Erro na classificação em lote: {e}", exc_info=True)
        stats["errors"] += 1
        raise HTTPException(status_code=500, detail=f"Erro na classificação: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Retorna estatísticas do mestre"""
    return {
        "stats": stats,
        "workers": WORKER_URLS,
        "active": True
    }


@app.post("/reset_stats")
async def reset_stats():
    """Reset das estatísticas (útil para testes)"""
    global stats
    stats = {
        "total_requests": 0,
        "total_crops_processed": 0,
        "worker_requests": {url: 0 for url in WORKER_URLS},
        "errors": 0
    }
    logger.info("Estatísticas resetadas")
    return {"message": "Estatísticas resetadas", "stats": stats}


if __name__ == "__main__":
    import uvicorn
    
    # Rodar servidor
    uvicorn.run(
        "master:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )


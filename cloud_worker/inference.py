"""
Inference Engine - Classificação com EfficientNet-B0
Módulo responsável pela lógica de inferência do modelo de classificação
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from torchvision import transforms as T
from PIL import Image
import logging
import gdown
import os
from typing import Tuple, List

logger = logging.getLogger(__name__)


class ResizeWithPadding:
    """
    Transforma customizada para resize com padding (mantém aspect ratio)
    Mesma transformação usada no treinamento
    """
    
    def __init__(self, size: Tuple[int, int]):
        self.size = size
    
    def __call__(self, img: Image.Image) -> Image.Image:
        # Resize mantendo aspect ratio
        img.thumbnail(self.size, Image.Resampling.LANCZOS)
        
        # Criar imagem com fundo preto
        new_img = Image.new("RGB", self.size, (0, 0, 0))
        
        # Colar imagem no centro
        paste_x = (self.size[0] - img.width) // 2
        paste_y = (self.size[1] - img.height) // 2
        new_img.paste(img, (paste_x, paste_y))
        
        return new_img


class EfficientNetClassifier:
    """
    Classe para carregar e executar o modelo EfficientNet-B0
    """
    
    def __init__(self, model_path: str = None, device: str = "cpu"):
        """
        Inicializa o classificador
        
        Args:
            model_path: Caminho para o arquivo .pth (local ou será baixado)
            device: Device para executar ('cpu' ou 'cuda')
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        logger.info(f"Usando device: {self.device}")
        
        # Classes do modelo (7 classes de materiais recicláveis)
        self.class_names = [
            "bottle",      # 0 - Garrafas plásticas
            "canister",    # 1 - Galões/Canisters
            "cans",        # 2 - Latas
            "detergent",   # 3 - Detergentes
            "glass",       # 4 - Vidro
            "juice",       # 5 - Caixas de suco (papelão)
            "milk"         # 6 - Caixas de leite (papelão)
        ]
        
        # Transformações de pré-processamento (iguais ao treinamento)
        self.transform = T.Compose([
            ResizeWithPadding((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Carregar modelo
        logger.info("Carregando modelo EfficientNet-B0...")
        self.model = self._load_model(model_path)
        self.model.eval()
        logger.info("✓ Modelo carregado com sucesso!")
    
    def _load_model(self, model_path: str = None) -> nn.Module:
        """
        Carrega o modelo EfficientNet-B0
        
        Args:
            model_path: Caminho para o arquivo .pth
            
        Returns:
            Modelo carregado
        """
        # Se não foi fornecido path, tentar baixar do Google Drive
        if model_path is None or not os.path.exists(model_path):
            model_path = self._download_model_from_drive()
        
        # Criar arquitetura do modelo
        model = efficientnet_b0(weights=None)
        
        # Modificar última camada para 7 classes
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            len(self.class_names)
        )
        
        # Carregar pesos treinados
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            model.load_state_dict(state_dict)
            logger.info(f"✓ Pesos carregados de: {model_path}")
        except Exception as e:
            logger.error(f"✗ Erro ao carregar pesos: {e}")
            raise
        
        model.to(self.device)
        return model
    
    def _download_model_from_drive(self) -> str:
        """
        Baixa o modelo do Google Drive
        
        Returns:
            Caminho para o arquivo baixado
        """
        # ID do arquivo no Google Drive
        file_id = "1GKMKB660CS66vDeMPrReBNa4WXjY9oC-"
        
        # Caminho de destino
        model_dir = "/tmp/models"
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "efficientnet_model.pth")
        
        # Verificar se já foi baixado
        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path)
            logger.info(f"Modelo já existe em cache: {model_path} ({file_size} bytes)")
            # Verificar se o arquivo tem tamanho razoável (> 10MB)
            if file_size > 10_000_000:
                return model_path
            else:
                logger.warning("Arquivo em cache parece corrompido, baixando novamente...")
                os.remove(model_path)
        
        logger.info("Baixando modelo do Google Drive...")
        logger.info(f"File ID: {file_id}")
        
        try:
            # Método 1: Tentar com gdown usando file ID diretamente
            logger.info("Tentando método 1: gdown com file ID...")
            gdown.download(id=file_id, output=model_path, quiet=False)
            
            # Verificar se o download foi bem-sucedido
            if os.path.exists(model_path) and os.path.getsize(model_path) > 10_000_000:
                logger.info(f"✓ Modelo baixado com sucesso: {model_path}")
                logger.info(f"✓ Tamanho: {os.path.getsize(model_path)} bytes")
                return model_path
            else:
                raise Exception("Arquivo baixado está vazio ou corrompido")
                
        except Exception as e1:
            logger.error(f"Método 1 falhou: {e1}")
            
            # Método 2: Tentar com URL completa
            try:
                logger.info("Tentando método 2: gdown com URL completa...")
                drive_url = f"https://drive.google.com/uc?id={file_id}"
                gdown.download(drive_url, model_path, quiet=False, fuzzy=True)
                
                if os.path.exists(model_path) and os.path.getsize(model_path) > 10_000_000:
                    logger.info(f"✓ Modelo baixado com sucesso: {model_path}")
                    return model_path
                else:
                    raise Exception("Arquivo baixado está vazio ou corrompido")
                    
            except Exception as e2:
                logger.error(f"Método 2 falhou: {e2}")
                
                # Método 3: Tentar com requests direto
                try:
                    logger.info("Tentando método 3: download direto com requests...")
                    import requests
                    
                    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
                    
                    session = requests.Session()
                    response = session.get(download_url, stream=True)
                    
                    # Google Drive pode pedir confirmação para arquivos grandes
                    for key, value in response.cookies.items():
                        if key.startswith('download_warning'):
                            download_url = f"https://drive.google.com/uc?export=download&confirm={value}&id={file_id}"
                            response = session.get(download_url, stream=True)
                            break
                    
                    # Baixar arquivo
                    with open(model_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=32768):
                            if chunk:
                                f.write(chunk)
                    
                    if os.path.exists(model_path) and os.path.getsize(model_path) > 10_000_000:
                        logger.info(f"✓ Modelo baixado com sucesso: {model_path}")
                        return model_path
                    else:
                        raise Exception("Arquivo baixado está vazio ou corrompido")
                        
                except Exception as e3:
                    logger.error(f"Método 3 falhou: {e3}")
                    raise Exception(
                        f"Falha ao baixar modelo do Google Drive após 3 tentativas. "
                        f"Verifique:\n"
                        f"1. Se o arquivo tem permissões públicas (Qualquer pessoa com o link)\n"
                        f"2. Se o link está correto: https://drive.google.com/file/d/{file_id}\n"
                        f"3. Se o arquivo não foi deletado do Drive\n"
                        f"Erros: {e1}, {e2}, {e3}"
                    )
    
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """
        Pré-processa uma imagem para inferência
        
        Args:
            image: Imagem PIL
            
        Returns:
            Tensor preprocessado [1, 3, 224, 224]
        """
        # Garantir que está em RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Aplicar transformações
        img_tensor = self.transform(image)
        
        # Adicionar dimensão de batch
        img_tensor = img_tensor.unsqueeze(0)
        
        return img_tensor.to(self.device)
    
    def predict(self, image: Image.Image) -> Tuple[str, float, List[Tuple[str, float]]]:
        """
        Realiza predição em uma imagem
        
        Args:
            image: Imagem PIL
            
        Returns:
            Tupla com (classe_predita, confiança, top_3_alternativas)
        """
        # Pré-processar
        img_tensor = self.preprocess(image)
        
        # Inferência
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
        
        # Classe principal
        confidence, predicted_idx = torch.max(probabilities, 0)
        predicted_class = self.class_names[predicted_idx.item()]
        confidence_value = float(confidence.item())
        
        # Top 3 alternativas
        top3_prob, top3_idx = torch.topk(probabilities, k=min(3, len(self.class_names)))
        alternatives = [
            (self.class_names[idx.item()], float(prob.item()))
            for idx, prob in zip(top3_idx, top3_prob)
        ]
        
        return predicted_class, confidence_value, alternatives
    
    def get_class_probabilities(self, image: Image.Image) -> dict:
        """
        Retorna probabilidades para todas as classes
        
        Args:
            image: Imagem PIL
            
        Returns:
            Dicionário {classe: probabilidade}
        """
        img_tensor = self.preprocess(image)
        
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
        
        return {
            class_name: float(prob.item())
            for class_name, prob in zip(self.class_names, probabilities)
        }


# Função auxiliar para teste standalone
if __name__ == "__main__":
    import sys
    
    # Teste básico
    print("Inicializando classificador...")
    classifier = EfficientNetClassifier()
    
    if len(sys.argv) > 1:
        # Testar com imagem fornecida
        image_path = sys.argv[1]
        print(f"\nClassificando imagem: {image_path}")
        
        img = Image.open(image_path).convert("RGB")
        predicted_class, confidence, alternatives = classifier.predict(img)
        
        print(f"\n{'='*50}")
        print(f"Resultado:")
        print(f"  Classe: {predicted_class}")
        print(f"  Confiança: {confidence:.2%}")
        print(f"\nAlternativas:")
        for alt_class, alt_conf in alternatives:
            print(f"  {alt_class}: {alt_conf:.2%}")
        print(f"{'='*50}\n")
    else:
        print("✓ Classificador inicializado com sucesso!")
        print("Uso: python inference.py <caminho_imagem.jpg>")


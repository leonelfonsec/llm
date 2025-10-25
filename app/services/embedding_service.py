"""
Servicio de Embeddings para el Sistema RAG
==========================================

Este módulo implementa la funcionalidad de inicializar y proveer modelos de embeddings
para el almacenamiento y búsqueda semántica en el sistema RAG.

TAREAS SEMANA 2:
- Inicializar GoogleGenerativeAIEmbeddings con el modelo especificado
- Proveer el modelo para uso en RetrievalService (ChromaDB)
- Opcionalmente: implementar método para generar embeddings explícitamente (Uso de otra base de datos vectorial)

TUTORIAL:
- RAG paso a paso, parte 2: embeddings y base de datos vectorial
"""

from typing import List
from langchain_google_genai import GoogleGenerativeAIEmbeddings


class EmbeddingService:
    """
    Servicio para generar embeddings usando Google Generative AI.
    
    IMPLEMENTACIÓN REQUERIDA:
    - __init__: Inicializar el modelo de embeddings
    - get_embeddings_model: Retornar el modelo para uso externo
    """
    
    def __init__(self, model: str = "models/embedding-001"):
        """
        Inicializa el servicio de embeddings con el modelo de Google AI.
        
        TODO SEMANA 2:
        - Guardar model en self.model_name
        - Inicializar self.embeddings_model con GoogleGenerativeAIEmbeddings
        
        NOTA: ChromaDB usará este modelo para generar embeddings automáticamente
        
        Args:
            model: Nombre del modelo de embeddings (ej: "models/embedding-001")
        """
        # TODO SEMANA 2: Implementar inicialización del modelo
        #pass
        self.model_name = model
        self.embeddings_model = GoogleGenerativeAIEmbeddings(model=self.model_name)
    
    def get_embeddings_model(self) -> GoogleGenerativeAIEmbeddings:
        """
        Retorna el modelo de embeddings para uso externo.
        
        TODO SEMANA 2:
        - Retornar self.embeddings_model
        
        NOTA: Este método es llamado por RetrievalService para crear el vector store
        
        Returns:
            Instancia del modelo de embeddings
        """
        # TODO SEMANA 2: Retornar el modelo
        #pass
        return self.embeddings_model
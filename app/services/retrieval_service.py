"""
Servicio de Retrieval para el Sistema RAG
==========================================

Este módulo implementa la funcionalidad de almacenamiento y recuperación de documentos
usando una base de datos vectorial ChromaDB.

TAREAS SEMANA 2:
- Crear vector store con ChromaDB
- Implementar similarity_search para recuperar documentos relevantes
- Opcionalmente: crear retrievers configurables

TAREAS SEMANA 3:
- Implementar reranking de documentos recuperados (método rerank_documents)
- El reranking mejora la relevancia de los documentos usando modelos cross-encoder

TUTORIALES:
- RAG paso a paso, parte 2: embeddings y base de datos vectorial
- RAG paso a paso, parte 3: recuperación y generación de respuestas
- Reranking con LangChain
"""

import os
import shutil
import time
from typing import List, Dict, Any, Tuple, Optional

from langchain.schema import Document
from langchain_chroma import Chroma
from app.services.embedding_service import EmbeddingService
from sentence_transformers import CrossEncoder


class RetrievalService:
    """
    Servicio para almacenar y recuperar documentos usando ChromaDB.
    
    IMPLEMENTACIÓN REQUERIDA (SEMANA 2):
    - __init__: Inicializar el servicio
    - create_vector_store: Crear base de datos vectorial con chunks
    - get_vector_store: Obtener un vector store existente
    - similarity_search: Buscar documentos similares a una consulta
    
    IMPLEMENTACIÓN REQUERIDA (SEMANA 3):
    - rerank_documents: Reordenar documentos por relevancia usando cross-encoder
    """
    
    def __init__(self, persist_directory: str = "./chroma_db"): # Ejemplo con el uso de ChromaDB
        """
        Inicializa el servicio de retrieval.
        
        TODO SEMANA 2:
        - Guardar persist_directory
        - Inicializar cache de vector stores (diccionario)
        
        TODO SEMANA 3 (OPCIONAL):
        - Inicializar modelo de reranking (cross-encoder) si se desea
        - O dejar que se inicialice bajo demanda en rerank_documents()
        
        Args:
            persist_directory: Directorio donde se almacenará ChromaDB
        """
        # TODO SEMANA 2: Implementar inicialización
        #pass
        self.persist_directory = persist_directory
        self._stores: Dict[str, Chroma] = {}  # cache en memoria
    #     self._reranker = None
    

    # def get_reranker(self):
    #         if self._reranker is None:
    #             #self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    #             self._reranker = CrossEncoder("jinaai/jina-reranker-v1-base-es")
    #             #self._reranker = CrossEncoder("BAAI/bge-reranker-base")
                
    #         return self._reranker
    
    def create_vector_store(
        self,
        documents: List[Document],
        collection_name: str,
        force_rebuild: bool = True,
        embedding_service: EmbeddingService = None,
        batch_size: int = 90
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Crea una base de datos vectorial ChromaDB con los documentos proporcionados.
        
        TODO SEMANA 2:
        - Obtener el modelo de embeddings desde embedding_service
        - Si force_rebuild, eliminar colección anterior
        - Crear Chroma vector store con:
          * collection_name
          * embedding_function (del embedding_service)
          * persist_directory específico para la colección
        - Extraer texts, metadatas e ids de los documentos
        - Agregar documents al vector store con add_texts()
        - Guardar en cache
        - Retornar (True, embedding_stats) si éxito, (False, error_dict) si falla
        
        IMPORTANTE - RATE LIMITING:
        - Google AI Free Tier: 100 requests/minuto
        - Procesar en batches de ~90 chunks
        - Esperar 65 segundos entre batches
        - Ver documentación adicional sobre límites de cuota
        
        Args:
            documents: Lista de chunks a almacenar
            collection_name: Nombre de la colección
            force_rebuild: Si True, elimina la colección existente
            embedding_service: Servicio de embeddings
            batch_size: Chunks por batch (default: 90 para free tier)
            
        Returns:
            Tuple[bool, Dict]: (éxito, estadísticas_o_error)
        """
        # TODO SEMANA 2: Implementar creación de vector store
        #pass
        try:
            if embedding_service is None:
                embedding_service = EmbeddingService()
            embeddings = embedding_service.get_embeddings_model()

            col_dir = os.path.join(self.persist_directory, collection_name)
            if force_rebuild and os.path.isdir(col_dir):
                shutil.rmtree(col_dir)

            vs = Chroma(
                collection_name=collection_name,
                embedding_function=embeddings,
                persist_directory=col_dir,
            )

            # Batching por límites de cuota
            total = len(documents)
            added = 0
            for i in range(0, total, batch_size):
                batch = documents[i:i + batch_size]
                texts = [d.page_content for d in batch]
                metadatas = [d.metadata for d in batch]
                ids = [
                    f"{m.get('source_file','doc')}_{m.get('chunk_index',i+j)}"
                    for j, m in enumerate(metadatas)
                ]
                vs.add_texts(texts=texts, metadatas=metadatas, ids=ids)
                print(f" ✅ Batch {i//batch_size + 1} agregado")
                added += len(batch)

                # Si aún quedan batches, respetar límites (free tier sugerido)
                if i + batch_size < total:
                    time.sleep(65)

            #vs.persist()
            self._stores[collection_name] = vs
            print(f" 🎉 Indexed {added}/{total} chunks → {collection_name}")
            return True, {"chunks_indexed": added, "collection": collection_name, "path": col_dir}
        except Exception as e:
            import traceback
            print("❌ Error detallado al crear VectorStore:", str(e))
            traceback.print_exc()
            return False, {"error": str(e), "collection": collection_name}
    
    def get_vector_store(
        self, 
        collection_name: str, 
        embedding_service: EmbeddingService = None
    ) -> Optional[Chroma]:
        """
        Obtiene un vector store existente.
        
        TODO SEMANA 2:
        - Verificar cache primero
        - Si no está en cache, verificar si existe en disco
        - Si existe, cargar con Chroma() y guardar en cache
        - Retornar vector store o None
        
        Args:
            collection_name: Nombre de la colección
            embedding_service: Servicio de embeddings
            
        Returns:
            Instancia de Chroma o None si no existe
        """
        # TODO SEMANA 2: Implementar obtención de vector store
        #pass
        if collection_name in self._stores:
            return self._stores[collection_name]

        col_dir = os.path.join(self.persist_directory, collection_name)
        if not os.path.isdir(col_dir):
            return None

        if embedding_service is None:
            embedding_service = EmbeddingService()
        embeddings = embedding_service.get_embeddings_model()

        vs = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=col_dir,
        )
        self._stores[collection_name] = vs
        return vs
    
    def similarity_search(
        self, 
        query: str, 
        collection_name: str = "default",
        k: int = 3,
        embedding_service: EmbeddingService = None
    ) -> List[Document]:
        """
        Busca documentos similares a la consulta.
        
        TODO SEMANA 2:
        - Obtener vector_store con get_vector_store()
        - Usar vector_store.similarity_search(query, k=k)
        - Retornar lista de documentos relevantes
        
        NOTA: Este método es llamado por ask.py para recuperar contexto
        
        Args:
            query: Consulta del usuario
            collection_name: Nombre de la colección
            k: Número de documentos a recuperar
            embedding_service: Servicio de embeddings
            
        Returns:
            Lista de documentos relevantes (objetos Document)
        """
        # TODO SEMANA 2: Implementar similarity search
        ##pass
        vs = self.get_vector_store(collection_name, embedding_service)
        if vs is None:
            return []
        return vs.similarity_search(query, k=k)
    
    def rerank_documents(
        self, 
        query: str, 
        documents: List[Document], 
        top_n: int = 5
    ) -> List[Document]:
        """
        Reordena documentos recuperados usando un modelo de reranking.
        
        TODO SEMANA 3:
        - Importar un modelo cross-encoder (ej: sentence_transformers.CrossEncoder)
        - Crear pares (query, doc.page_content) para cada documento
        - Calcular scores de relevancia con el modelo
        - Ordenar documentos por score (descendente)
        - IMPORTANTE: Añadir 'rerank_score' a doc.metadata de cada documento
        - Retornar top_n documentos reordenados
        
        MODELOS SUGERIDOS (escoger uno):
        - sentence-transformers: CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        - Cohere: rerank-v3.5
        - Jina AI: jina-reranker-v1-base-en
        - Cualquier modelo open-source de reranking
        
        NOTA: Este método es llamado por ask.py después de similarity_search
        cuando el parámetro use_reranking=True
        
        Args:
            query: Consulta del usuario
            documents: Lista de documentos del similarity_search
            top_n: Número de documentos a retornar
            
        Returns:
            List[Document]: Documentos reordenados con 'rerank_score' en metadata
        """
        # TODO SEMANA 3: Implementar reranking
        # Por defecto retornar documentos sin reordenar
        #return documents[:top_n]
        print("[DEBUG] Entrando a rerank_documents()")
        if not documents:
            print("[RERANK] No hay documentos para reranquear")
            return []

        # Import perezoso para evitar costo si no se usa
        try:
            from sentence_transformers import CrossEncoder
            print("[RERANK] sentence_transformers importado OK")
        except Exception:
            # Si no está disponible, retornar sin reordenar (fallback)
            print("[RERANK][ERROR] No se pudo importar sentence_transformers:")
            return documents[:top_n]

        # Modelo liviano y probado para RAG
        #model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        #model = CrossEncoder("jinaai/jina-reranker-v1-base-es")
        model = CrossEncoder("BAAI/bge-reranker-v2-m3")
        

        pairs = [(query, d.page_content) for d in documents]
        #print("pairs: ", pairs)
        scores = model.predict(pairs).tolist()
        print("scores: ", scores)
        for d, s in zip(documents, scores):
            d.metadata = dict(d.metadata or {})
            d.metadata["rerank_score"] = float(s)

        reranked = sorted(documents, key=lambda d: d.metadata.get("rerank_score", 0.0), reverse=True)
        return reranked[:top_n]
    
    def get_collection_info(
        self,
        collection_name: str,
        embedding_service: EmbeddingService = None
    ) -> dict:
        """
        Retorna información básica de una colección Chroma:
        - Si existe la colección
        - Cuántos documentos/chunks tiene
        - Ruta de persistencia
        """

        try:
            vs = self.get_vector_store(collection_name, embedding_service)
            if vs is None:
                return {
                    "exists": False,
                    "documents_indexed": 0,
                    "collection": collection_name,
                    "path": None
                }

            # Versión liviana: pedimos sólo los ids, sin embeddings (rápido y no bloquea)
            data = vs.get(include=[])
            count = len(data.get("ids", []))

            return {
                "exists": True,
                "documents_indexed": count,
                "collection": collection_name,
                "path": getattr(vs, "_persist_directory", None)
            }

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "exists": False,
                "error": str(e),
                "collection": collection_name
            }
    
    def ensure_collection_exists(self, collection_name: str, embedding_service: EmbeddingService):
        """
        Verifica si la colección existe y tiene documentos.
        Si no, crea una colección mínima de prueba con un chunk vacío.
        Evita que fallen los tests en CI cuando la base vectorial no se haya cargado.
        """
        col_dir = os.path.join(self.persist_directory, collection_name)
        if not os.path.isdir(col_dir):
            print(f"[ENSURE] Creando colección mínima para tests → {collection_name}")
            from langchain.schema import Document
            dummy_doc = Document(page_content="Documento de prueba para inicializar colección.", metadata={"source_file": "dummy.txt"})
            self.create_vector_store(
                [dummy_doc],
                collection_name=collection_name,
                force_rebuild=True,
                embedding_service=embedding_service
            )


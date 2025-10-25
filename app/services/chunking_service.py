"""
Servicio de Chunking para el Sistema RAG
========================================

Este módulo implementa la funcionalidad de dividir documentos en fragmentos (chunks)
más pequeños y manejables para su procesamiento en el sistema RAG.

TAREAS SEMANA 2:
- Implementar al menos 2 estrategias de chunking de las 5 disponibles
- Seleccionar las estrategias según las necesidades de tu caso de uso
- Cargar documentos desde la colección
- Aplicar chunking a los documentos
- Retornar chunks con metadatos enriquecidos

TAREAS SEMANA 3:
- Implementar preprocesamiento de PDFs a Markdown usando markitdown
- Integrar el preprocesamiento antes del chunking

TUTORIALES:
- RAG paso a paso, parte 1: ingesta y estrategias de chunking
"""

from enum import Enum
from typing import List, Dict, Any
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain.schema import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pypdf import PdfReader


class ChunkingStrategy(str, Enum):
    """Estrategias de chunking disponibles"""
    RECURSIVE_CHARACTER = "recursive_character"
    FIXED_SIZE = "fixed_size"
    SEMANTIC = "semantic"
    DOCUMENT_STRUCTURE = "document_structure"
    LINGUISTIC_UNITS = "linguistic_units"


class ChunkingService:
    """
    Servicio para segmentar documentos en chunks usando diferentes estrategias.
    
    IMPLEMENTACIÓN REQUERIDA:
    - __init__: Inicializar la estrategia de chunking seleccionada
    - Crear métodos para tus 2 estrategias de chunking elegidas (ej: _create_X_splitter)
    - _preprocess_pdf_to_markdown: Preprocesar PDFs con markitdown (Semana 3)
    - load_documents_from_collection: Cargar documentos aplicando preprocesamiento (Semana 3)
    - process_collection: Aplicar chunking a una colección completa
    """
    
    def __init__(
        self, 
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE_CHARACTER, #Ejemplo
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = None
    ):
        """
        Inicializa el servicio de chunking con la estrategia seleccionada.
        
        TODO SEMANA 2:
        - Guardar los parámetros en self
        - Inicializar self.splitter según la estrategia elegida
        - Implementar métodos auxiliares para crear tus splitters
          (ej: _create_estrategia1_splitter, _create_estrategia2_splitter)
        
        Args:
            strategy: Estrategia de chunking a utilizar
            chunk_size: Tamaño máximo de cada chunk
            chunk_overlap: Solapamiento entre chunks
            separators: Lista de separadores (si tu estrategia lo requiere)

        Hint: En el tutorial y en el frontend se muestran ejemplos de que 
        Args son requeridos para la implementación de las estrategias de chunking.
        """
        # TODO SEMANA 2: Implementar inicialización
        #pass
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

        # Inicializa el splitter según la estrategia
        if strategy == ChunkingStrategy.RECURSIVE_CHARACTER:
            self.splitter = self._create_recursive_splitter()
        elif strategy == ChunkingStrategy.SEMANTIC:
            self.splitter = self._create_semantic_splitter()
        else:
            raise ValueError(f"Estrategia de chunking no soportada: {strategy}")
    
    # ===========================================
    # TODO SEMANA 2: IMPLEMENTAR TUS ESTRATEGIAS DE CHUNKING
    # ===========================================
    # Crear métodos para inicializar tus 2 estrategias de chunking elegidas.
    # Ejemplos de nombres de métodos:
    # - def _create_mi_estrategia1_splitter(self): ...
    # - def _create_mi_estrategia2_splitter(self): ...
    #
    # Cada método debe:
    # - Crear y configurar el splitter correspondiente
    # - Usar los parámetros de self (chunk_size, chunk_overlap, etc.)
    # - Retornar el splitter configurado
    #
    # Referencia: Tutorial 'RAG paso a paso, parte 1: ingesta y estrategias de chunking'
    
    def _create_recursive_splitter(self):
        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )
    
    def _create_semantic_splitter(self):
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        return SemanticChunker(embeddings)



    def _preprocess_pdf_to_markdown(self, pdf_path: Path) -> Path:
        """
        Convierte un archivo PDF a Markdown usando markitdown.
        
        TODO SEMANA 3:
        - Importar markitdown (MarkItDown)
        - Convertir el PDF a texto Markdown
        - Guardar el .md en el mismo directorio que el PDF
        - Retornar ruta al .md si tiene éxito, o ruta al PDF si falla (fallback)
        - Manejar errores (ImportError, excepciones generales)
        
        NOTA: Este paso mejora la extracción de texto de PDFs.
        Revisen si sus resultados son mejores con este preprocesamiento para la reflexion.
        
        Args:
            pdf_path: Ruta al archivo PDF
            
        Returns:
            Path: Ruta al archivo Markdown generado (o PDF original si falla)
        """
        # TODO SEMANA 3: Implementar preprocesamiento con markitdown
        # Hint: Debe tener try/except para fallback automático
        #return pdf_path  # Por defecto retornar PDF sin procesar
        try:
            from markitdown import MarkItDown

            md = MarkItDown()
            result = md.convert(pdf_path)
            md_path = pdf_path.with_suffix(".md")

            with open(md_path, "w", encoding="utf-8") as f:
                f.write(result.text_content)

            return md_path
        except ImportError:
            print("⚠️ MarkItDown no instalado, se usa PDF directamente.")
        except Exception as e:
            print(f"⚠️ Error en preprocesamiento de {pdf_path.name}: {e}")

        return pdf_path
    
    def load_documents_from_collection(self, collection_name: str) -> List[Document]:
        """
        Carga todos los documentos de una colección.
        
        TODO SEMANA 2:
        - Buscar archivos PDF en ./docs/{collection_name}
        - Extraer texto de cada PDF usando PdfReader
        - Crear objetos Document con page_content y metadata
        - Retornar lista de documentos
        
        TODO SEMANA 3:
        - Antes de cargar el PDF, llamar a _preprocess_pdf_to_markdown()
        - Si retorna un .md, cargar desde el Markdown
        - Si retorna un .pdf, usar PdfReader como fallback
        
        METADATA REQUERIDA:
        - source_file: Nombre del archivo
        - source_path: Ruta completa
        - file_size: Tamaño en bytes
        - preprocessed: True/False (Semana 3)
        
        Args:
            collection_name: Nombre de la colección
            
        Returns:
            Lista de objetos Document con contenido y metadatos
        """
        # TODO SEMANA 2 + SEMANA 3: Implementar carga de documentos
        #pass
        docs_dir = Path(f"./docs/{collection_name}")
        documents = []

        for pdf_path in docs_dir.glob("*.pdf"):
            processed_path = self._preprocess_pdf_to_markdown(pdf_path)
            preprocessed = processed_path.suffix == ".md"

            if preprocessed:
                text = processed_path.read_text(encoding="utf-8")
            else:
                reader = PdfReader(processed_path)
                text = "\n".join([p.extract_text() for p in reader.pages if p.extract_text()])

            metadata = {
                "source_file": pdf_path.name,
                "source_path": str(pdf_path),
                "file_size": pdf_path.stat().st_size,
                "preprocessed": preprocessed,
            }
            documents.append(Document(page_content=text, metadata=metadata))
        print(f"[{__name__}] 📄 Documentos cargados para chunking: {len(documents)}")
        return documents
    
    def process_collection(self, collection_name: str) -> List[Document]:
        """
        Procesa una colección completa de documentos aplicando chunking.
        
        TODO SEMANA 2:
        - Llamar a load_documents_from_collection()
        - Para cada documento, aplicar self.splitter
        - Enriquecer cada chunk con metadata adicional:
          * source_file, chunk_index, total_chunks_in_doc
          * chunking_strategy, chunk_size
        - Retornar lista de chunks
        
        NOTA: Este método es llamado por load_documents_service.py
        
        Args:
            collection_name: Nombre de la colección a procesar
            
        Returns:
            Lista de chunks (objetos Document) con metadatos enriquecidos
        """
        # TODO SEMANA 2: Implementar procesamiento de colección
        #pass
        docs = self.load_documents_from_collection(collection_name)
        all_chunks = []

        for doc in docs:
            chunks = self.splitter.split_text(doc.page_content)
            for i, chunk in enumerate(chunks):
                all_chunks.append(Document(
                    page_content=chunk,
                    metadata={
                        **doc.metadata,
                        "chunk_index": i,
                        "total_chunks_in_doc": len(chunks),
                        "chunking_strategy": self.strategy.value,
                        "chunk_size": len(chunk)
                    }
                ))
        print(f"[{__name__}] ✅ Chunks generados: {len(all_chunks)}")
        return all_chunks
    
    def get_chunking_statistics(self, chunks: List[Document]) -> Dict[str, Any]:
        """
        Calcula estadísticas sobre los chunks generados.
        
        TODO SEMANA 2:
        - Calcular tamaño promedio, mínimo y máximo de chunks
        - Contar chunks con overlap
        - Calcular total de caracteres procesados
        
        Args:
            chunks: Lista de chunks procesados
            
        Returns:
            Diccionario con estadísticas de chunking
        """
        # TODO SEMANA 2: Implementar estadísticas
        #return {
        #     "avg_chunk_size": 0,
        #     "min_chunk_size": 0,
        #     "max_chunk_size": 0,
        #     "chunks_with_overlap": 0,
        #     "total_characters_processed": 0
        # }
        sizes = [len(c.page_content) for c in chunks]
        return {
            "avg_chunk_size": sum(sizes) / len(sizes) if sizes else 0,
            "min_chunk_size": min(sizes) if sizes else 0,
            "max_chunk_size": max(sizes) if sizes else 0,
            "chunks_with_overlap": len(chunks) - 1,
            "total_characters_processed": sum(sizes)
        }
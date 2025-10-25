"""
Servicio de Generación para el Sistema RAG
==========================================

Este módulo implementa la funcionalidad de generar respuestas usando LLMs
basándose en el contexto recuperado del sistema RAG.

TAREAS SEMANA 2:
- Inicializar LLM (ChatGoogleGenerativeAI)
- Crear prompt template para RAG
- Implementar generación de respuestas con contexto recuperado
- Implementar evaluación con RAGAS

TAREAS SEMANA 3:
- Implementar query rewriting (reescritura de consultas)

TUTORIALES:
- RAG paso a paso, parte 3: recuperación y generación de respuestas
- Reescritura de consultas
"""

from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.schema import Document
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset
from langchain_core.output_parsers import StrOutputParser


class GenerationService:
    """
    Servicio para generar respuestas usando Gemini con contexto RAG.
    
    IMPLEMENTACIÓN REQUERIDA (SEMANA 2):
    - __init__: Inicializar LLM y prompt template
    - generate_response: Generar respuesta con contexto
    - evaluate_with_ragas: Evaluar sistema con métricas RAGAS
    
    IMPLEMENTACIÓN REQUERIDA (SEMANA 3):
    - rewrite_query: Reescribir consultas para mejorar recuperación
    """
    
    def __init__(
        self, 
        model: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_tokens: int = 1000
    ):
        """
        Inicializa el servicio de generación con Gemini.
        
        TODO SEMANA 2:
        - Inicializar self.llm con ChatGoogleGenerativeAI
        - Crear self.prompt con ChatPromptTemplate.from_template()
        - El prompt debe tener placeholders: {question} y {context}
        
        RECOMENDACIONES PARA EL PROMPT:
        - Instruir al modelo a responder solo con el contexto proporcionado
        - Indicar qué hacer si no tiene información suficiente
        - Mantener respuestas concisas
        
        Args:
            model: Nombre del modelo de Google AI
            temperature: Temperatura para generación (0-1)
            max_tokens: Número máximo de tokens en respuesta
        """
        # TODO SEMANA 2: Implementar inicialización
        #pass
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # LLM (Gemini vía LangChain)
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )

        # Prompt de RAG (conciso, grounded y con manejo de “no sé”)
        self.prompt = ChatPromptTemplate.from_template(
            """Eres un asistente que responde SOLO con la información del CONTEXTO.
        Si no hay suficiente información, responde: 'No tengo información suficiente en los documentos.'
        Pregunta: {question}

        CONTEXTO (fragmentos):
        {context}

        Responde de forma breve y clara."""
        )
        self.chain = self.prompt | self.llm | StrOutputParser()
    
    def generate_response(
        self, 
        question: str, 
        retrieved_docs: List[Document]
    ) -> Dict[str, Any]:
        """
        Genera una respuesta usando el contexto recuperado.
        
        TODO SEMANA 2:
        - Preparar contexto: concatenar retrieved_docs.page_content
        - Construir mensaje con self.prompt.invoke({question, context})
        - Generar respuesta con self.llm.invoke(messages)
        - Extraer archivos consultados de los metadatos
        - Retornar diccionario con:
          * "answer": texto de la respuesta
          * "sources": lista de archivos consultados
          * "context": documentos recuperados
        
        NOTA: Este método es llamado por ask.py después de recuperar documentos
    
        
        Args:
            question: Pregunta del usuario
            retrieved_docs: Documentos recuperados del vector store
            
        Returns:
            Dict con answer, sources y context
        """
        # TODO SEMANA 2: Implementar generación de respuesta
        #pass
        try:
            # Logs básicos de entrada
            print(f"[GEN] pregunta='{question}'")
            print(f"[GEN] docs_recuperados={len(retrieved_docs)}")

            # 1) Construir contexto simple (como en los notebooks)
            #    — si quieres, limita a 3–5 chunks para no alargar el prompt
            context = "\n\n".join(doc.page_content for doc in retrieved_docs[:3])
            print(f"[GEN] contexto_len={len(context)}")

            # 2) Construir mensajes del prompt y llamar al modelo
            messages = self.prompt.invoke({"question": question, "context": context})
            print("[GEN] prompt_listo → invocando LLM...")

            resp = self.llm.invoke(messages)  # AIMessage
            # Logs básicos de salida
            content = (getattr(resp, "content", None) or "").strip()
            meta = getattr(resp, "response_metadata", {}) or {}
            print(f"[GEN] resp_len={len(content)} | finish_reason={meta.get('finish_reason')} | usage={meta.get('usage_metadata')}")

            # 3) Fuentes consultadas
            sources = list({doc.metadata.get("source_file", "unknown") for doc in retrieved_docs})

            # 4) Retorno estándar para ask.py
            return {
                "answer": content if content else "No tengo información suficiente en los documentos.",
                "sources": sources,
                "context": retrieved_docs
            }

        except Exception as e:
            print(f"[GEN] error: {e}")
            return {
                "answer": f"Error generando respuesta: {str(e)}",
                "sources": [],
                "context": []
            }
    
    def evaluate_with_ragas(
        self, 
        dataset: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Evalúa el sistema RAG usando métricas RAGAS.
        
        TODO SEMANA 2:
        - Configurar LLM y embeddings para evaluación
        - Definir métricas: faithfulness, answer_relevancy, context_precision, context_recall
        - Convertir dataset a formato RAGAS (Dataset.from_dict)
        - Ejecutar evaluate() con dataset y métricas
        - Retornar resultados
        
        DATASET FORMAT:
        [
          {
            "question": "...",
            "answer": "...",
            "contexts": ["...", "..."],
            "ground_truth": "..."
          },
          ...
        ]
    
        
        Args:
            dataset: Lista de ejemplos con question, answer, contexts, ground_truth
            
        Returns:
            Resultados de la evaluación RAGAS
        """
        # TODO SEMANA 2: Implementar evaluación con RAGAS
        #pass
        """
        dataset = [
        {"question": "...", "answer": "...", "contexts": ["...", "..."], "ground_truth": "..."},
        ...
        ]
        """
        # Preparar Dataset de RAGAS
        ragas_ds = Dataset.from_dict({
            "question": [row["question"] for row in dataset],
            "answer": [row["answer"] for row in dataset],
            "contexts": [row.get("contexts", []) for row in dataset],
            "ground_truth": [row.get("ground_truth", "") for row in dataset],
        })

        # Config LLM/Embeddings (RAGAS usa el stack de LangChain)
        llm_for_eval = self.llm
        emb_for_eval = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

        # Ejecutar evaluación
        result = evaluate(
            ragas_ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=llm_for_eval,
            embeddings=emb_for_eval,
        )

        # Convertir a dict simple
        #return {m["name"]: m["score"] for m in result["results"]}
        scores = {}

        try:
            # Caso 1: versiones nuevas exponen .scores (dict)
            maybe_scores = getattr(result, "scores", None)
            if isinstance(maybe_scores, dict) and maybe_scores:
                scores = {str(k): float(v) for k, v in maybe_scores.items()}
            else:
                raise KeyError("no .scores")
        except Exception:
            try:
                # Caso 2: dict estilo {"results": [{"name": "...", "score": ...}, ...]}
                results = result.get("results", None) if isinstance(result, dict) else None
                if isinstance(results, list) and results:
                    scores = {str(m.get("name")): float(m.get("score")) for m in results if "name" in m and "score" in m}
                else:
                    raise KeyError("no ['results']")
            except Exception:
                try:
                    # Caso 3: objeto con .to_pandas() (formato ancho: una col por métrica)
                    df = result.to_pandas()
                    # Si ya viste estas columnas en logs, mapeamos directo
                    metric_columns = [
                        "faithfulness",
                        "answer_relevancy",
                        "context_precision",
                        "context_recall",
                    ]
                    present = [c for c in metric_columns if c in df.columns]
                    if present:
                        # promedio por métrica (promedia sobre las filas/ejemplos)
                        scores = {c: float(df[c].mean()) for c in present}
                    else:
                        # Log de columnas para depurar si cambia el esquema
                        print("[RAGAS] columnas df:", list(df.columns))
                        raise KeyError("df columns not recognized")
                except Exception as e:
                    scores = {"error": f"ragas result format not recognized: {e}"}
        import math

        def _safe_float(x: float, default: float = 0.0) -> float:
            try:
                f = float(x)
            except Exception:
                return default
            return f if math.isfinite(f) else default
        
        scores = {k: _safe_float(v) for k, v in scores.items()}

        return scores
    
    def rewrite_query(self, question: str) -> str:
        """
        Reescribe la consulta del usuario para mejorar la recuperación de documentos.
        
        TODO SEMANA 3:
        - Seleccionar una estrategia de query rewriting (ver tutorial)
        - Crear un prompt de sistema apropiado para la estrategia elegida
        - Usar el LLM para generar la consulta mejorada
        - Retornar consulta reescrita
        - Si falla, retornar question original (fallback)
        
        ESTRATEGIAS SUGERIDAS (escoger una o más):
        - Query Expansion: Expandir la consulta con términos relacionados
        - Query Decomposition: Dividir consultas complejas en subconsultas
        - Query Refinement: Reformular para mayor precisión
        - Multi-Query: Generar múltiples variaciones de la consulta
        
        NOTA: Este método es llamado por ask.py antes de recuperar documentos
        cuando el parámetro use_query_rewriting=True
        
        Args:
            question: Consulta original del usuario
            
        Returns:
            str: Consulta reescrita y mejorada
        """
        # TODO SEMANA 3: Implementar query rewriting
        #return question  # Por defecto retornar sin cambios
        """
        Estrategia: Query Refinement (reformula manteniendo intención) + expansión ligera.
        Devuelve una consulta MÁS específica, sin afirmaciones nuevas.
        """
        try:
            prompt = ChatPromptTemplate.from_template(
                "Reescribe la consulta para mejorar una búsqueda semántica en documentos.\n"
                "- Mantén intención y términos clave.\n"
                "- Puedes añadir sinónimos breves si ayudan a recuperar contexto.\n"
                "- Devuelve SOLO la consulta reescrita.\n\n"
                "CONSULTA: {q}"
            )

            msgs = prompt.invoke({"q": question})
            print(f"[REWRITE] prompt_invoke='{question}'")
            out = self.llm.invoke(msgs.to_messages())

            rewritten = (getattr(out, "content", "") or "").strip()
            print(f"[REWRITE] raw_output='{rewritten}'")

            # Normalizamos para comparar
            def _norm(s: str) -> str:
                return " ".join(s.lower().strip().split())

            # Si el LLM no cambió nada o vino vacío, aplicamos fallback
            if not rewritten or _norm(rewritten) == _norm(question):
                fallback = (
                    f"{question.rstrip('?').rstrip('.')}: "
                    "puntos clave, hallazgos principales, datos relevantes"
                )
                print(f"[REWRITE] fallback_used -> '{fallback}'")
                return fallback

            return rewritten

        except Exception as e:
            print(f"[REWRITE] error={e} -> return original")
            # Ante cualquier error, devolvemos la original (el pipeline sigue vivo)
            return question
# app/routes/evaluate.py (ejemplo)
from fastapi import APIRouter
from typing import List, Dict, Any
from app.services.generation_service import GenerationService
import httpx

router = APIRouter(prefix="/api/v1")

@router.post("/evaluate")
async def evaluate_endpoint(body: Dict[str, Any]):
    base_url = body.get("base_url", "http://localhost:8000")
    collection = body.get("collection", "test_collection")
    top_k = body.get("top_k", 5)
    use_reranking = body.get("use_reranking", True)
    use_rewriting = body.get("use_query_rewriting", True)
    questions: List[Dict[str, Any]] = body["questions"]

    async with httpx.AsyncClient(timeout=120.0) as client:
        dataset = []
        for item in questions:
            payload = {
                "question": item["question"],
                "collection": collection,
                "top_k": top_k,
                "use_reranking": use_reranking,
                "use_query_rewriting": use_rewriting,
            }
            r = await client.post(f"{base_url}/api/v1/ask", json=payload)
            r.raise_for_status()
            res = r.json()
            contexts = [d.get("content", "") for d in res.get("context_docs", [])]
            dataset.append({
                "question": item["question"],
                "answer": res.get("answer", ""),
                "contexts": contexts,
                "ground_truth": item.get("ground_truth", "")
            })

    gs = GenerationService()
    #scores = gs.evaluate_with_ragas(dataset)
    import asyncio
    scores = await asyncio.to_thread(gs.evaluate_with_ragas, dataset)
    return {"scores": scores, "samples": len(dataset)}
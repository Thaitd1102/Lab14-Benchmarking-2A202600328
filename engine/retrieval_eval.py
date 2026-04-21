import json
import asyncio
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
import logging
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError:
    print("⚠️ Warning: sentence-transformers or faiss not installed. Run: pip install -r requirements.txt")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MockKnowledgeBase:
    """Tạo Mock Knowledge Base từ golden_set expected_answers."""
    
    def __init__(self):
        self.documents = {}  # doc_id → content
        self.doc_ids = []
    
    def create_from_golden_set(self, golden_set_path: str = "data/golden_set.jsonl") -> None:
        """
        Tạo mock documents từ golden_set.
        Mỗi doc_id → expected_answer content
        """
        logger.info(f"Creating mock knowledge base from {golden_set_path}...")
        
        with open(golden_set_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                case = json.loads(line)
                # Tạo docs từ ground_truth_doc_ids
                for doc_id in case.get("ground_truth_doc_ids", []):
                    if doc_id not in self.documents:
                        # Content = category + question + expected answer
                        content = f"{case['category'].upper()} | {case['query']} | {case['expected_answer']}"
                        self.documents[doc_id] = content
                        self.doc_ids.append(doc_id)
        
        logger.info(f"✅ Created {len(self.documents)} documents in knowledge base")
        return self
    
    def get_all_contents(self) -> List[str]:
        """Return list of document contents in order of doc_ids."""
        return [self.documents[doc_id] for doc_id in self.doc_ids]


class VectorDBRetriever:
    """Real Vector DB retriever dùng Sentence-Transformers + FAISS."""
    
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-MiniLM-L6-v2"):
        """
        model_name: Sentence-Transformers model
        MiniLM là lightweight, good for demo
        Alternatives: all-MiniLM-L6-v2, all-mpnet-base-v2 (slower nhưng accurate hơn)
        """
        logger.info(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.doc_ids = []
        logger.info(f"✅ Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def build_index(self, knowledge_base: MockKnowledgeBase) -> None:
        """Build FAISS index từ knowledge base."""
        logger.info("Building FAISS vector index...")
        
        self.doc_ids = knowledge_base.doc_ids
        contents = knowledge_base.get_all_contents()
        
        # Embed all documents
        logger.info(f"Embedding {len(contents)} documents...")
        embeddings = self.model.encode(contents, convert_to_numpy=True, show_progress_bar=True)
        
        # Create FAISS index
        embeddings = np.asarray(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatL2(self.embedding_dim)  # L2 distance
        self.index.add(embeddings)
        
        logger.info(f"✅ FAISS index built with {len(contents)} vectors")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """
        Retrieve top_k documents for a query.
        
        Args:
            query: Query string
            top_k: Number of documents to retrieve
        
        Returns:
            List of doc_ids (in ranking order)
        """
        # Embed query
        query_embedding = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Map indices back to doc_ids
        retrieved_doc_ids = [self.doc_ids[idx] for idx in indices[0] if idx < len(self.doc_ids)]
        return retrieved_doc_ids


class RetrievalEvaluator:
    """Evaluate Retrieval stage: Hit Rate, MRR, NDCG."""
    
    def __init__(self, retriever: VectorDBRetriever = None):
        self.retriever = retriever
        self.results = []
    
    def calculate_hit_rate(self, expected_ids: List[str], retrieved_ids: List[str], top_k: int = 5) -> bool:
        """
        Hit Rate: Có ít nhất 1 expected_id nằm trong top_k retrieved_ids không?
        """
        if not expected_ids:  # Edge case: out-of-context query
            return True  # Pass (expect no retrieval)
        
        top_retrieved = set(retrieved_ids[:top_k])
        expected_set = set(expected_ids)
        return len(top_retrieved & expected_set) > 0
    
    def calculate_mrr(self, expected_ids: List[str], retrieved_ids: List[str]) -> float:
        """Mean Reciprocal Rank: 1 / (position of first correct doc)"""
        if not expected_ids:
            return 1.0  # Perfect score for out-of-context
        
        expected_set = set(expected_ids)
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in expected_set:
                return 1.0 / (i + 1)
        return 0.0
    
    def calculate_ndcg(self, expected_ids: List[str], retrieved_ids: List[str], k: int = 5) -> float:
        """NDCG@k: Normalized Discounted Cumulative Gain"""
        if not expected_ids:
            return 1.0
        
        # Calculate DCG
        expected_set = set(expected_ids)
        dcg = 0.0
        for i in range(min(k, len(retrieved_ids))):
            relevance = 1.0 if retrieved_ids[i] in expected_set else 0.0
            dcg += relevance / np.log2(i + 2)
        
        # Calculate IDCG (ideal case)
        idcg = 0.0
        for i in range(min(len(expected_ids), k)):
            idcg += 1.0 / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    async def evaluate_batch(self, golden_set_path: str = "data/golden_set.jsonl", 
                           top_k: int = 5) -> Dict:
        """Evaluate retrieval for entire dataset."""
        logger.info(f"Evaluating retrieval on {golden_set_path} (top_k={top_k})...")
        
        results = []
        hit_rates = []
        mrrs = []
        ndcgs = []
        
        by_difficulty = {}
        by_type = {}
        
        with open(golden_set_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                case = json.loads(line)
                query = case["query"]
                expected_ids = case.get("ground_truth_doc_ids", [])
                
                # Retrieve documents
                retrieved_ids = self.retriever.retrieve(query, top_k=top_k) if self.retriever else []
                
                # Calculate metrics
                hit = self.calculate_hit_rate(expected_ids, retrieved_ids, top_k)
                mrr = self.calculate_mrr(expected_ids, retrieved_ids)
                ndcg = self.calculate_ndcg(expected_ids, retrieved_ids, k=top_k)
                
                hit_rates.append(1.0 if hit else 0.0)
                mrrs.append(mrr)
                ndcgs.append(ndcg)
                
                # Track by difficulty & type
                difficulty = case.get("difficulty", "unknown")
                case_type = case.get("type", "unknown")
                
                if difficulty not in by_difficulty:
                    by_difficulty[difficulty] = {"hit_rates": [], "mrrs": [], "ndcgs": []}
                by_difficulty[difficulty]["hit_rates"].append(1.0 if hit else 0.0)
                by_difficulty[difficulty]["mrrs"].append(mrr)
                by_difficulty[difficulty]["ndcgs"].append(ndcg)
                
                if case_type not in by_type:
                    by_type[case_type] = {"hit_rates": [], "mrrs": [], "ndcgs": []}
                by_type[case_type]["hit_rates"].append(1.0 if hit else 0.0)
                by_type[case_type]["mrrs"].append(mrr)
                by_type[case_type]["ndcgs"].append(ndcg)
                
                results.append({
                    "case_id": case["id"],
                    "query": query[:100],
                    "expected_doc_ids": expected_ids,
                    "retrieved_doc_ids": retrieved_ids,
                    "hit": hit,
                    "mrr": mrr,
                    "ndcg": ndcg,
                    "difficulty": difficulty,
                    "type": case_type
                })
        
        # Aggregate metrics
        aggregated = {
            "overall": {
                "hit_rate": np.mean(hit_rates),
                "mrr": np.mean(mrrs),
                "ndcg": np.mean(ndcgs),
                "total_cases": len(results)
            },
            "by_difficulty": {
                diff: {
                    "hit_rate": np.mean(v["hit_rates"]),
                    "mrr": np.mean(v["mrrs"]),
                    "ndcg": np.mean(v["ndcgs"]),
                    "count": len(v["hit_rates"])
                }
                for diff, v in by_difficulty.items()
            },
            "by_type": {
                typ: {
                    "hit_rate": np.mean(v["hit_rates"]),
                    "mrr": np.mean(v["mrrs"]),
                    "ndcg": np.mean(v["ndcgs"]),
                    "count": len(v["hit_rates"])
                }
                for typ, v in by_type.items()
            },
            "details": results
        }
        
        self.results = results
        logger.info(f"\n✅ Retrieval Evaluation Complete!")
        logger.info(f"   Hit Rate: {aggregated['overall']['hit_rate']:.2%}")
        logger.info(f"   MRR: {aggregated['overall']['mrr']:.3f}")
        logger.info(f"   NDCG@{top_k}: {aggregated['overall']['ndcg']:.3f}")
        
        return aggregated


async def main():
    """End-to-end retrieval evaluation."""
    
    # Step 1: Load golden set & create knowledge base
    kb = MockKnowledgeBase()
    kb.create_from_golden_set()
    
    # Step 2: Initialize retriever & build index
    retriever = VectorDBRetriever(model_name="sentence-transformers/paraphrase-MiniLM-L6-v2")
    retriever.build_index(kb)
    
    # Step 3: Evaluate
    evaluator = RetrievalEvaluator(retriever)
    eval_results = await evaluator.evaluate_batch(top_k=5)
    
    # Step 4: Save results
    output_path = "reports/retrieval_eval_results.json"
    Path("reports").mkdir(exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False, default=float)
    logger.info(f"✅ Saved to {output_path}")
    
    # Step 5: Print summary
    print("\n" + "="*60)
    print("🔍 RETRIEVAL EVALUATION RESULTS")
    print("="*60)
    print(f"\nOverall Metrics:")
    print(f"  Hit Rate: {eval_results['overall']['hit_rate']:.2%}")
    print(f"  MRR:      {eval_results['overall']['mrr']:.3f}")
    print(f"  NDCG@5:   {eval_results['overall']['ndcg']:.3f}")
    
    print(f"\nBy Difficulty:")
    for diff, metrics in eval_results['by_difficulty'].items():
        print(f"  {diff.upper():8} | HR: {metrics['hit_rate']:.2%} | MRR: {metrics['mrr']:.3f} | NDCG: {metrics['ndcg']:.3f} (n={metrics['count']})")
    
    print(f"\nBy Type:")
    for typ, metrics in eval_results['by_type'].items():
        print(f"  {typ.upper():20} | HR: {metrics['hit_rate']:.2%} | MRR: {metrics['mrr']:.3f} | NDCG: {metrics['ndcg']:.3f} (n={metrics['count']})")


if __name__ == "__main__":
    asyncio.run(main())


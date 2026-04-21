"""
Quick test version without heavy dependencies.
Dùng simple string matching để test retrieval evaluation logic.
"""
import json
from pathlib import Path
from typing import List, Dict

class SimpleRetriever:
    """Simple string similarity retriever (không cần embeddings)."""
    
    def __init__(self, documents: Dict[str, str]):
        self.documents = documents
    
    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """Simple BM25-like scoring based on word overlap."""
        query_words = set(query.lower().split())
        scores = {}
        
        for doc_id, content in self.documents.items():
            doc_words = set(content.lower().split())
            overlap = len(query_words & doc_words)
            scores[doc_id] = overlap
        
        # Sort by score descending
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, score in ranked[:top_k]]


def compute_hit_rate(expected_ids: List[str], retrieved_ids: List[str], top_k: int = 5) -> bool:
    if not expected_ids:
        return True
    return any(doc in retrieved_ids[:top_k] for doc in expected_ids)


def compute_mrr(expected_ids: List[str], retrieved_ids: List[str]) -> float:
    if not expected_ids:
        return 1.0
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in expected_ids:
            return 1.0 / (i + 1)
    return 0.0


def main():
    print("🔍 RETRIEVAL EVALUATION (Quick Test)")
    print("="*60)
    
    # Load golden set
    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f]
    
    # Create mock KB
    kb = {}
    for case in cases:
        for doc_id in case.get("ground_truth_doc_ids", []):
            if doc_id not in kb:
                kb[doc_id] = case["expected_answer"]
    
    print(f"✅ Loaded {len(cases)} cases")
    print(f"✅ Created KB with {len(kb)} documents\n")
    
    # Initialize retriever
    retriever = SimpleRetriever(kb)
    
    # Evaluate
    hit_rates = []
    mrrs = []
    by_difficulty = {}
    by_type = {}
    
    for case in cases:
        query = case["query"]
        expected_ids = case.get("ground_truth_doc_ids", [])
        difficulty = case.get("difficulty", "unknown")
        case_type = case.get("type", "unknown")
        
        # Retrieve
        retrieved_ids = retriever.retrieve(query, top_k=5)
        
        # Metrics
        hit = compute_hit_rate(expected_ids, retrieved_ids)
        mrr = compute_mrr(expected_ids, retrieved_ids)
        
        hit_rates.append(1.0 if hit else 0.0)
        mrrs.append(mrr)
        
        # Track by difficulty
        if difficulty not in by_difficulty:
            by_difficulty[difficulty] = {"hits": [], "mrrs": []}
        by_difficulty[difficulty]["hits"].append(1.0 if hit else 0.0)
        by_difficulty[difficulty]["mrrs"].append(mrr)
        
        # Track by type
        if case_type not in by_type:
            by_type[case_type] = {"hits": [], "mrrs": []}
        by_type[case_type]["hits"].append(1.0 if hit else 0.0)
        by_type[case_type]["mrrs"].append(mrr)
    
    # Aggregate results
    print("📊 RESULTS\n")
    print(f"Overall Metrics:")
    print(f"  Hit Rate: {sum(hit_rates)/len(hit_rates):.2%}")
    print(f"  MRR:      {sum(mrrs)/len(mrrs):.3f}")
    
    print(f"\nBy Difficulty:")
    for diff in ["easy", "medium", "hard"]:
        if diff in by_difficulty:
            hits = by_difficulty[diff]["hits"]
            mrrs_val = by_difficulty[diff]["mrrs"]
            print(f"  {diff.upper():8} | HR: {sum(hits)/len(hits):.2%} | MRR: {sum(mrrs_val)/len(mrrs_val):.3f} (n={len(hits)})")
    
    print(f"\nBy Type:")
    for typ in ["normal", "adversarial", "edge_case", "multi_turn", "technical_constraint"]:
        if typ in by_type:
            hits = by_type[typ]["hits"]
            mrrs_val = by_type[typ]["mrrs"]
            print(f"  {typ.upper():20} | HR: {sum(hits)/len(hits):.2%} | MRR: {sum(mrrs_val)/len(mrrs_val):.3f} (n={len(hits)})")
    
    # Save report
    Path("reports").mkdir(exist_ok=True)
    report = {
        "overall": {
            "hit_rate": sum(hit_rates)/len(hit_rates),
            "mrr": sum(mrrs)/len(mrrs),
            "total_cases": len(cases)
        },
        "by_difficulty": {
            diff: {
                "hit_rate": sum(v["hits"])/len(v["hits"]),
                "mrr": sum(v["mrrs"])/len(v["mrrs"]),
                "count": len(v["hits"])
            }
            for diff, v in by_difficulty.items()
        },
        "by_type": {
            typ: {
                "hit_rate": sum(v["hits"])/len(v["hits"]),
                "mrr": sum(v["mrrs"])/len(v["mrrs"]),
                "count": len(v["hits"])
            }
            for typ, v in by_type.items()
        }
    }
    
    with open("reports/retrieval_eval_results.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\n✅ Saved to reports/retrieval_eval_results.json")


if __name__ == "__main__":
    main()

"""
Mock Multi-Judge Test (no API calls)
Verify logic works before integrating real Google API.
"""
import json
import asyncio
import numpy as np
from pathlib import Path
from dataclasses import dataclass


@dataclass
class JudgeScore:
    judge_name: str
    score: float
    reasoning: str
    criteria: dict  # Breakdown: accuracy, completeness, clarity


class MockGeminiJudge:
    """Mock judge that simulates Gemini responses."""
    
    def __init__(self, model_name: str, score_bias: float = 0.0):
        self.model_name = model_name
        self.score_bias = score_bias  # -1 to +1 bias
    
    async def evaluate(self, query: str, agent_answer: str, expected_answer: str = "") -> JudgeScore:
        """Mock evaluation."""
        # Simple heuristic: similarity between agent and expected
        similarity = len(set(agent_answer.split()) & set(expected_answer.split())) / max(
            len(set(agent_answer.split()) | set(expected_answer.split())), 1
        )
        
        # Base score from similarity
        base_score = similarity * 10
        
        # Add some model-specific bias
        biased_score = base_score + (self.score_bias * 2)
        score = max(0, min(10, biased_score))
        
        return JudgeScore(
            judge_name=self.model_name,
            score=round(score, 1),
            reasoning=f"Similarity-based: {similarity:.2%}",
            criteria={
                "accuracy": score * 0.3,
                "completeness": score * 0.3,
                "clarity": score * 0.2,
                "helpfulness": score * 0.2
            }
        )


class MockMultiJudgeConsensus:
    """Mock consensus engine."""
    
    def __init__(self, judges):
        self.judges = judges
    
    def calculate_agreement(self, scores):
        if len(scores) < 2:
            return 1.0
        std = np.std(scores)
        return max(0.0, 1.0 - (std / 5.0))
    
    async def evaluate(self, query, agent_answer, expected_answer=""):
        """Run mock judges."""
        results = await asyncio.gather(*[
            j.evaluate(query, agent_answer, expected_answer)
            for j in self.judges
        ])
        
        scores = [r["score"] for r in results]
        agreement = self.calculate_agreement(scores)
        final_score = np.median(scores)
        
        return {
            "final_score": round(final_score, 1),
            "agreement": round(agreement, 2),
            "kappa": round(agreement, 2),
            "individual_scores": {r["judge_name"]: r["score"] for r in results},
            "reasoning": " | ".join([r["reasoning"] for r in results]),
            "criteria_breakdown": {
                "accuracy": np.mean([r["criteria"]["accuracy"] for r in results]),
                "completeness": np.mean([r["criteria"]["completeness"] for r in results]),
                "clarity": np.mean([r["criteria"]["clarity"] for r in results]),
                "helpfulness": np.mean([r["criteria"]["helpfulness"] for r in results])
            },
            "conflict_note": "Mock evaluation (no API)"
        }


async def main():
    print("🧪 Testing Multi-Judge Consensus Engine (Mock)")
    print("="*60)
    
    # Create mock judges
    judges = [
        MockGeminiJudge("gemini-2.0-flash", score_bias=0.0),
        MockGeminiJudge("gemini-1.5-pro", score_bias=0.2)  # Slightly higher scores
    ]
    
    consensus = MockMultiJudgeConsensus(judges)
    
    # Load golden set
    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f][:5]  # First 5 for quick test
    
    print(f"✅ Loaded {len(cases)} cases\n")
    
    results = []
    for case in cases:
        query = case["query"]
        expected = case["expected_answer"]
        agent_answer = expected[:100] + "..."  # Simulated agent response
        
        judge_result = await consensus.evaluate(query, agent_answer, expected)
        
        result = {
            "case_id": case["id"],
            "query": query[:50],
            "final_score": judge_result["final_score"],
            "agreement": judge_result["agreement"],
            "individual_scores": judge_result["individual_scores"],
            "status": "pass" if judge_result["final_score"] >= 6 else "fail"
        }
        results.append(result)
        
        print(f"Case {case['id']}:")
        print(f"  Query: {query[:60]}...")
        print(f"  Final Score: {judge_result['final_score']}/10")
        print(f"  Agreement: {judge_result['agreement']:.2f}")
        print(f"  Individual: {judge_result['individual_scores']}")
        print()
    
    # Save results
    Path("reports").mkdir(exist_ok=True)
    with open("reports/judge_results_mock.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Saved {len(results)} results to reports/judge_results_mock.json")
    
    # Summary
    scores = [r["final_score"] for r in results]
    print(f"\n📊 Summary:")
    print(f"  Avg Score: {np.mean(scores):.1f}/10")
    print(f"  Pass Rate: {sum(1 for s in scores if s >= 6)/len(scores):.0%}")


if __name__ == "__main__":
    asyncio.run(main())

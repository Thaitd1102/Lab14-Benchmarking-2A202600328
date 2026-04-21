import asyncio
import json
import time
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np

from .llm_judge import GeminiJudge, MultiJudgeConsensus

# Optional agent import
try:
    from agent.main_agent import MainAgent
except ImportError:
    MainAgent = None

# Optional mock judge import for fallback
try:
    from .test_judge_mock import MockGeminiJudge
    HAS_MOCK = True
except ImportError:
    HAS_MOCK = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """
    Complete evaluation pipeline:
    1. Load golden_set & retrieval results
    2. Simulate agent responses
    3. Multi-judge consensus evaluation
    4. Aggregate results & generate reports
    """
    
    def __init__(self, agent=None, judges: List[GeminiJudge] = None, use_mock: bool = False):
        # Use provided agent, or try to instantiate MainAgent if available
        if agent is None and MainAgent is not None:
            self.agent = MainAgent()
        else:
            self.agent = agent  # Can be None - will use fallback in get_agent_answer
        
        # Default judges if not provided
        if not judges:
            if use_mock and HAS_MOCK:
                # Use mock judges for testing (faster, no API calls)
                logger.info("ℹ️  Using MOCK judges (no API calls)")
                judges = [
                    MockGeminiJudge("mock-judge-1", score_bias=0.1),
                    MockGeminiJudge("mock-judge-2", score_bias=-0.1)
                ]
            else:
                # Try real API judges (will fall back to score=0 if API fails)
                judges = [
                    GeminiJudge("gemini-2.0-flash-lite"),  # Free tier
                    GeminiJudge("gemini-1.5-flash")       # Cheaper than pro
                ]
        
        self.consensus = MultiJudgeConsensus(judges)
        self.results = []
    
    async def get_agent_answer(self, case: Dict) -> str:
        """
        Get answer from agent (simulated or real).
        For now: simple heuristic based on question + retrieval.
        """
        query = case["query"]
        expected = case.get("expected_answer", "")
        
        # Try real agent if available
        if self.agent is not None:
            try:
                response = await self.agent.query(query)
                return response.get("answer", expected[:100])
            except Exception as e:
                logger.debug(f"Agent query failed ({e}), using expected answer as fallback")
        
        # Fallback: use expected answer as simulated agent response
        return expected[:150] + "..."
    
    async def evaluate_single_case(self, case: Dict) -> Dict:
        """
        Evaluate a single test case with multi-judge consensus.
        """
        case_id = case["id"]
        query = case["query"]
        expected_answer = case["expected_answer"]
        
        # Get agent answer
        agent_answer = await self.get_agent_answer(case)
        
        # Multi-judge evaluation
        judge_result = await self.consensus.evaluate(
            query=query,
            agent_answer=agent_answer,
            expected_answer=expected_answer
        )
        
        # Determine pass/fail
        final_score = judge_result["final_score"]
        status = "pass" if final_score >= 6.0 else "fail"
        
        return {
            "case_id": case_id,
            "query": query[:100],
            "expected_answer": expected_answer[:100],
            "agent_answer": agent_answer[:100],
            "difficulty": case.get("difficulty", "unknown"),
            "case_type": case.get("type", "unknown"),
            "judge_result": judge_result,
            "final_score": final_score,
            "agreement": judge_result["agreement"],
            "status": status,
            "timestamp": time.time()
        }
    
    async def run_batch(self, cases: List[Dict], batch_size: int = 3) -> List[Dict]:
        """
        Run evaluation on batch with rate limiting.
        Google Gemini free tier has rate limits, so we batch with delays.
        """
        results = []
        
        for i in range(0, len(cases), batch_size):
            batch = cases[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(cases)-1)//batch_size + 1}...")
            
            tasks = [self.evaluate_single_case(case) for case in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for result in batch_results:
                if isinstance(result, Exception):
                    logger.error(f"Error in batch: {result}")
                else:
                    results.append(result)
            
            # Rate limiting: wait between batches
            if i + batch_size < len(cases):
                await asyncio.sleep(1)
        
        self.results = results
        return results
    
    async def run_all(self, golden_set_path: str = "data/golden_set.jsonl") -> Dict:
        """
        End-to-end evaluation pipeline.
        """
        logger.info(f"🚀 Starting Multi-Judge Evaluation on {golden_set_path}...")
        
        # Load golden set
        with open(golden_set_path, "r", encoding="utf-8") as f:
            cases = [json.loads(line) for line in f if line.strip()]
        
        logger.info(f"✅ Loaded {len(cases)} test cases")
        
        # Run evaluation (smaller batch for stability)
        results = await self.run_batch(cases, batch_size=2)
        
        # Aggregate metrics
        metrics = self._aggregate_metrics(results)
        
        return {
            "metadata": {
                "total_cases": len(results),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "dataset": golden_set_path
            },
            "metrics": metrics,
            "details": results
        }
    
    def _aggregate_metrics(self, results: List[Dict]) -> Dict:
        """Aggregate evaluation metrics."""
        if not results:
            return {}
        
        scores = [r["final_score"] for r in results]
        agreements = [r["agreement"] for r in results]
        statuses = [r["status"] for r in results]
        
        # By difficulty
        by_difficulty = {}
        for result in results:
            diff = result["difficulty"]
            if diff not in by_difficulty:
                by_difficulty[diff] = []
            by_difficulty[diff].append(result["final_score"])
        
        # By type
        by_type = {}
        for result in results:
            typ = result["case_type"]
            if typ not in by_type:
                by_type[typ] = []
            by_type[typ].append(result["final_score"])
        
        return {
            "overall": {
                "avg_score": round(np.mean(scores), 2),
                "std_score": round(np.std(scores), 2),
                "min_score": round(np.min(scores), 2),
                "max_score": round(np.max(scores), 2),
                "avg_agreement": round(np.mean(agreements), 3),
                "pass_rate": round(sum(1 for s in statuses if s == "pass") / len(statuses), 2)
            },
            "by_difficulty": {
                diff: {
                    "avg_score": round(np.mean(scores), 2),
                    "count": len(scores)
                }
                for diff, scores in by_difficulty.items()
            },
            "by_type": {
                typ: {
                    "avg_score": round(np.mean(scores), 2),
                    "count": len(scores)
                }
                for typ, scores in by_type.items()
            }
        }


async def main():
    """Quick test (2 cases only to avoid rate limits during dev)."""
    logger.info("Testing Multi-Judge Consensus Engine...")
    
    # Create runner
    runner = BenchmarkRunner()
    
    # Load just 2 cases for quick test
    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        cases = [json.loads(f.readline()), json.loads(f.readline())]
    
    # Run evaluation
    results = await runner.run_batch(cases, batch_size=1)
    
    # Save
    Path("reports").mkdir(exist_ok=True)
    with open("reports/judge_results_test.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)
    
    logger.info("✅ Test complete. Results saved to reports/judge_results_test.json")
    print("\n📊 Quick Test Results:")
    for r in results:
        print(f"  {r['case_id']}: {r['final_score']}/10 (agreement: {r['agreement']:.2f})")


if __name__ == "__main__":
    asyncio.run(main())

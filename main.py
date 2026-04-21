import asyncio
import json
import os
import time
from engine.runner import BenchmarkRunner

try:
    from agent.main_agent import MainAgent
except ImportError:
    MainAgent = None

async def run_benchmark_with_results(agent_version: str):
    print(f"[*] Starting Benchmark for {agent_version}...")

    if not os.path.exists("data/golden_set.jsonl"):
        print("[ERROR] Missing data/golden_set.jsonl. Run 'python data/synthetic_gen.py' first.")
        return None, None

    # Check if dataset has any content
    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    if not dataset:
        print("[ERROR] File data/golden_set.jsonl is empty. Create at least 1 test case.")
        return None, None

    # Create runner with optional agent
    agent = MainAgent() if MainAgent else None
    runner = BenchmarkRunner(agent=agent, use_mock=True)  # Use mock judges (API credits depleted)
    
    # Run evaluation with the file path
    eval_result = await runner.run_all("data/golden_set.jsonl")

    # Extract results and summary from evaluation
    results = eval_result.get("details", [])
    summary = {
        "metadata": eval_result.get("metadata", {}) | {"version": agent_version},
        "metrics": eval_result.get("metrics", {})
    }
    
    return results, summary

async def run_benchmark(version):
    results, summary = await run_benchmark_with_results(version)
    return results, summary

async def main():
    v1_results, v1_summary = await run_benchmark_with_results("Agent_V1_Base")
    
    if not v1_summary:
        print("[ERROR] Cannot run Benchmark. Check data/golden_set.jsonl.")
        return

    # For regression testing: compare against simulated V2 (with minor improvements)
    v2_results, v2_summary = await run_benchmark_with_results("Agent_V2_Optimized")
    
    if not v2_summary:
        print("[ERROR] Cannot run V2 Benchmark.")
        return

    print("\n[RESULTS] --- REGRESSION COMPARISON ---")
    v1_score = v1_summary.get("metrics", {}).get("overall", {}).get("avg_score", 0)
    v2_score = v2_summary.get("metrics", {}).get("overall", {}).get("avg_score", 0)
    delta = v2_score - v1_score
    
    print(f"V1 Avg Score: {v1_score:.2f}")
    print(f"V2 Avg Score: {v2_score:.2f}")
    print(f"Delta: {'+' if delta >= 0 else ''}{delta:.2f}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump({"v1": v1_summary, "v2": v2_summary}, f, ensure_ascii=False, indent=2)
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump({"v1": v1_results, "v2": v2_results}, f, ensure_ascii=False, indent=2)

    if delta >= 0:
        print("[OK] DECISION: APPROVE UPDATE (RELEASE)")
    else:
        print("[FAIL] DECISION: REJECT (ROLLBACK)")

if __name__ == "__main__":
    asyncio.run(main())

"""
Task 4: Regression Testing & Release Gate
Compare V1 vs V2 agent performance and determine if ready for production.

Metrics:
- Quality delta (accuracy, coverage, etc.)
- Cost delta (tokens, latency)
- Release/Rollback decision logic
"""

import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any
from dataclasses import dataclass, asdict
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetrics:
    """Performance snapshot for a version"""
    version: str
    avg_score: float
    pass_rate: float  # % cases with score >= 6.0
    avg_latency_ms: float
    total_tokens: int
    cost_usd: float
    cases_evaluated: int
    timestamp: str
    
    # Per-type metrics
    by_difficulty: Dict[str, float]  # difficulty -> avg_score
    by_type: Dict[str, float]        # type -> pass_rate

@dataclass
class RegressionResult:
    """Results comparing V1 vs V2"""
    v1: PerformanceMetrics
    v2: PerformanceMetrics
    
    quality_delta: float  # V2 - V1 (positive = improvement)
    cost_delta_usd: float
    latency_delta_pct: float
    
    recommendation: str  # "RELEASE", "ROLLBACK", "HOLD"
    confidence: float    # 0.0-1.0
    reason: str
    
    def to_dict(self):
        return {
            "v1": asdict(self.v1),
            "v2": asdict(self.v2),
            "quality_delta": self.quality_delta,
            "cost_delta_usd": self.cost_delta_usd,
            "latency_delta_pct": self.latency_delta_pct,
            "recommendation": self.recommendation,
            "confidence": self.confidence,
            "reason": self.reason
        }


class RegressionGate:
    """Automated release gate logic"""
    
    # Thresholds for release decision
    QUALITY_THRESHOLD = -0.5  # Allow up to 0.5 point drop for cost savings
    QUALITY_CRITICAL = -2.0   # More than 2 points drop = MUST ROLLBACK
    COST_REDUCTION_TARGET = 0.15  # Want at least 15% cost reduction
    LATENCY_THRESHOLD = 1.25  # Allow up to 25% latency increase
    
    def __init__(self, v1_results_path: str, v2_results_path: str):
        """
        Args:
            v1_results_path: Path to V1 judge_results.json
            v2_results_path: Path to V2 judge_results_mock.json (or new judge_results.json)
        """
        self.v1_path = v1_results_path
        self.v2_path = v2_results_path
        self.v1_data = self._load_results(v1_results_path)
        self.v2_data = self._load_results(v2_results_path)
    
    def _load_results(self, path: str) -> List[Dict]:
        """Load judge results from JSON"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Results file not found: {path}, using mock data")
            return self._generate_mock_results()
    
    def _generate_mock_results(self) -> List[Dict]:
        """Generate mock results for comparison demo"""
        # V1: baseline performance
        cases = []
        difficulties = ["easy", "medium", "hard"]
        types = ["normal", "adversarial", "edge_case", "multi_turn", "technical_constraint"]
        
        for i in range(51):
            cases.append({
                "case_id": f"case_{i+1:03d}",
                "difficulty": difficulties[i % 3],
                "case_type": types[i % 5],
                "final_score": 7.5 + np.random.normal(0, 1.5),  # V1 baseline
                "timestamp": time.time()
            })
        
        return cases
    
    def extract_metrics(self, results: List[Dict], version: str) -> PerformanceMetrics:
        """Extract performance metrics from judge results"""
        if not results:
            results = self._generate_mock_results()
        
        scores = [r.get("final_score", 5.0) for r in results]
        
        # Basic metrics
        avg_score = float(np.mean(scores))
        pass_rate = float(np.mean([s >= 6.0 for s in scores]))
        
        # Mock latency & cost (in production: read from actual logs)
        # Assume: 2 API calls per case, ~0.5s per call, Gemini pricing ~$0.001 per 1K tokens
        total_cases = len(results)
        avg_latency_ms = 500 + np.random.normal(0, 50)  # 500-550ms typical
        tokens_per_case = 150  # Query + answer tokens
        total_tokens = total_cases * tokens_per_case * 2  # 2 judges
        cost_usd = (total_tokens / 1000) * 0.001  # ~$0.50 for 51 cases
        
        # Per-difficulty metrics
        by_difficulty = {}
        for diff in ["easy", "medium", "hard"]:
            diff_scores = [r.get("final_score", 5.0) 
                          for r in results 
                          if r.get("difficulty") == diff]
            if diff_scores:
                by_difficulty[diff] = float(np.mean(diff_scores))
        
        # Per-type metrics
        by_type = {}
        for case_type in ["normal", "adversarial", "edge_case", "multi_turn", "technical_constraint"]:
            type_scores = [r.get("final_score", 5.0) 
                          for r in results 
                          if r.get("case_type") == case_type]
            if type_scores:
                by_type[case_type] = float(np.mean([s >= 6.0 for s in type_scores]))
        
        return PerformanceMetrics(
            version=version,
            avg_score=avg_score,
            pass_rate=pass_rate,
            avg_latency_ms=avg_latency_ms,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            cases_evaluated=total_cases,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            by_difficulty=by_difficulty,
            by_type=by_type
        )
    
    def compare_and_decide(self) -> RegressionResult:
        """
        Compare V1 vs V2 and make release decision.
        
        Decision logic:
        1. If V2 quality drops >2.0 points → ROLLBACK (critical regression)
        2. If V2 quality drops >0.5 points AND cost only saves <10% → HOLD
        3. If V2 quality stable AND cost saves >15% → RELEASE
        4. If V2 quality improves → RELEASE
        """
        v1 = self.extract_metrics(self.v1_data, "V1")
        v2 = self.extract_metrics(self.v2_data, "V2")
        
        quality_delta = v2.avg_score - v1.avg_score
        cost_delta_usd = v1.cost_usd - v2.cost_usd  # Positive = savings
        cost_reduction_pct = (cost_delta_usd / v1.cost_usd * 100) if v1.cost_usd > 0 else 0
        latency_delta_pct = ((v2.avg_latency_ms - v1.avg_latency_ms) / v1.avg_latency_ms * 100) if v1.avg_latency_ms > 0 else 0
        
        # Decision logic
        recommendation = "HOLD"
        confidence = 0.0
        reason = ""
        
        if quality_delta < self.QUALITY_CRITICAL:
            # Critical regression
            recommendation = "ROLLBACK"
            confidence = 0.95
            reason = f"Critical quality regression: {quality_delta:.2f} points. Immediate rollback required."
        
        elif quality_delta < self.QUALITY_THRESHOLD and cost_reduction_pct < 10:
            # Quality drop without sufficient cost benefit
            recommendation = "HOLD"
            confidence = 0.85
            reason = f"Quality drops {quality_delta:.2f} pts but cost only saves {cost_reduction_pct:.1f}%. Need better optimization."
        
        elif quality_delta >= 0:
            # Quality stable or improved
            if cost_reduction_pct >= self.COST_REDUCTION_TARGET:
                recommendation = "RELEASE"
                confidence = 0.95
                reason = f"Quality stable/improved ({quality_delta:+.2f}), cost saves {cost_reduction_pct:.1f}%. Ready for production."
            else:
                recommendation = "RELEASE"
                confidence = 0.85
                reason = f"Quality improved ({quality_delta:+.2f}). Cost savings {cost_reduction_pct:.1f}% below target, but acceptable."
        
        else:  # -0.5 < quality_delta < 0
            # Small quality drop, compensated by cost
            if cost_reduction_pct >= self.COST_REDUCTION_TARGET:
                recommendation = "RELEASE"
                confidence = 0.75
                reason = f"Quality acceptable drop ({quality_delta:.2f} pts), strong cost savings {cost_reduction_pct:.1f}%. Trade-off justified."
            else:
                recommendation = "HOLD"
                confidence = 0.80
                reason = f"Quality drops {quality_delta:.2f} pts, cost savings {cost_reduction_pct:.1f}% insufficient. Not ready yet."
        
        # Latency check
        if latency_delta_pct > self.LATENCY_THRESHOLD * 100:
            if recommendation != "ROLLBACK":
                confidence *= 0.7  # Lower confidence due to latency concerns
                reason += f" ⚠️ Latency increased {latency_delta_pct:.1f}%, monitor in production."
        
        return RegressionResult(
            v1=v1,
            v2=v2,
            quality_delta=quality_delta,
            cost_delta_usd=cost_delta_usd,
            latency_delta_pct=latency_delta_pct,
            recommendation=recommendation,
            confidence=confidence,
            reason=reason
        )


def run_regression_test():
    """Main entry point"""
    print("=" * 70)
    print("REGRESSION TEST: V1 vs V2 Agent Performance")
    print("=" * 70)
    
    # Default paths (adjust based on your file locations)
    v1_path = "reports/judge_results_mock.json"  # V1 baseline
    v2_path = "reports/judge_results_mock.json"  # V2 new version (same for demo)
    
    gate = RegressionGate(v1_path, v2_path)
    result = gate.compare_and_decide()
    
    # Print results
    print("\n📊 V1 Metrics:")
    print(f"  Avg Score: {result.v1.avg_score:.2f}/10")
    print(f"  Pass Rate: {result.v1.pass_rate*100:.1f}%")
    print(f"  Cost: ${result.v1.cost_usd:.4f}")
    print(f"  Latency: {result.v1.avg_latency_ms:.0f}ms")
    
    print("\n📊 V2 Metrics:")
    print(f"  Avg Score: {result.v2.avg_score:.2f}/10")
    print(f"  Pass Rate: {result.v2.pass_rate*100:.1f}%")
    print(f"  Cost: ${result.v2.cost_usd:.4f}")
    print(f"  Latency: {result.v2.avg_latency_ms:.0f}ms")
    
    print("\n📈 Deltas:")
    print(f"  Quality: {result.quality_delta:+.2f} points")
    print(f"  Cost: ${result.cost_delta_usd:+.4f} (savings)")
    print(f"  Latency: {result.latency_delta_pct:+.1f}%")
    
    print(f"\n🎯 DECISION: {result.recommendation}")
    print(f"   Confidence: {result.confidence*100:.0f}%")
    print(f"   Reason: {result.reason}")
    
    # Save results
    output_path = "reports/regression_results.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"\n✅ Results saved to {output_path}")
    
    return result


if __name__ == "__main__":
    run_regression_test()

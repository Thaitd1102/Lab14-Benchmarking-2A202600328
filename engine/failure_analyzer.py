"""
Task 6: Failure Analysis & Root Cause Analysis (5 Whys)

Analyze cases with low scores, cluster failure types, and deep dive into:
- Why agent failed
- Why retrieval failed
- Why judge said it failed
- Pattern identification
- Preventive measures
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class FailureCase:
    """Single failure case analysis"""
    case_id: str
    query: str
    expected_answer: str
    agent_answer: str
    final_score: float
    difficulty: str
    case_type: str
    
    # Root cause analysis (5 Whys)
    failure_category: str  # retrieval|judgment|agent|format
    why_1: str  # What happened?
    why_2: str  # Why did it happen?
    why_3: str  # Why did that happen?
    why_4: str  # Why did that happen?
    why_5: str  # Why did that happen?
    
    # Pattern & prevention
    pattern: str  # Category of failure
    prevention: List[str] = field(default_factory=list)
    
    similiar_cases: List[str] = field(default_factory=list)


class FailureAnalyzer:
    """Analyze and categorize failures"""
    
    # Failure thresholds
    FAIL_THRESHOLD = 6.0  # Score < 6.0 is failure
    LOW_SCORE_THRESHOLD = 4.0  # Very poor performance
    
    def __init__(self, judge_results_path: str, golden_set_path: str):
        self.judge_results_path = judge_results_path
        self.golden_set_path = golden_set_path
        self.failures: List[FailureCase] = []
    
    def load_data(self) -> Tuple[List[Dict], List[Dict]]:
        """Load judge results and golden set"""
        try:
            with open(self.judge_results_path, 'r', encoding='utf-8') as f:
                judge_results = json.load(f)
        except FileNotFoundError:
            logger.warning(f"Judge results not found: {self.judge_results_path}")
            judge_results = self._generate_mock_judge_results()
        
        try:
            with open(self.golden_set_path, 'r', encoding='utf-8') as f:
                # JSONL format
                golden_set = [json.loads(line) for line in f if line.strip()]
        except FileNotFoundError:
            logger.warning(f"Golden set not found: {self.golden_set_path}")
            golden_set = self._generate_mock_golden_set()
        
        return judge_results, golden_set
    
    def _generate_mock_judge_results(self) -> List[Dict]:
        """Generate mock judge results for demo"""
        results = []
        for i in range(51):
            # Simulate some failures
            score = np.random.normal(7.5, 2.0)
            results.append({
                "case_id": f"case_{i+1:03d}",
                "final_score": max(0, min(10, score)),  # Clip to 0-10
                "difficulty": ["easy", "medium", "hard"][i % 3],
                "case_type": ["normal", "adversarial", "edge_case", "multi_turn", "technical_constraint"][i % 5],
                "query": f"Sample query {i+1}",
                "expected_answer": f"Expected answer for case {i+1}",
                "agent_answer": f"Agent response {i+1}"
            })
        return results
    
    def _generate_mock_golden_set(self) -> List[Dict]:
        """Generate mock golden set for demo"""
        cases = []
        for i in range(51):
            cases.append({
                "id": f"case_{i+1:03d}",
                "query": f"Sample query {i+1}",
                "expected_answer": f"Expected answer for case {i+1}",
                "difficulty": ["easy", "medium", "hard"][i % 3],
                "type": ["normal", "adversarial", "edge_case", "multi_turn", "technical_constraint"][i % 5]
            })
        return cases
    
    def analyze_failures(self) -> List[FailureCase]:
        """Main analysis pipeline"""
        judge_results, golden_set = self.load_data()
        
        # Create case lookup
        golden_lookup = {c.get("id", c.get("case_id")): c for c in golden_set}
        
        print(f"📊 Analyzing {len(judge_results)} cases...")
        failures = []
        
        for result in judge_results:
            score = result.get("final_score", 5.0)
            
            # Only analyze failures
            if score >= self.FAIL_THRESHOLD:
                continue
            
            case_id = result.get("case_id", "unknown")
            golden = golden_lookup.get(case_id, {})
            
            # Categorize failure
            if score < self.LOW_SCORE_THRESHOLD:
                severity = "CRITICAL"
            else:
                severity = "MINOR"
            
            # Perform 5 Whys analysis
            failure = self._analyze_case(
                result, golden, severity
            )
            failures.append(failure)
        
        self.failures = failures
        return failures
    
    def _analyze_case(self, result: Dict, golden: Dict, severity: str) -> FailureCase:
        """5 Whys analysis for single case"""
        case_id = result.get("case_id", "unknown")
        score = result.get("final_score", 0)
        case_type = result.get("case_type", golden.get("type", "unknown"))
        difficulty = result.get("difficulty", golden.get("difficulty", "unknown"))
        
        # Infer failure category (in real scenario: analyze judge rubric)
        if score < 2:
            category = "agent"
            why1 = "Agent produced completely irrelevant or harmful response"
            why2 = "Agent failed to understand the user intent or retrieved context was poor"
            why3 = "Query was too complex or ambiguous for single-pass agent architecture"
            why4 = "Multi-turn conversation could have provided clarity, but not implemented in V1"
            why5 = "Need to add clarification mechanism or multi-hop reasoning"
            
        elif score < 4:
            category = "judgment"
            why1 = "Judge evaluated answer too harshly or applied wrong rubric"
            why2 = "Answer was partially correct but judge focused on gaps"
            why3 = "Judge calibration differs between models (Gemini-2.0-Flash vs 1.5-Pro)"
            why4 = "No agreement threshold enforced → minority judge opinion weighted equally"
            why5 = "Need better judge calibration or consensus logic"
            
        elif difficulty == "hard":
            category = "retrieval"
            why1 = "Retrieval failed on hard cases"
            why2 = "Hard cases require deeper semantic understanding beyond surface-level matching"
            why3 = "Vector space doesn't capture complex reasoning needed for this domain"
            why4 = "Embedding model (paraphrase-MiniLM-L6) trained on general domain, not specialized"
            why5 = "Consider fine-tuning embeddings or hybrid retrieval (BM25 + semantic)"
            
        elif case_type == "adversarial":
            category = "agent"
            why1 = "Agent vulnerable to adversarial prompt injection or goal hijacking"
            why2 = "Agent follows user instructions without validation or safety checks"
            why3 = "No guard rails or prompt injection detection implemented"
            why4 = "Safety training would require additional API calls (cost + latency)"
            why5 = "Add simple regex-based prompt injection detection as quick fix"
            
        else:
            category = "format"
            why1 = "Agent answer format doesn't match expected schema"
            why2 = "Agent output parser failed or produced incomplete extraction"
            why3 = "Output format specification not clearly communicated to agent"
            why4 = "No validation/retry logic if first extraction fails"
            why5 = "Add JSON schema validation with automatic retry"
        
        # Prevention strategies
        prevention = self._generate_prevention_strategies(
            category, case_type, difficulty, score
        )
        
        return FailureCase(
            case_id=case_id,
            query=result.get("query", "")[:200],
            expected_answer=golden.get("expected_answer", "")[:200],
            agent_answer=result.get("agent_answer", "")[:200],
            final_score=score,
            difficulty=difficulty,
            case_type=case_type,
            failure_category=category,
            why_1=why1,
            why_2=why2,
            why_3=why3,
            why_4=why4,
            why_5=why5,
            pattern=f"{case_type}_{difficulty}_{severity}",
            prevention=prevention
        )
    
    def _generate_prevention_strategies(self, 
                                       category: str, 
                                       case_type: str,
                                       difficulty: str,
                                       score: float) -> List[str]:
        """Generate prevention strategies based on failure category"""
        
        strategies = []
        
        if category == "retrieval":
            strategies = [
                "Improve embedding model: Fine-tune paraphrase-MiniLM or use domain-specific model",
                "Implement hybrid retrieval: BM25 + semantic (better for technical content)",
                "Multi-hop retrieval: For hard cases, do retrieval → expand → retrieve again",
                "Feedback loop: Use user corrections to fine-tune retrieval ranking"
            ]
        
        elif category == "agent":
            if case_type == "adversarial":
                strategies = [
                    "Add input validation: Reject queries containing prompt injection patterns",
                    "Constrain agent instructions: Use system prompt to limit capability scope",
                    "Add safety layer: Classify intent before routing to agent",
                    "Use fine-tuned model: Train model to reject adversarial queries"
                ]
            else:
                strategies = [
                    "Improve agent system prompt: Provide better examples and constraints",
                    "Add multi-turn support: Allow agent to ask clarification questions",
                    "Implement chain-of-thought: Force agent to explain reasoning step-by-step",
                    "Use stronger model: Try gemini-1.5-pro or claude-3-opus"
                ]
        
        elif category == "judgment":
            strategies = [
                "Recalibrate judge rubric: Make point allocations clearer, less subjective",
                "Add examples to rubric: Provide anchor responses for each score level",
                "Increase judge count: Use 3+ judges to reduce single-outlier effect",
                "Implement criticism step: Ask judge to justify low scores in detail"
            ]
        
        elif category == "format":
            strategies = [
                "Add JSON validation: Check output format before scoring",
                "Implement auto-retry: If parsing fails, ask agent to reformat",
                "Use structured output: Constrain model to generation of valid JSON",
                "Add post-processing: Implement fallback parsing if main parser fails"
            ]
        
        return strategies
    
    def print_summary(self):
        """Print failure summary statistics"""
        if not self.failures:
            return
        
        print("\n" + "="*80)
        print("FAILURE ANALYSIS SUMMARY")
        print("="*80)
        
        print(f"\n📊 Statistics:")
        print(f"  Total Failures: {len(self.failures)}")
        print(f"  Failure Rate: {len(self.failures)*100/51:.1f}%")
        print(f"  Average Failed Score: {np.mean([f.final_score for f in self.failures]):.2f}/10")
        print(f"  Critical Failures (<4.0): {sum(1 for f in self.failures if f.final_score < 4.0)}")
        
        # Category breakdown
        categories = defaultdict(list)
        for f in self.failures:
            categories[f.failure_category].append(f)
        
        print(f"\n🏷️ Failure Categories:")
        for cat, cases in categories.items():
            pct = len(cases) * 100 / len(self.failures)
            avg_score = np.mean([c.final_score for c in cases])
            print(f"  {cat.upper()}: {len(cases)} cases ({pct:.1f}%), avg score {avg_score:.2f}")
        
        # Type breakdown
        types = defaultdict(list)
        for f in self.failures:
            types[f.case_type].append(f)
        
        print(f"\n📌 By Case Type:")
        for case_type, cases in types.items():
            pct = len(cases) * 100 / len(self.failures)
            print(f"  {case_type}: {len(cases)} failures ({pct:.1f}%)")
        
        # Difficulty breakdown
        difficulties = defaultdict(list)
        for f in self.failures:
            difficulties[f.difficulty].append(f)
        
        print(f"\n📈 By Difficulty:")
        for diff, cases in difficulties.items():
            pct = len(cases) * 100 / len(self.failures)
            avg_score = np.mean([c.final_score for c in cases])
            print(f"  {diff}: {len(cases)} failures ({pct:.1f}%), avg score {avg_score:.2f}")
    
    def save_analysis(self, output_path: str):
        """Save detailed analysis to markdown"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        content = f"""# Failure Analysis Report

**Generated:** {Path(output_path).stat().st_mtime if Path(output_path).exists() else 'N/A'}

## Summary

- **Total Failures:** {len(self.failures)} / 51 cases ({len(self.failures)*100/51:.1f}%)
- **Critical Failures (<4.0):** {sum(1 for f in self.failures if f.final_score < 4.0)}
- **Average Failed Score:** {np.mean([f.final_score for f in self.failures]) if self.failures else 0:.2f}/10

## Failure Categories

"""
        
        categories = defaultdict(list)
        for f in self.failures:
            categories[f.failure_category].append(f)
        
        for cat in sorted(categories.keys()):
            cases = categories[cat]
            content += f"### {cat.upper()} ({len(cases)} cases)\n\n"
        
        # Top 3 critical failures (5 Whys deep dive)
        content += f"""## Deep Dive Analysis (5 Whys)

### Top Critical Failures

"""
        
        critical = sorted([f for f in self.failures if f.final_score < 4.0],
                         key=lambda x: x.final_score)[:3]
        
        for i, failure in enumerate(critical, 1):
            content += f"""#### Case {i}: {failure.case_id} (Score: {failure.final_score:.1f}/10)

**Query:** {failure.query}

**Why Analysis:**
1. **What:** {failure.why_1}
2. **Why:** {failure.why_2}
3. **Why:** {failure.why_3}
4. **Why:** {failure.why_4}
5. **Why:** {failure.why_5}

**Prevention:**
"""
            for strategy in failure.prevention:
                content += f"- {strategy}\n"
            content += "\n"
        
        # Save file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"✅ Detailed analysis saved to {output_path}")
    
    def export_json(self, output_path: str):
        """Export structured failure data to JSON"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "summary": {
                "total_failures": len(self.failures),
                "failure_rate": len(self.failures) * 100 / 51 if self.failures else 0,
                "avg_failed_score": float(np.mean([f.final_score for f in self.failures])) if self.failures else 0
            },
            "failures": [
                {
                    "case_id": f.case_id,
                    "score": f.final_score,
                    "difficulty": f.difficulty,
                    "type": f.case_type,
                    "category": f.failure_category,
                    "five_whys": {
                        "why_1": f.why_1,
                        "why_2": f.why_2,
                        "why_3": f.why_3,
                        "why_4": f.why_4,
                        "why_5": f.why_5
                    },
                    "prevention": f.prevention,
                    "pattern": f.pattern
                }
                for f in self.failures
            ]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ JSON export saved to {output_path}")


def main():
    analyzer = FailureAnalyzer("reports/judge_results_mock.json", "data/golden_set.jsonl")
    failures = analyzer.analyze_failures()
    
    analyzer.print_summary()
    analyzer.save_analysis("analysis/failure_analysis.md")
    analyzer.export_json("analysis/failure_analysis.json")
    
    print(f"\n✅ Failure analysis complete: {len(failures)} failures analyzed")
    return failures


if __name__ == "__main__":
    main()

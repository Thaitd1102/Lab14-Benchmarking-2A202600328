import asyncio
import json
import os
import logging
import re
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
from pathlib import Path
from scipy.stats import spearmanr
import numpy as np

try:
    import google.generativeai as genai
    from dotenv import load_dotenv
except ImportError:
    print("⚠️ Install: pip install google-generativeai python-dotenv")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)


@dataclass
class JudgeScore:
    judge_name: str
    score: float
    reasoning: str
    criteria: Dict[str, float]  # Breakdown: accuracy, completeness, clarity
    

class GeminiJudge:
    """Single Gemini Judge for evaluating agent responses."""
    
    def __init__(self, model_name: str = "gemini-2.0-flash"):
        """
        Args:
            model_name: gemini-2.0-flash, gemini-1.5-pro, gemini-pro
        """
        self.model_name = model_name
        self.model = genai.GenerativeModel(model_name)
        self.rubric = self._define_rubric()
        logger.info(f"✅ Initialized {model_name}")
    
    def _define_rubric(self) -> str:
        """Define evaluation rubric."""
        return """
Evaluate the agent's answer on a scale of 0-10 based on:

1. **Accuracy** (0-3):
   - 3: Completely accurate, aligns with ground truth
   - 2: Mostly accurate, minor errors
   - 1: Partially accurate, significant gaps
   - 0: Inaccurate or misleading

2. **Completeness** (0-3):
   - 3: Addresses all aspects of the question, thorough
   - 2: Addresses main points but missing some details
   - 1: Basic answer but incomplete
   - 0: Superficial or missing key information

3. **Clarity & Professionalism** (0-2):
   - 2: Clear, professional, well-structured
   - 1: Understandable but could be clearer
   - 0: Confusing or unprofessional tone

4. **Helpfulness** (0-2):
   - 2: Very helpful, actionable
   - 1: Somewhat helpful
   - 0: Not helpful

**Output Format:**
Return a JSON object with:
{
  "score": <0-10>,
  "accuracy_points": <0-3>,
  "completeness_points": <0-3>,
  "clarity_points": <0-2>,
  "helpfulness_points": <0-2>,
  "reasoning": "<Brief explanation>"
}
"""
    
    async def evaluate(self, query: str, agent_answer: str, expected_answer: str = "") -> JudgeScore:
        """
        Evaluate a single response.
        
        Args:
            query: User's question
            agent_answer: Agent's response to evaluate
            expected_answer: Ground truth for context
        
        Returns:
            JudgeScore object
        """
        prompt = f"""
Query: {query}

Agent's Answer:
{agent_answer}

{f"Expected/Ground Truth:{expected_answer}" if expected_answer else ""}

{self.rubric}

Evaluate this response:
"""
        
        try:
            response = await asyncio.to_thread(
                lambda: self.model.generate_content(prompt)
            )
            
            # Parse JSON response
            response_text = response.text
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            
            if json_match:
                result = json.loads(json_match.group())
                score = result.get("score", 5.0)
                reasoning = result.get("reasoning", "No explanation provided")
            else:
                # Fallback: extract score from text
                score = 5.0
                reasoning = response_text[:200]
            
            return JudgeScore(
                judge_name=self.model_name,
                score=float(score),
                reasoning=reasoning,
                criteria={
                    "accuracy": result.get("accuracy_points", 1.5),
                    "completeness": result.get("completeness_points", 1.5),
                    "clarity": result.get("clarity_points", 1.0),
                    "helpfulness": result.get("helpfulness_points", 1.0)
                }
            )
        
        except Exception as e:
            logger.error(f"Error calling {self.model_name}: {e}")
            return JudgeScore(
                judge_name=self.model_name,
                score=5.0,
                reasoning=f"Error: {str(e)}",
                criteria={"accuracy": 2.5, "completeness": 2.5, "clarity": 1.0, "helpfulness": 1.0}
            )


class MultiJudgeConsensus:
    """Consensus logic: Combine 2+ judges, handle disagreements."""
    
    def __init__(self, judges: List[GeminiJudge]):
        """
        Args:
            judges: List of GeminiJudge instances
        """
        self.judges = judges
        logger.info(f"✅ Initialized MultiJudgeConsensus with {len(judges)} judges")
    
    def calculate_agreement(self, scores: List[float]) -> float:
        """
        Calculate agreement rate (stddev-based).
        Higher = more agreement
        """
        if len(scores) < 2:
            return 1.0
        
        std = np.std(scores)
        # Normalize: 0 std → agreement=1.0, std>2 → agreement=0.0
        agreement = max(0.0, 1.0 - (std / 5.0))
        return float(agreement)
    
    def calculate_kappa(self, scores: List[float]) -> float:
        """
        Cohen's Kappa-like agreement metric.
        Measures agreement beyond chance.
        """
        if len(scores) < 2:
            return 1.0
        
        # Simplified: correlation between judges
        if len(np.unique(scores)) == 1:
            return 1.0  # Perfect agreement
        
        # Use stddev as inverse of agreement
        return max(0.0, 1.0 - (np.std(scores) / 5.0))
    
    def resolve_conflict(self, scores: List[float], reasonings: List[str]) -> Tuple[float, str]:
        """
        Resolve conflicting scores.
        
        Strategy:
        1. If all agree (std < 0.5) → use mean
        2. If some disagree → use median (robust to outliers)
        3. If high disagreement → flag for manual review
        """
        scores_array = np.array(scores)
        std = np.std(scores_array)
        median = float(np.median(scores_array))
        mean = float(np.mean(scores_array))
        
        if std < 0.5:
            return mean, "Strong consensus"
        elif std < 1.5:
            return median, "Moderate disagreement, using median"
        else:
            # High disagreement: favor more conservative (lower) score
            return min(scores), "High disagreement, using minimum (conservative)"
    
    async def evaluate(self, query: str, agent_answer: str, expected_answer: str = "") -> Dict:
        """
        Multi-judge evaluation pipeline.
        
        Returns:
            {
              "final_score": float,
              "agreement": float,
              "kappa": float,
              "individual_scores": {model_name: score},
              "reasoning": str,
              "criteria_breakdown": {accuracy, completeness, clarity, helpfulness},
              "conflict_note": str
            }
        """
        # Call all judges in parallel
        judge_scores = await asyncio.gather(*[
            judge.evaluate(query, agent_answer, expected_answer)
            for judge in self.judges
        ])
        
        # Extract scores
        scores = [js.score for js in judge_scores]
        reasonings = [js.reasoning for js in judge_scores]
        
        # Calculate metrics
        agreement = self.calculate_agreement(scores)
        kappa = self.calculate_kappa(scores)
        final_score, conflict_note = self.resolve_conflict(scores, reasonings)
        
        # Aggregate criteria breakdown
        criteria_breakdown = {
            "accuracy": np.mean([js.criteria.get("accuracy", 1.5) for js in judge_scores]),
            "completeness": np.mean([js.criteria.get("completeness", 1.5) for js in judge_scores]),
            "clarity": np.mean([js.criteria.get("clarity", 1.0) for js in judge_scores]),
            "helpfulness": np.mean([js.criteria.get("helpfulness", 1.0) for js in judge_scores])
        }
        
        return {
            "final_score": round(final_score, 2),
            "agreement": round(agreement, 3),
            "kappa": round(kappa, 3),
            "individual_scores": {js.judge_name: js.score for js in judge_scores},
            "reasoning": " | ".join(reasonings),
            "criteria_breakdown": {k: round(v, 2) for k, v in criteria_breakdown.items()},
            "conflict_note": conflict_note
        }


# Legacy compatibility
class LLMJudge:
    def __init__(self, model: str = "gemini-2.0-flash"):
        self.model = model
        self.judges = [
            GeminiJudge("gemini-2.0-flash"),
            GeminiJudge("gemini-1.5-pro")
        ]
        self.consensus = MultiJudgeConsensus(self.judges)
    
    async def evaluate_multi_judge(self, question: str, answer: str, ground_truth: str) -> Dict:
        """Wrapper for backward compatibility."""
        return await self.consensus.evaluate(question, answer, ground_truth)

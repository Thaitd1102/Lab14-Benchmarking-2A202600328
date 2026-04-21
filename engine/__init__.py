"""
Engine module for AI Evaluation Factory
Provides retrieval, judgment, and analysis components.
"""

__version__ = "1.0.0"
__author__ = "Trương Đức Thái"

# Make key components importable from engine package
try:
    from .llm_judge import GeminiJudge, MultiJudgeConsensus, JudgeScore
except ImportError:
    pass

try:
    from .retrieval_eval import VectorDBRetriever, RetrievalEvaluator, MockKnowledgeBase
except ImportError:
    pass

try:
    from .regression_gate import RegressionGate, PerformanceMetrics, RegressionResult
except ImportError:
    pass

try:
    from .perf_analyzer import PerformanceProfiler, PerformanceReport, ComponentMetrics
except ImportError:
    pass

try:
    from .failure_analyzer import FailureAnalyzer, FailureCase
except ImportError:
    pass

__all__ = [
    'GeminiJudge',
    'MultiJudgeConsensus',
    'VectorDBRetriever',
    'RetrievalEvaluator',
    'RegressionGate',
    'PerformanceProfiler',
    'FailureAnalyzer',
]

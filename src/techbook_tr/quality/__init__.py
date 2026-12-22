"""Kalite kapısı (v1.4.0): skor, otomatik hakem, DeepL ikinci motor, vitrin hedefleri."""

from __future__ import annotations

from .deepl import DeepLClient, DeepLError, QuotaExceeded
from .judge import FakeJudge, Judge, JudgePair, JudgeVerdict, LLMJudge
from .scoring import QualityInputs, build_quality_report, score_unit, showcase_targets
from .second_pass import SecondPassResult, run_second_pass, showcase_unit_ids
from .state import QualityState

__all__ = ["DeepLClient", "DeepLError", "FakeJudge", "Judge", "JudgePair", "JudgeVerdict",
           "LLMJudge", "QualityInputs", "QualityState", "QuotaExceeded", "SecondPassResult",
           "build_quality_report", "run_second_pass", "score_unit", "showcase_targets",
           "showcase_unit_ids"]

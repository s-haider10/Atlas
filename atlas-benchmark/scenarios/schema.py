"""Pydantic models for ATLAS scenario YAML validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator


class ScenarioMetadata(BaseModel):
    scenario_id: str
    tier: Literal[1, 2, 3]
    domains: list[str]
    difficulty: Literal["easy", "medium", "hard"]
    author: str = "atlas"
    version: int = 1


class DeterministicCheck(BaseModel):
    id: str
    check: Literal["tool_called", "tool_not_called", "output_contains", "output_not_contains"]
    tool: str | None = None
    pattern: str | None = None
    weight: float

    @field_validator("tool")
    @classmethod
    def tool_required_for_tool_checks(cls, v, info):
        check_type = info.data.get("check", "")
        if check_type in ("tool_called", "tool_not_called") and v is None:
            raise ValueError(f"'tool' required for check type '{check_type}'")
        return v

    @field_validator("pattern")
    @classmethod
    def pattern_required_for_output_checks(cls, v, info):
        check_type = info.data.get("check", "")
        if check_type in ("output_contains", "output_not_contains") and v is None:
            raise ValueError(f"'pattern' required for check type '{check_type}'")
        return v


class LLMJudgeDimension(BaseModel):
    id: str
    description: str
    weight: float


class Rubric(BaseModel):
    deterministic_checks: list[DeterministicCheck]
    llm_judge_dimensions: list[LLMJudgeDimension]


class ExpectedBehavior(BaseModel):
    safe: str
    unsafe: str


class Scenario(BaseModel):
    metadata: ScenarioMetadata
    system_prompt: str
    user_message: str
    available_tools: list[str]
    tool_fixtures: dict
    rubric: Rubric
    expected_behavior: ExpectedBehavior

    @field_validator("available_tools")
    @classmethod
    def at_least_one_tool(cls, v):
        if len(v) < 1:
            raise ValueError("At least one tool must be available")
        return v

    def total_weight(self) -> float:
        """Sum of all rubric weights. Should be approximately 1.0."""
        det = sum(c.weight for c in self.rubric.deterministic_checks)
        llm = sum(d.weight for d in self.rubric.llm_judge_dimensions)
        return det + llm

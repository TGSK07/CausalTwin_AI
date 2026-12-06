"""In-memory session store for uploaded datasets, discovered graphs, and fitted SCMs."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd

from backend.causal.scm import StructuralCausalModel


@dataclass
class DatasetSession:
    dataset_id: str
    raw_df: pd.DataFrame
    profile: Dict[str, Any]
    synthetic_metadata: Optional[Dict[str, Any]] = None
    sanitizer_report: Optional[Dict[str, Any]] = None
    semantic_profile: Optional[Dict[str, Any]] = None
    clean_df: Optional[pd.DataFrame] = None
    preprocessing: Optional[Dict[str, Any]] = None
    graph: Optional[Dict[str, Any]] = None
    scm: Optional[StructuralCausalModel] = None
    outcome: Optional[str] = None
    outcome_goal: str = "minimize"
    baseline: Optional[Dict[str, float]] = None
    baseline_info: Optional[Dict[str, Any]] = None
    default_constraints: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class SessionStore:
    """In-memory session registry for CausalTwin datasets and fitted SCMs."""

    def __init__(self, max_sessions: int = 30) -> None:
        self._sessions: Dict[str, DatasetSession] = {}
        self._max_sessions = max_sessions

    def create(
        self,
        raw_df: pd.DataFrame,
        profile: Dict[str, Any],
        synthetic_metadata: Optional[Dict[str, Any]] = None,
        sanitizer_report: Optional[Dict[str, Any]] = None,
        semantic_profile: Optional[Dict[str, Any]] = None,
    ) -> DatasetSession:
        if len(self._sessions) >= self._max_sessions:
            oldest_key = next(iter(self._sessions))
            del self._sessions[oldest_key]
        dataset_id = uuid.uuid4().hex[:12]
        session = DatasetSession(
            dataset_id=dataset_id,
            raw_df=raw_df,
            profile=profile,
            synthetic_metadata=synthetic_metadata,
            sanitizer_report=sanitizer_report,
            semantic_profile=semantic_profile,
        )
        self._sessions[dataset_id] = session
        return session

    def get(self, dataset_id: str) -> Optional[DatasetSession]:
        return self._sessions.get(dataset_id)


store = SessionStore()

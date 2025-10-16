from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np

from .expr_utils import mine_frequent_subtrees


@dataclass
class AlphaRecord:
    formula: str
    metrics: Dict[
        str, float
    ]  # keys: ic, icir, long_short_mean, diversity, rankic, rankir


class EffectiveRepo:
    def __init__(self) -> None:
        self.records: List[AlphaRecord] = []
        self._forbidden: List[str] = []

    def add_if_effective(self, record: AlphaRecord, max_corr: float = 0.8) -> bool:
        # simple gate: accept if metrics are finite
        vals = [
            record.metrics.get(k, np.nan) for k in ["ic", "icir", "long_short_mean"]
        ]
        if any(np.isnan(v) for v in vals):
            return False
        self.records.append(record)
        return True

    def frequent_forbidden(self, top_k: int = 8) -> List[str]:
        formulas = [r.formula for r in self.records]
        self._forbidden = mine_frequent_subtrees(formulas, top_k=top_k)
        return self._forbidden

    def diversity_score(
        self, candidate_vec: np.ndarray, existing_vecs: List[np.ndarray]
    ) -> float:
        if not existing_vecs:
            return 1.0
        # diversity = 1 - max corr
        corrs = []
        for v in existing_vecs:
            if np.nanstd(candidate_vec) == 0 or np.nanstd(v) == 0:
                continue
            c = np.corrcoef(candidate_vec, v)[0, 1]
            corrs.append(c)
        if not corrs:
            return 1.0
        return float(1.0 - np.nanmax(np.abs(corrs)))

    def as_fewshot(self, k: int = 5) -> str:
        # pick top-k by icir for context
        if not self.records:
            return ""
        sorted_rec = sorted(
            self.records, key=lambda r: (r.metrics.get("icir", 0.0)), reverse=True
        )
        return "\n".join(r.formula for r in sorted_rec[:k])

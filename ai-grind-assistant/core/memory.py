"""Self-learning experience memory for fast local screen-to-action recall."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.vision import VisionEngine


@dataclass
class ExperienceRule:
    """A learned mapping from a visual screen signature to an action."""

    rule_id: str
    label: str
    signature: List[float]
    action: Dict[str, Any]
    source: str = "ai"  # "ai" or "user_taught"
    success_count: int = 1
    fail_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)

    @property
    def reliability(self) -> float:
        total = self.success_count + self.fail_count
        if total == 0:
            return 0.5
        return self.success_count / float(total)


class ExperienceMemory:
    """Thread-safe experience store that learns and recalls screen->action rules."""

    def __init__(
        self,
        db_path: str | Path = "memory/experience_db.json",
        similarity_threshold: float = 0.92,
    ) -> None:
        self.db_path = Path(db_path)
        self.similarity_threshold = similarity_threshold
        self._lock = threading.Lock()
        self._rules: Dict[str, ExperienceRule] = {}
        self._sig_cache: Dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        """Load persisted rules from disk if present."""
        if not self.db_path.exists():
            return
        with self._lock:
            try:
                raw = json.loads(self.db_path.read_text(encoding="utf-8"))
                self._rules.clear()
                self._sig_cache.clear()
                for item in raw.get("rules", []):
                    rule = ExperienceRule(**item)
                    self._rules[rule.rule_id] = rule
                    self._sig_cache[rule.rule_id] = np.array(rule.signature, dtype=np.float32)
            except (json.JSONDecodeError, TypeError, KeyError):
                self._rules.clear()
                self._sig_cache.clear()

    def save(self) -> None:
        """Persist rules to disk."""
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"rules": [asdict(r) for r in self._rules.values()]}
            self.db_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def match(self, signature: np.ndarray) -> Optional[Tuple[ExperienceRule, float]]:
        """Find the best matching reliable rule above similarity_threshold."""
        with self._lock:
            best_rule: Optional[ExperienceRule] = None
            best_sim = 0.0
            for rule_id, rule in self._rules.items():
                # Skip rules that have proven unreliable
                if rule.fail_count >= 3 and rule.reliability < 0.4:
                    continue
                cached_sig = self._sig_cache.get(rule_id)
                if cached_sig is None:
                    continue
                sim = VisionEngine.cosine_similarity(signature, cached_sig)
                if sim >= self.similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_rule = rule
            if best_rule is not None:
                best_rule.last_used_at = time.time()
                return (best_rule, best_sim)
            return None

    def learn(
        self,
        signature: np.ndarray,
        action: Dict[str, Any],
        label: str,
        source: str = "ai",
    ) -> ExperienceRule:
        """Store a new rule or reinforce an existing very similar rule."""
        with self._lock:
            for rule_id, cached_sig in self._sig_cache.items():
                sim = VisionEngine.cosine_similarity(signature, cached_sig)
                existing = self._rules[rule_id]
                if sim >= 0.97 and existing.action.get("action") == action.get("action"):
                    existing.success_count += 1
                    existing.action = action
                    existing.label = label or existing.label
                    existing.last_used_at = time.time()
                    if source == "user_taught":
                        existing.source = "user_taught"
                    return existing

            rule_id = uuid.uuid4().hex[:10]
            rule = ExperienceRule(
                rule_id=rule_id,
                label=label or "未命名動作",
                signature=signature.tolist(),
                action=action,
                source=source,
            )
            self._rules[rule_id] = rule
            self._sig_cache[rule_id] = signature.astype(np.float32)
            return rule

    def record_outcome(self, rule_id: str, success: bool) -> None:
        """Update success/fail counters after executing a recalled rule."""
        with self._lock:
            rule = self._rules.get(rule_id)
            if rule is None:
                return
            if success:
                rule.success_count += 1
            else:
                rule.fail_count += 1
            rule.last_used_at = time.time()

    def delete_rule(self, rule_id: str) -> bool:
        """Delete a rule by ID."""
        with self._lock:
            existed = rule_id in self._rules
            self._rules.pop(rule_id, None)
            self._sig_cache.pop(rule_id, None)
            return existed

    def list_rules(self) -> List[Dict[str, Any]]:
        """Return lightweight summaries of all rules for UI display."""
        with self._lock:
            items = []
            for r in sorted(self._rules.values(), key=lambda x: x.last_used_at, reverse=True):
                items.append(
                    {
                        "rule_id": r.rule_id,
                        "label": r.label,
                        "action": r.action,
                        "source": r.source,
                        "success_count": r.success_count,
                        "fail_count": r.fail_count,
                        "reliability": round(r.reliability, 2),
                    }
                )
            return items

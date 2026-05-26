"""Autonomous decision module.

Pure, side-effect-free rule engine: given a classification result
(class label + confidence), decide what action the on-board system
should take. No camera, no model, no I/O — fully unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class Action(str, Enum):
    """What the autonomous on-board logic decides to do.

    Kept deliberately as stubs — a real deployment maps these onto
    concrete behaviours (write log, raise operator alert, ignore frame),
    always with a human in the decision loop where required by law.
    """

    ALERT = "ALERT"
    LOG = "LOG"
    IGNORE = "IGNORE"


@dataclass(frozen=True)
class ClassRule:
    """Per-class rule: minimum confidence and the action to take when met."""

    threshold: float
    action: Action


@dataclass(frozen=True)
class Decision:
    """Outcome of the decision engine for a single classification."""

    label: str
    confidence: float
    action: Action
    reason: str


@dataclass
class DecisionEngine:
    """Maps (label, confidence) to an :class:`Action` using configured rules.

    Logic:
      1. If confidence < ``min_confidence`` → ``IGNORE`` (too uncertain).
      2. If the label has a rule and confidence >= its threshold → rule action.
      3. Otherwise → ``default_action``.
    """

    min_confidence: float = 0.5
    rules: Dict[str, ClassRule] = field(default_factory=dict)
    default_action: Action = Action.LOG

    def decide(self, label: str, confidence: float) -> Decision:
        if confidence < self.min_confidence:
            return Decision(
                label=label,
                confidence=confidence,
                action=Action.IGNORE,
                reason=f"confidence {confidence:.2f} < min_confidence {self.min_confidence:.2f}",
            )

        rule: Optional[ClassRule] = self.rules.get(label)
        if rule is not None and confidence >= rule.threshold:
            return Decision(
                label=label,
                confidence=confidence,
                action=rule.action,
                reason=f"rule[{label}] met: {confidence:.2f} >= {rule.threshold:.2f}",
            )

        return Decision(
            label=label,
            confidence=confidence,
            action=self.default_action,
            reason=(
                f"no rule met for '{label}' → default {self.default_action.value}"
            ),
        )

    @classmethod
    def from_config(cls, cfg: dict) -> "DecisionEngine":
        """Build an engine from the ``decision`` section of config.yaml."""
        rules: Dict[str, ClassRule] = {}
        for label, spec in (cfg.get("rules") or {}).items():
            rules[label] = ClassRule(
                threshold=float(spec["threshold"]),
                action=Action(str(spec["action"]).upper()),
            )
        return cls(
            min_confidence=float(cfg.get("min_confidence", 0.5)),
            rules=rules,
            default_action=Action(str(cfg.get("default_action", "LOG")).upper()),
        )

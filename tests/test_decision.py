"""Unit tests for the autonomous decision engine.

These run with no model and no camera — pure logic only.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decision import Action, ClassRule, Decision, DecisionEngine  # noqa: E402


@pytest.fixture
def engine() -> DecisionEngine:
    return DecisionEngine(
        min_confidence=0.50,
        rules={
            "person": ClassRule(threshold=0.60, action=Action.ALERT),
            "vehicle": ClassRule(threshold=0.55, action=Action.LOG),
            "drone": ClassRule(threshold=0.55, action=Action.ALERT),
            "bird": ClassRule(threshold=0.50, action=Action.IGNORE),
        },
        default_action=Action.LOG,
    )


def test_low_confidence_is_ignored(engine: DecisionEngine):
    d = engine.decide("person", 0.40)
    assert d.action == Action.IGNORE
    assert "min_confidence" in d.reason


def test_person_above_threshold_alerts(engine: DecisionEngine):
    d = engine.decide("person", 0.85)
    assert d.action == Action.ALERT
    assert d.label == "person"
    assert d.confidence == pytest.approx(0.85)


def test_person_between_min_and_rule_threshold_falls_back_to_default(engine: DecisionEngine):
    # 0.55 >= min_confidence(0.50) but < person rule threshold(0.60) -> default LOG
    d = engine.decide("person", 0.55)
    assert d.action == Action.LOG
    assert "default" in d.reason


def test_vehicle_logs(engine: DecisionEngine):
    assert engine.decide("vehicle", 0.70).action == Action.LOG


def test_drone_alerts(engine: DecisionEngine):
    assert engine.decide("drone", 0.90).action == Action.ALERT


def test_bird_is_ignored_by_rule(engine: DecisionEngine):
    # Above min_confidence and above its own threshold, but the rule says IGNORE.
    d = engine.decide("bird", 0.80)
    assert d.action == Action.IGNORE
    assert "rule[bird]" in d.reason


def test_unknown_label_uses_default(engine: DecisionEngine):
    d = engine.decide("background", 0.99)
    assert d.action == Action.LOG
    assert "no rule met" in d.reason


def test_threshold_boundary_is_inclusive(engine: DecisionEngine):
    # Exactly at the rule threshold should trigger the rule action.
    assert engine.decide("drone", 0.55).action == Action.ALERT


def test_min_confidence_boundary_is_inclusive(engine: DecisionEngine):
    # Exactly at min_confidence is accepted (not ignored for uncertainty).
    d = engine.decide("background", 0.50)
    assert d.action == Action.LOG


def test_from_config_builds_equivalent_engine():
    cfg = {
        "min_confidence": 0.5,
        "rules": {
            "person": {"threshold": 0.6, "action": "ALERT"},
            "bird": {"threshold": 0.5, "action": "ignore"},  # case-insensitive
        },
        "default_action": "log",
    }
    e = DecisionEngine.from_config(cfg)
    assert e.min_confidence == 0.5
    assert e.default_action == Action.LOG
    assert e.rules["person"].action == Action.ALERT
    assert e.rules["bird"].action == Action.IGNORE
    assert e.decide("person", 0.7).action == Action.ALERT


def test_decision_is_dataclass_with_fields(engine: DecisionEngine):
    d = engine.decide("person", 0.9)
    assert isinstance(d, Decision)
    assert d.label == "person" and d.action == Action.ALERT

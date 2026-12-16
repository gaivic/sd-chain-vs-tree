"""Deterministic CPU correctness oracle, not intended for GPU hot paths."""
import math
from dataclasses import dataclass, field
from collections.abc import Mapping, Sequence


def _finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def allocate(confidences: Mapping[str, Sequence[float]], budget: int,
             priorities: Mapping[str, float] | None = None,
             capacities: Mapping[str, int] | None = None) -> dict[str, int]:
    """Allocate exactly B draft slots; bonus/non-draft tokens are outside B.

    priorities are lambda values. Ties use request insertion order then
    position, ensuring prefixes even for zero survival scores.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    priorities = priorities or {}
    capacities = capacities or {}
    if (priorities.keys() | capacities.keys()) - confidences.keys():
        raise ValueError("metadata contains unknown requests")
    slots = []
    result = dict.fromkeys(confidences, 0)
    for order, (request, probs) in enumerate(confidences.items()):
        priority = priorities.get(request, 0.0)
        _finite(priority, "priority")
        if priority < 0:
            raise ValueError("priority must be nonnegative")
        cap = capacities.get(request, len(probs))
        if type(cap) is not int or not 0 <= cap <= len(probs):
            raise ValueError("capacity out of range")
        survival = 1.0
        for position, probability in enumerate(probs):
            _finite(probability, "confidence")
            if not 0 <= probability <= 1:
                raise ValueError("confidence out of range")
            survival *= probability
            score = (1 + priority) * survival
            _finite(score, "weighted survival")
            if position < cap:
                slots.append((-score, order, position, request))
    if budget > len(slots):
        raise ValueError("budget exceeds eligible draft slots")
    for _, _, _, request in sorted(slots)[:budget]:
        result[request] += 1
    return result


@dataclass
class FeedbackController:
    """Update only after observed delivery; first token establishes the clock.

    Gaps are seconds per delivered token: burst gap / burst token count.
    This is a feedback proxy; final request TPOT is measured separately.
    Call finish on completion/cancellation to prevent state leaks.
    """
    alpha: float = 0.2
    eta: float = 0.1
    lambda_max: float = 4.0
    _states: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        for x in (self.alpha, self.eta, self.lambda_max):
            _finite(x, "controller parameter")
        if not 0 < self.alpha <= 1 or self.eta < 0 or self.lambda_max < 0:
            raise ValueError("invalid controller parameters")

    def observe(self, request: str, timestamp: float, slo: float,
                token_count: int = 1) -> float:
        _finite(timestamp, "timestamp")
        _finite(slo, "SLO")
        if slo <= 0 or type(token_count) is not int or token_count <= 0:
            raise ValueError("positive SLO and token count required")
        if request not in self._states:
            self._states[request] = (timestamp, None, 0.0)
            return 0.0
        previous, ema, priority = self._states[request]
        if timestamp <= previous:
            raise ValueError("delivery timestamps must increase")
        gap = (timestamp - previous) / token_count
        ema = gap if ema is None else self.alpha * gap + (1 - self.alpha) * ema
        priority = min(self.lambda_max, max(0.0, priority + self.eta * (ema / slo - 1)))
        self._states[request] = (timestamp, ema, priority)
        return priority

    def finish(self, request: str) -> None:
        self._states.pop(request, None)

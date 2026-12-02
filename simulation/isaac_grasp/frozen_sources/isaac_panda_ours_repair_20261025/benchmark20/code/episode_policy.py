"""Three consecutive unsuccessful decisions; simulator faults never consume a trial."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class EpisodePolicy:
    initial_objects: int = 5
    attempts: list = field(default_factory=list)
    consecutive_failures: int = 0
    stop_reason: str | None = None

    def record(self, outcome, remaining, detail=None):
        if self.stop_reason is not None:
            raise RuntimeError('episode already stopped')
        if outcome not in ('physical_success', 'physical_failure', 'no_candidate'):
            raise ValueError('infrastructure/model errors must invalidate, not score')
        previous = self.initial_objects if not self.attempts else self.attempts[-1]['remaining']
        if not 0 <= remaining <= previous:
            raise ValueError('remaining object count increased')
        if (outcome == 'physical_success') != (remaining < previous):
            raise ValueError('success must clear at least one new object')
        self.consecutive_failures = 0 if outcome == 'physical_success' else self.consecutive_failures + 1
        self.attempts.append(dict(index=len(self.attempts), outcome=outcome, remaining=remaining,
                                  consecutive_failures=self.consecutive_failures, detail=detail))
        if remaining == 0:
            self.stop_reason = 'cleared'
        elif self.consecutive_failures == 3:
            self.stop_reason = 'three_consecutive_failures'
        # With N objects, <=2 failures before each success, or 3 terminal failures:
        # a valid run cannot need more than 3*N decisions.
        elif len(self.attempts) >= 3 * self.initial_objects:
            raise RuntimeError('nonprogressing episode exceeded derived safety bound')
        return self.stop_reason

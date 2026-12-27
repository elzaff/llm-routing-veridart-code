"""Week 14 allocation sees a first draft and public contract only."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .week12_policy import Draft


@dataclass(frozen=True)
class Failure:
    kind: str
    cause: str
    prompt_hash: str
    output_tokens: int

    @property
    def priority(self):
        # Spend scarce calls on interrupted programs before changing repair providers.
        return (self.kind != 'program', self.cause != 'truncated', self.cause != 'syntax',
                -self.output_tokens, self.prompt_hash)


def classify(prompt: str, first: Draft, checks: tuple[str, ...]) -> Failure | None:
    if first.valid or not checks:
        return None
    script = checks[0].lstrip()
    if 'def _run_stdin(' in script and 'CANDIDATE' in script:
        kind = 'program'
    elif script.startswith('def check('):
        kind = 'repair'
    else:
        return None
    cause = 'truncated' if first.truncated else 'syntax' if not first.compile_ok else 'public_failure'
    return Failure(kind, cause, sha256(prompt.encode()).hexdigest(), first.output_tokens)


def allocate(failures: dict[int, Failure], requests: int, *, ranked=True) -> frozenset[int]:
    """Offline batch contract: at most floor(N/20) external purchases, repeats billed separately."""
    if any(i < 0 or i >= requests for i in failures):
        raise ValueError('Failure outside batch')
    if ranked:
        order = sorted(failures, key=lambda i: (failures[i].priority, i))
    else:
        # Deterministic random-order control; only public position and fixed seed.
        order = sorted(failures, key=lambda i: sha256(f'42/{i}'.encode()).digest())
    return frozenset(order[:requests // 20])

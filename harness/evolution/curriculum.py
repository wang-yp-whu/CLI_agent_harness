"""Adaptive curriculum sampler driven by independent probe gain and execution cost."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from ..eval.schema import BenchmarkTask


@dataclass
class BucketStats:
    """Tracked probe gain, failure headroom, and cost for one curriculum bucket."""

    bucket_id: str
    probe_pass_rate: float = 0.0
    last_probe_gain: float = 0.0
    gain_ema: float = 0.15
    avg_tokens: float = 4000.0
    avg_duration_ms: float = 30_000.0
    selections: int = 0
    published_updates: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "BucketStats":
        return cls(
            bucket_id=str(raw["bucket_id"]),
            probe_pass_rate=float(raw["probe_pass_rate"]),
            last_probe_gain=float(raw["last_probe_gain"]),
            gain_ema=float(raw["gain_ema"]),
            avg_tokens=float(raw["avg_tokens"]),
            avg_duration_ms=float(raw["avg_duration_ms"]),
            selections=int(raw["selections"]),
            published_updates=int(raw["published_updates"]),
        )


@dataclass(frozen=True, slots=True)
class CurriculumRoundRecord:
    """Snapshot of sampling probabilities and outcomes for one curriculum round."""

    round_index: int
    mode: str
    probabilities: dict[str, float]
    sampled_task_ids: tuple[str, ...]
    bucket_counts: dict[str, int]
    probe_pass_before: float
    probe_pass_after: float
    published_skills: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class AdaptiveCurriculum:
    """Adjust task-bucket sampling probabilities using probe gain per unit cost."""

    def __init__(
        self,
        bucket_ids: tuple[str, ...],
        *,
        mode: str = "adaptive",
        min_prob: float = 0.08,
        temperature: float = 0.5,
        ema_alpha: float = 0.5,
        exploration_c: float = 0.35,
        seed: int = 42,
    ) -> None:
        if mode not in {"adaptive", "uniform"}:
            raise ValueError(f"不支持的课程模式：{mode!r}")
        if not bucket_ids:
            raise ValueError("课程任务桶不能为空。")
        self.mode = mode
        self.min_prob = min_prob
        self.temperature = temperature
        self.ema_alpha = ema_alpha
        self.exploration_c = exploration_c
        self.seed = seed
        self._rng = random.Random(seed)
        self.total_rounds = 0
        self.buckets: dict[str, BucketStats] = {bid: BucketStats(bid) for bid in sorted(set(bucket_ids))}
        self.history: list[CurriculumRoundRecord] = []

    def probabilities(self) -> dict[str, float]:
        keys = sorted(self.buckets)
        n = len(keys)
        if self.mode == "uniform":
            return {k: round(1.0 / n, 4) for k in keys}

        mean_tokens = sum(b.avg_tokens for b in self.buckets.values()) / n
        mean_tokens = max(mean_tokens, 1.0)
        total_sel = sum(b.selections for b in self.buckets.values()) + n

        raw_scores: dict[str, float] = {}
        for k in keys:
            b = self.buckets[k]
            headroom = max(0.05, 1.0 - b.probe_pass_rate)
            # Combine observed marginal probe gain with remaining failure headroom, penalized by relative cost.
            cost_factor = max(0.5, min(2.5, b.avg_tokens / mean_tokens))
            utility = (0.55 * max(0.0, b.gain_ema) + 0.45 * headroom) / cost_factor
            ucb_bonus = self.exploration_c * math.sqrt(math.log(total_sel + 1) / (b.selections + 1))
            raw_scores[k] = (utility + ucb_bonus) / max(self.temperature, 1e-3)

        max_score = max(raw_scores.values())
        exps = {k: math.exp(score - max_score) for k, score in raw_scores.items()}
        total_exp = sum(exps.values())
        floor = min(self.min_prob, 1.0 / n)
        free_mass = 1.0 - floor * n
        probs = {k: floor + free_mass * (exps[k] / total_exp) for k in keys}
        # Normalize cleanly.
        norm = sum(probs.values())
        return {k: round(v / norm, 4) for k, v in probs.items()}

    def sample_tasks(
        self,
        pool: tuple[BenchmarkTask, ...],
        *,
        batch_size: int,
        bucket_fn=lambda task: task.category,
    ) -> tuple[tuple[BenchmarkTask, ...], dict[str, int]]:
        """Sample a batch of tasks without replacement according to current bucket probabilities."""
        by_bucket: dict[str, list[BenchmarkTask]] = {k: [] for k in self.buckets}
        for task in pool:
            bid = bucket_fn(task)
            if bid in by_bucket:
                by_bucket[bid].append(task)

        probs = self.probabilities()
        chosen: list[BenchmarkTask] = []
        counts: dict[str, int] = {k: 0 for k in self.buckets}
        remaining = {k: list(v) for k, v in by_bucket.items() if v}

        while len(chosen) < batch_size and remaining:
            avail_keys = sorted(remaining)
            weights = [probs.get(k, 1.0 / len(avail_keys)) for k in avail_keys]
            picked_bucket = self._rng.choices(avail_keys, weights=weights, k=1)[0]
            task_idx = self._rng.randrange(len(remaining[picked_bucket]))
            task = remaining[picked_bucket].pop(task_idx)
            chosen.append(task)
            counts[picked_bucket] += 1
            self.buckets[picked_bucket].selections += 1
            if not remaining[picked_bucket]:
                del remaining[picked_bucket]

        return tuple(chosen), counts

    def update_from_probe(
        self,
        probe_by_bucket: dict[str, dict[str, float | int]],
        *,
        published_buckets: set[str] | None = None,
    ) -> None:
        """Update bucket probe pass rates, marginal gain EMA, and execution cost."""
        self.total_rounds += 1
        published_buckets = published_buckets or set()
        for bid, stats in probe_by_bucket.items():
            if bid not in self.buckets:
                continue
            bucket = self.buckets[bid]
            new_rate = float(stats.get("verifier_pass_rate", bucket.probe_pass_rate))
            gain = new_rate - bucket.probe_pass_rate if self.total_rounds > 1 else max(0.05, 1.0 - new_rate) * 0.2
            bucket.last_probe_gain = round(gain, 4)
            bucket.gain_ema = round(
                self.ema_alpha * max(0.0, gain) + (1.0 - self.ema_alpha) * bucket.gain_ema, 4,
            )
            bucket.probe_pass_rate = round(new_rate, 4)
            if "avg_tokens" in stats and float(stats["avg_tokens"]) > 0:
                bucket.avg_tokens = round(float(stats["avg_tokens"]), 1)
            if "avg_duration_ms" in stats and float(stats["avg_duration_ms"]) > 0:
                bucket.avg_duration_ms = round(float(stats["avg_duration_ms"]), 1)
            if bid in published_buckets:
                bucket.published_updates += 1

    def save(self, path: str | Path) -> None:
        payload = {
            "mode": self.mode,
            "seed": self.seed,
            "total_rounds": self.total_rounds,
            "probabilities": self.probabilities(),
            "buckets": {k: v.to_dict() for k, v in self.buckets.items()},
            "history": [item.to_dict() for item in self.history],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AdaptiveCurriculum":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        buckets = {k: BucketStats.from_dict(v) for k, v in raw["buckets"].items()}
        curriculum = cls(tuple(buckets), mode=str(raw["mode"]), seed=int(raw.get("seed", 42)))
        curriculum.total_rounds = int(raw.get("total_rounds", 0))
        curriculum.buckets = buckets
        return curriculum

"""RAM-aware scheduler for one-model-per-process local inference. Pure logic.

The problem: you serve several local LLMs, each pinned to its own process
(`mlx_lm.server`, a `llama.cpp` server, a vLLM instance…). One process holds
exactly one model, loaded for its whole lifetime. They all draw from a single
memory budget — brutally so on unified memory, where the GPU has no VRAM of its
own. So *something* has to decide which worker dies when a new model needs to be
resident. This module is that decision, and only that decision.

No I/O, no subprocess, no dependency beyond the standard library. The caller
applies the plans and supplies the measurements; the logic stays pure and
testable in microseconds.

Eviction rules
--------------
- Evict the least-recently-used **idle** worker (LRU).
- **Never** evict a worker with requests in flight (`inflight > 0`).
- `pinned` protects from *automatic* eviction only — `plan_ensure`, i.e. another
  model loading. A shared model should not be dropped from under its users
  because something else wanted room. It does **not** protect from:
    * `plan_reserve` — a reservation is an *explicit* demand ("free 50 GB for
      this job"), not incidental pressure. Making `pinned` opposable here made
      large jobs impossible: a 44 GB pinned model on an 80 GB budget leaves only
      36 GB after evicting everything else, so a 50 GB request could never be
      satisfied. Found the hard way, in production.
    * `plan_idle_unload` — a pinned worker idle for hours is not "resident and
      ready", it has been swapped out by the OS. Keeping it no longer honours the
      promise and still costs a fault-in on wake. Better to unload for real.
- If the model still does not fit after evicting, say so (`fits=False`) rather
  than evicting into the void beyond what is needed.

Anti-OOM guard
--------------
The budget is **virtual** (the sum of estimated footprints) and therefore blind
to memory taken outside the LLMs and to KV-cache spikes — which is exactly how an
OOM incident happens. Every `plan_*` accepts a real measurement
(`system_available_gb`) and a floor (`safety_floor_gb`): when supplied, admission
respects whichever bound is tighter. Passing `None` keeps the budget-only
behaviour, so adopting the guard breaks nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Threshold comparisons run on accumulated floats: `free` starts as
# budget − Σ est_ram_gb, then grows by est_ram_gb per eviction. Fractional
# footprints (8.3, 13.7, 0.7…) leave residue — 0.7 + 0.1 = 0.79999… — which a
# strict `>=` turns into a phantom "not enough RAM", or one eviction too many.
# 1e-6 absorbs the noise without hiding any real margin.
_EPS = 1e-6


@dataclass(frozen=True)
class ModelSpec:
    """Static definition of a servable model."""
    key: str                       # short alias used by callers
    model_id: str                  # full model id served by the worker
    port: int                      # port the worker listens on
    est_ram_gb: float              # estimated footprint (weights + KV + overhead)
    chat_template_args: str = ""   # JSON forwarded to the worker, if it takes any
    # True = protected from AUTOMATIC eviction only (`plan_ensure`). Does NOT
    # protect from `plan_reserve` (explicit demand) nor from the idle sweep
    # (`plan_idle_unload`). See "Eviction rules" in the module docstring.
    pinned: bool = False
    extra_args: tuple = ()         # additional worker arguments
    server_module: str = "mlx_lm.server"  # worker module; swap for your backend


@dataclass
class WorkerState:
    """Runtime state of a worker (mutated by the caller)."""
    spec: ModelSpec
    running: bool = False
    last_used: float = 0.0         # wall-clock timestamp of last use (drives LRU)
    inflight: int = 0              # in-flight requests (never evicted while > 0)
    adopted: bool = False          # pre-existing worker we detected rather than spawned
    pid: int | None = None         # process id (spawned OR adopted)


@dataclass
class Scheduler:
    """Owns the memory budget and the eviction decisions. Pure — no I/O."""
    budget_gb: float
    workers: dict[str, WorkerState] = field(default_factory=dict)

    @classmethod
    def from_specs(cls, specs: list[ModelSpec], budget_gb: float) -> "Scheduler":
        return cls(budget_gb=budget_gb,
                   workers={s.key: WorkerState(spec=s) for s in specs})

    # ── Measurements ─────────────────────────────────────────────────────────
    def resident_gb(self) -> float:
        return sum(w.spec.est_ram_gb for w in self.workers.values() if w.running)

    def free_gb(self) -> float:
        return self.budget_gb - self.resident_gb()

    def _evictable_lru(self, exclude_key: str | None = None, *,
                       include_pinned: bool = False) -> list[WorkerState]:
        """Evictable workers (running, nothing in flight), least-recently-used first.

        `include_pinned=True` ignores the `pinned` flag — reserved for the paths
        where it does not apply: an explicit reservation (`plan_reserve`) and the
        idle sweep (`plan_idle_unload`). The default, False, is automatic
        eviction (`plan_ensure`), which honours `pinned`.
        """
        cands = [
            w for w in self.workers.values()
            if w.running and w.inflight == 0 and w.spec.key != exclude_key
            and (include_pinned or not w.spec.pinned)
        ]
        return sorted(cands, key=lambda w: w.last_used)  # oldest use first

    @staticmethod
    def _effective_free(virt_free: float, system_available_gb: float | None,
                        safety_floor_gb: float) -> float:
        """Actually usable headroom = min(virtual budget, real RAM − floor).

        The virtual budget ignores memory taken outside the LLMs and KV spikes.
        When a real measurement is supplied the tighter bound wins: `need` may
        only be granted if real RAM stays at or above the floor afterwards.
        `system_available_gb=None` → budget-only, the historical behaviour.
        """
        if system_available_gb is None:
            return virt_free
        return min(virt_free, system_available_gb - safety_floor_gb)

    # ── Planning (pure decisions) ────────────────────────────────────────────
    def plan_to_free(self, need_gb: float, exclude_key: str | None = None, *,
                     system_available_gb: float | None = None,
                     safety_floor_gb: float = 0.0,
                     include_pinned: bool = False
                     ) -> tuple[list[WorkerState], bool]:
        """Workers to evict (LRU order) to reach `need_gb` of free memory.

        Returns (to_evict, reached). Evicts the strict minimum. When
        `system_available_gb` is given, admission also respects real memory: each
        eviction returns roughly `est_ram_gb` of real RAM, and the returned flag
        is true only if the real bound covers `need_gb` (see `_effective_free`).
        """
        virt_free = self.free_gb()
        avail = system_available_gb  # local copy, mutated as we evict (or None)
        evict: list[WorkerState] = []
        if self._effective_free(virt_free, avail, safety_floor_gb) + _EPS >= need_gb:
            return evict, True
        for w in self._evictable_lru(exclude_key=exclude_key, include_pinned=include_pinned):
            evict.append(w)
            virt_free += w.spec.est_ram_gb
            if avail is not None:
                avail += w.spec.est_ram_gb   # killing a worker returns REAL RAM too
            if self._effective_free(virt_free, avail, safety_floor_gb) + _EPS >= need_gb:
                return evict, True
        return evict, self._effective_free(virt_free, avail, safety_floor_gb) + _EPS >= need_gb

    def plan_ensure(self, key: str, *, system_available_gb: float | None = None,
                    safety_floor_gb: float = 0.0) -> tuple[list[WorkerState], bool]:
        """Plan to make model `key` resident. Returns (to_evict, fits)."""
        w = self.workers[key]
        if w.running:
            return [], True
        return self.plan_to_free(w.spec.est_ram_gb, exclude_key=key,
                                 system_available_gb=system_available_gb,
                                 safety_floor_gb=safety_floor_gb)

    def plan_reserve(self, gb: float, *, system_available_gb: float | None = None,
                     safety_floor_gb: float = 0.0) -> tuple[list[WorkerState], bool]:
        """Plan to free at least `gb` for an external job (audio, video, batch…).

        `include_pinned=True`: a reservation is an explicit request from the
        caller, not incidental pressure — it MUST be able to evict a pinned
        model. With `pinned` opposable here, a large job was refused with no
        recourse. The caller stays protected by the returned flag: this never
        lies about how much was actually freed.
        """
        return self.plan_to_free(gb, exclude_key=None,
                                 system_available_gb=system_available_gb,
                                 safety_floor_gb=safety_floor_gb,
                                 include_pinned=True)

    # ── Idle unloading (TTL) ─────────────────────────────────────────────────
    @staticmethod
    def is_unloadable_idle(w: WorkerState, now: float, ttl_s: float) -> bool:
        """May this worker be unloaded for inactivity right now? Complete predicate.

        `pinned` is not opposable here: a pinned worker idle for hours is no
        longer "resident and ready" — the OS has swapped its pages out and it
        will pay a fault-in on wake anyway. Keeping it no longer honours the
        promise and wastes the budget.

        Deliberately self-contained (it re-tests running/inflight instead of
        trusting `_evictable_lru`) so an idle sweep can RE-VALIDATE each
        candidate immediately before killing it. Without that, the `await` of a
        previous stop lets the event loop run, and a fast-path `ensure()` can
        wake a worker already scheduled for death — you would kill a worker that
        is now serving.

        `last_used > 0`: a running worker with no timestamp violates the
        invariant (every path stamps it). Refuse to unload on the strength of a
        0 that means "unknown", not "idle since 1970".
        """
        if ttl_s <= 0:                     # TTL disabled
            return False
        if not (w.running and w.inflight == 0):
            return False
        return w.last_used > 0.0 and (now - w.last_used) >= ttl_s

    def plan_idle_unload(self, now: float, ttl_s: float) -> list[WorkerState]:
        """Workers idle for at least `ttl_s` (LRU first). Pure.

        Complements `plan_to_free`, which only evicts under the pressure of
        another model loading. As long as you use models that fit together that
        pressure never arrives — a loaded worker stayed loaded forever and ended
        up swapped out by the OS. `now` is wall-clock, consistent with
        `last_used`.
        """
        return [w for w in self._evictable_lru(include_pinned=True)
                if self.is_unloadable_idle(w, now, ttl_s)]

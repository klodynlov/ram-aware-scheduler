"""Tests for the RAM scheduler (pure LRU / budget eviction logic)."""
from ram_scheduler import ModelSpec, Scheduler


def _sched(budget=90.0):
    brain = ModelSpec("brain", "id/brain", 8080, 40, pinned=True)
    coder = ModelSpec("coder", "id/coder", 8083, 34)
    big = ModelSpec("big", "id/big", 8099, 50)
    s = Scheduler.from_specs([brain, coder, big], budget_gb=budget)
    s.workers["brain"].running = True
    s.workers["brain"].last_used = 100.0
    s.workers["coder"].running = True
    s.workers["coder"].last_used = 50.0
    return s


def test_accounting():
    s = _sched()
    assert s.resident_gb() == 74          # brain 40 + coder 34
    assert s.free_gb() == 16              # 90 - 74


def test_ensure_already_running_no_evict():
    s = _sched()
    evict, fits = s.plan_ensure("coder")
    assert fits and evict == []


def test_ensure_cold_evicts_lru_not_pinned():
    s = _sched()
    evict, fits = s.plan_ensure("big")    # besoin 50, libre 16
    assert fits
    assert [w.spec.key for w in evict] == ["coder"]   # coder evicted, pinned brain never


def test_pinned_never_evicted_even_if_oldest():
    s = _sched()
    s.workers["brain"].last_used = 1.0    # brain le plus ancien…
    s.workers["coder"].last_used = 100.0
    evict, fits = s.plan_ensure("big")
    assert [w.spec.key for w in evict] == ["coder"]   # …but pinned, so coder goes instead


def test_inflight_not_evictable():
    s = _sched()
    s.workers["coder"].inflight = 1
    evict, fits = s.plan_ensure("big")    # nothing evictable (coder in flight, brain pinned)
    assert not fits and evict == []


def test_lru_picks_oldest_first():
    s = _sched(budget=90.0)
    # 3 evictable workers; the 10 GB one is older than the 34 GB one
    s.workers["big"].running = True       # reuse 'big' as a third resident worker
    s.workers["coder"].last_used = 50.0
    s.workers["big"].last_used = 10.0     # plus ancien
    # resident = 40+34+50 = 124 > budget, so plan_to_free(5) must evict the LRU one
    evict, _ = s.plan_to_free(5.0)
    assert evict[0].spec.key == "big"


def test_reserve_frees_enough_or_reports_false():
    s = _sched()
    evict, ok = s.plan_reserve(30)        # 16 free, evict coder (34), reach 50
    assert ok and [w.spec.key for w in evict] == ["coder"]

    s2 = _sched()
    evict2, ok2 = s2.plan_reserve(200)    # 90 de budget total : hors d'atteinte
    assert not ok2


def test_reserve_may_evict_pinned_explicit_demand():
    """SEMANTIC CHANGE: `pinned` no longer protects against `reserve`.
    Before, reserve(60) returned satisfied=False — the pinned 40 GB model was
    untouchable, so no large job could ever run. A reservation
    est une demande EXPLICITE, pas une pression subie."""
    s = _sched()
    s.workers["brain"].last_used = 100.0   # brain more recent than coder, so it is second in LRU order
    evict, ok = s.plan_reserve(60)         # coder (34) → 50 < 60 → il FAUT le brain
    assert ok
    assert [w.spec.key for w in evict] == ["coder", "brain"]   # LRU d'abord, puis pinned


def test_ensure_still_protects_pinned():
    """The other half: AUTOMATIC eviction still honours `pinned`.
    Loading a model must not drop a shared one from under its users."""
    s = _sched()
    s.workers["brain"].last_used = 1.0     # brain le plus ancien → LRU le choisirait
    evict, _ = s.plan_ensure("big")
    assert [w.spec.key for w in evict] == ["coder"]   # pinned model spared


# ── Real-RAM guard (anti-OOM) ────────────────────────────────────────────────
# `system_available_gb` is supplied by the caller. The tighter of the two bounds
# wins: virtual budget vs real RAM − floor. None = budget-only.

def test_guardrail_none_is_virtual_only():
    """system_available_gb=None keeps the historical behaviour untouched."""
    s = _sched()
    evict, fits = s.plan_ensure("big", system_available_gb=None, safety_floor_gb=12)
    assert fits and [w.spec.key for w in evict] == ["coder"]   # comme test_ensure_cold_*


def test_guardrail_refuses_when_real_ram_low():
    """The virtual budget says it fits (evict coder, 50 free ≥ 50) but REAL RAM is
    too low and nothing more is evictable, so admission is refused."""
    s = _sched()
    # real 20 GB, floor 12 → 8 usable; evicting coder returns 34 → 54 real, 42 net < 50.
    evict, fits = s.plan_ensure("big", system_available_gb=20, safety_floor_gb=12)
    assert not fits
    assert [w.spec.key for w in evict] == ["coder"]   # evicted the only candidate, still not enough


def test_guardrail_forces_eviction_virtual_wouldnt():
    """Plenty of virtual budget (nothing would be evicted) but real RAM forces the
    LRU idle worker out."""
    brain = ModelSpec("brain", "id/brain", 8080, 40, pinned=True)
    coder = ModelSpec("coder", "id/coder", 8083, 34)
    big = ModelSpec("big", "id/big", 8099, 50)
    s = Scheduler.from_specs([brain, coder, big], budget_gb=300)  # virtuel jamais contraignant
    s.workers["brain"].running = True
    s.workers["brain"].last_used = 100.0
    s.workers["coder"].running = True
    s.workers["coder"].last_used = 50.0
    # virt_free = 300-74 = 226 (≥50, would evict nothing). Real 55, floor 12 → 43 < 50.
    evict, fits = s.plan_ensure("big", system_available_gb=55, safety_floor_gb=12)
    assert fits and [w.spec.key for w in evict] == ["coder"]


def test_guardrail_running_model_not_regated():
    """An ALREADY resident model is never re-gated (fast path)."""
    s = _sched()
    evict, fits = s.plan_ensure("coder", system_available_gb=1, safety_floor_gb=12)
    assert fits and evict == []   # coder is running, so fine even with real RAM ~0


def test_guardrail_reserve_real_pressure_forces_eviction():
    """plan_reserve: wide virtual budget but low real RAM still evicts for the job."""
    brain = ModelSpec("brain", "id/brain", 8080, 40, pinned=True)
    coder = ModelSpec("coder", "id/coder", 8083, 34)
    s = Scheduler.from_specs([brain, coder], budget_gb=300)
    s.workers["brain"].running = True
    s.workers["brain"].last_used = 100.0
    s.workers["coder"].running = True
    s.workers["coder"].last_used = 50.0
    # virt_free 226 ≥ 50 (would evict nothing); real 55 − floor 12 = 43 < 50 → evict coder.
    evict, ok = s.plan_reserve(50, system_available_gb=55, safety_floor_gb=12)
    assert ok and [w.spec.key for w in evict] == ["coder"]


# ── Idle unloading (TTL sweep) ───────────────────────────────────────────────
# _sched() : brain pinned last_used=100, coder last_used=50. TTL 30 → « maintenant »
# = 100 rend coder inactif depuis 50 s (>= 30) et brain depuis 0 s.

def test_idle_unload_plans_stale_worker():
    s = _sched()
    assert [w.spec.key for w in s.plan_idle_unload(now=100.0, ttl_s=30)] == ["coder"]


def test_idle_unload_skips_fresh_worker():
    s = _sched()
    assert s.plan_idle_unload(now=100.0, ttl_s=60) == []   # coder idle 50 s < 60


def test_idle_unload_sweeps_pinned_too():
    """SEMANTIC CHANGE: the sweep also collects a pinned worker.
    A pinned worker idle for hours is not "resident and ready" — the OS swapped
    its pages out and it pays a fault-in on wake anyway. Keeping it no longer
    plus sa promesse ET gaspille la RAM."""
    s = _sched()
    s.workers["brain"].last_used = 0.1        # pinned AND oldest, so swept first
    assert [w.spec.key for w in s.plan_idle_unload(now=1e6, ttl_s=30)] == ["brain", "coder"]


def test_idle_unload_still_spares_inflight_pinned():
    """Decoupling must not open the door to killing a worker that IS serving:
    `inflight` reste opposable, pinned ou pas."""
    s = _sched()
    s.workers["brain"].last_used = 0.1
    s.workers["brain"].inflight = 1
    assert [w.spec.key for w in s.plan_idle_unload(now=1e6, ttl_s=30)] == ["coder"]


def test_idle_unload_skips_inflight():
    s = _sched()
    s.workers["brain"].running = False        # parked: isolates the `inflight` guard
    s.workers["coder"].inflight = 1
    assert s.plan_idle_unload(now=1e6, ttl_s=30) == []


def test_idle_unload_skips_stopped_worker():
    s = _sched()
    s.workers["brain"].running = False        # parked: isolates the `running` guard
    s.workers["coder"].running = False
    assert s.plan_idle_unload(now=1e6, ttl_s=30) == []


def test_idle_unload_disabled_when_ttl_zero():
    s = _sched()
    assert s.plan_idle_unload(now=1e6, ttl_s=0) == []      # 0 = OFF, however idle
    assert s.plan_idle_unload(now=1e6, ttl_s=-1) == []


def test_idle_unload_ignores_unstamped_last_used():
    """last_used=0 on a running worker is a violated invariant ("unknown"), not
    "idle since 1970": never unload on the strength of that 0."""
    s = _sched()
    s.workers["brain"].running = False        # parked: isolates the `last_used` guard
    s.workers["coder"].last_used = 0.0
    assert s.plan_idle_unload(now=1e6, ttl_s=30) == []


def test_idle_unload_lru_order():
    s = _sched()
    s.workers["big"].running = True
    s.workers["big"].last_used = 10.0         # plus ancien que coder (50), brain (100)
    # Pure LRU: the pinned worker is swept like the rest, simply last because it
    # is the most recently used.
    assert [w.spec.key for w in s.plan_idle_unload(now=1e6, ttl_s=30)] \
        == ["big", "coder", "brain"]


def test_is_unloadable_idle_is_self_contained():
    """The re-validation predicate does NOT assume a pre-filtered candidate: on its
    own it must reject an in-flight or stopped worker (the sweep calls it again after an
    await). Il n'oppose PAS `pinned` — le sweep balaie aussi le brain."""
    s = _sched()
    brain, coder = s.workers["brain"], s.workers["coder"]
    assert s.is_unloadable_idle(coder, now=1e6, ttl_s=30)
    assert s.is_unloadable_idle(brain, now=1e6, ttl_s=30)          # pinned mais inactif
    coder.inflight = 1
    assert not s.is_unloadable_idle(coder, now=1e6, ttl_s=30)      # woken in the meantime
    brain.running = False
    assert not s.is_unloadable_idle(brain, now=1e6, ttl_s=30)      # already stopped

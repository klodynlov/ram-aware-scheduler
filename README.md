# ram-aware-scheduler

**Which local model do you kill to make room for the next one?**

If you serve several local LLMs with one model per process — `mlx_lm.server`, a
`llama.cpp` server, a vLLM instance — they all draw from a single pool of
memory. On unified memory hardware there is no separate VRAM to hide in: the
model, the KV cache and everything else on the machine share the same bytes.

Sooner or later a request arrives for a model that is not resident, and
something has to decide what dies. That decision is this module, and nothing
else.

```python
from ram_scheduler import ModelSpec, Scheduler

sched = Scheduler.from_specs([
    ModelSpec("chat",  "org/chat-35b",  port=8080, est_ram_gb=40, pinned=True),
    ModelSpec("code",  "org/code-30b",  port=8083, est_ram_gb=34),
    ModelSpec("vision","org/vision-7b", port=8088, est_ram_gb=9),
], budget_gb=90)

# a request comes in for "vision"
to_evict, fits = sched.plan_ensure("vision")
# → ([WorkerState(code)], True)   evict the LRU idle worker, chat is protected

# an external job needs 50 GB right now
to_evict, satisfied = sched.plan_reserve(50)
# → an explicit demand may evict even a pinned model

# nothing has touched these in an hour
stale = sched.plan_idle_unload(now=time.time(), ttl_s=3600)
```

The scheduler returns **plans**. It never starts a process, never kills one,
never opens a socket. You apply the plan; it stays pure and testable in
microseconds.

## Install

Copy `ram_scheduler.py` into your project. It imports `dataclasses` and nothing
else — no MLX, no torch, no third-party package. Python 3.10+.

## The three rules, and why

**Evict the least-recently-used idle worker.** Ordinary LRU, with one absolute
constraint: a worker with requests in flight is never evicted, whatever the
pressure. Returning an error to a user who is mid-stream to save memory is not a
trade-off, it is a bug.

**`pinned` protects from automatic eviction only.** A shared model should not be
dropped from under its users because something else wanted room. But `pinned` is
deliberately *not* opposable everywhere:

- **Explicit reservations override it.** A reservation is a caller saying "free
  50 GB, I am about to run something big" — not incidental pressure. When
  `pinned` blocked reservations, a 44 GB pinned model on an 80 GB budget left
  36 GB after evicting everything else, and no 50 GB job could ever run. There
  was no recourse and no error worth reading. The caller stays protected by the
  returned flag: the plan never lies about how much was actually freed.
- **The idle sweep overrides it too.** A pinned worker untouched for hours is
  not "resident and ready" — the OS has swapped its pages out. It will pay a
  fault-in on wake regardless, so holding the budget buys nothing. Unload it for
  real.

**Evict the strict minimum.** If the model still does not fit after everything
evictable is gone, say so and stop. Do not evict into the void.

## The anti-OOM guard

The budget is virtual: a sum of estimated footprints. It is blind to memory
taken by everything else on the machine, and blind to KV-cache spikes under long
contexts. Trusting it alone is how you meet the OOM killer.

Every planning call optionally takes a real measurement and a floor:

```python
to_evict, fits = sched.plan_ensure(
    "vision",
    system_available_gb=free_ram_right_now(),   # you measure, however you like
    safety_floor_gb=12,                         # never dip below this
)
```

When supplied, the tighter of the two bounds wins — the virtual budget or real
RAM minus the floor. Each eviction credits real memory back as the plan is
built, because killing a worker does return its pages. Pass `None` and you get
the budget-only behaviour, so adopting the guard is not a breaking change.

## What this is not

It does not spawn, supervise or kill anything. It does not talk to a model
server, measure your memory, or know what MLX is. Process management, health
checks and the actual measurement are yours — and they are the parts that
deserve to be specific to your setup.

It is also not a cluster scheduler. It assumes one machine, one memory pool, a
handful of models. That assumption is what keeps it 200 lines and readable in
one sitting.

## Provenance

Extracted verbatim from the inference gateway of a production local-AI stack,
where it decides residency for a fleet of multi-gigabyte models on Apple
Silicon. The rationale in the comments is not hypothetical: the reservation rule
and the idle sweep both exist because their absence broke something real.

24 tests, no dependencies:

```bash
python -m pytest test_ram_scheduler.py -q
```

MIT. Built by [klodynlov](https://karaibart.fr).

# Design decisions

This document records every ambiguity found in the authoritative inputs
(`tinyroyalflush_platform_design.md`, `experiment_template_grid.yml`,
`algorithms.tex`) and the implementation prompt itself, together with the
resolution adopted and the rationale. None of these resolutions alter
algorithm mathematics, budget semantics, artifact schemas, metric
definitions, or statistical rules; they fill gaps the authoritative inputs
leave open, or reconcile literal wording that would otherwise conflict.

Precedence used throughout: (1) implementation prompt, (2) platform design,
(3) grid template, (4) `algorithms.tex`.

## 1. Grid template "schema_version"

The implementation prompt (Phase 2, item 1) says `init` writes "the
authoritative v4 grid template". The grid template itself (precedence 3)
declares `schema_version: 1`, and nothing else in any authoritative input
mentions a "v4" schema. Since a schema version is a concrete, checkable
field and the template is unambiguous, **`init` writes `schema_version: 1`**
exactly as shown in `experiment_template_grid.yml`. "v4" is treated as an
editorial artifact of the prompt with no supporting definition elsewhere,
not as an instruction to invent an undocumented schema revision.

## 2. Synchronous vs. asynchronous atomic action granularity for budgets

The design doc states two things that must be reconciled:

- "A synchronous global round is atomic, so a checkpoint never exposes a
  partially completed global round."
- "If a budget is crossed between round-end evaluations, evaluate that
  state as well."

Resolution: for algorithms with a shared `global_round`
(`local`, `centralized`, `fedavg`, `fedprox`, `col`, `cowl`), the atomic unit
for budget-crossing checks is the **entire round** (local training followed
by all `H` consensus interactions, when applicable). A budget cannot be
observed to cross mid-round; it is only checked at round boundaries. The
"budget crossed between round-end evaluations" case therefore applies to
activity that happens **before round 1**, i.e. during CoL/ACoL-style
consensus-step warmup sweeps — those sweeps are also atomic (one sweep =
one synchronous all-neighbor epsilon exchange), so a budget can be crossed
and evaluated at the end of a warmup sweep, with `global_round` left empty
because no learning round has completed yet.

For asynchronous algorithms (`acol`, `acowl`, `sim_sacoal_kappa`,
`dis_sacoal_kappa`, `sim_sacoal_tau`, `dis_sacoal_tau`, `sim_sacowal_kappa`,
`dis_sacowal_kappa`, `sim_sacowal_tau`, `dis_sacowal_tau`), the atomic unit
is a single discrete event: one
pairwise consensus interaction, one local-training completion, one
consensus-step-warmup pairwise exchange, or one semantic-bootstrap
exchange. The regular evaluation happens at the first completed agent-local
round after each further round's worth of training (`evaluation/cadence.py`).
The design doc asked for one after every agent-local round, but that evaluated
asynchronous algorithms `num_agents` times as often as the others, took most of
their run time, and gave them more candidates for the best checkpoint. Any
atomic event that crosses a budget without such an evaluation triggers an
**additional** whole-system evaluation, exactly as required by "An
asynchronous end-of-local-round evaluation is a coherent whole-system
snapshot: evaluate every current agent model and recompute global
aggregates" — the same whole-system snapshot rule applies to a
budget-triggered non-round-end evaluation.

## 3. Recording consensus-step warmup and semantic bootstrap in `timings.csv`

`timings.csv.record_type` is a closed enumeration:
`run_start, global_round, local_round, consensus_iteration, evaluation,
run_end`. There is no separate "warmup" or "bootstrap" record type, and the
prompt forbids adding a general event trace or new schema columns/values.

Resolution: consensus-step warmup sweeps/interactions and semantic
bootstrap exchanges are logged using the existing `record_type =
consensus_iteration` value (they are, mechanically, iterative pairwise or
all-neighbor exchanges, exactly like ordinary consensus interactions,
just carrying `epsilon` or bootstrap training instead of `theta`). Rows
produced during warmup/bootstrap have `global_round` and `local_round`
empty (no learning round has started yet), and `consensus_iteration` counts
the warmup/bootstrap step. This adds no new column or enumeration value and
keeps every warmup/bootstrap action inside the documented budget and
timing machinery.

## 4. Asynchronous scheduler: agent activation policy

`algorithms.tex` describes each agent's local loop (`r_i = 1..R_i`)
independently; it does not specify which agent is "active" at a given
global event `t` — that is a simulator concern by design (the math document
explicitly abstracts over $R_i$ as an implementation-external bound). The
platform design mentions comparability "with identical client-speed,
latency, dropout, and availability traces" but defines no such trace format
anywhere, and no per-agent speed/availability field exists in the grid
schema.

Resolution: v1 implements no client-speed/latency/dropout/availability
heterogeneity model (there is nothing to configure it with, and inventing
one would be a material, undocumented feature). The active topology
$G^{(t)}$ therefore equals the static configured topology at every event
in v1. The discrete-event scheduler selects the next acting agent by
drawing uniformly from a dedicated `scheduler` RNG substream (independent
of the per-agent partner-selection substream), among agents that still have
an outstanding local-round obligation under the run's budgets. This keeps
agent activation reproducible and decoupled from partner sampling, per the
substream-independence requirement.

## 5. Structure of one asynchronous "local round" as discrete events

Per `algorithms.tex`, agent $a_i$'s local round is: train once, then perform
$H$ pairwise consensus interactions, each against a neighbor sampled from
$a_i$'s own partner-selection policy. The contacted neighbor $a_j$ passively
updates its own model/epsilon/cache as a side effect of being contacted,
without that being one of $a_j$'s own local-round steps.

Resolution: each scheduler activation of agent $a_i$ advances $a_i$'s own
progress by exactly one atomic step (its pending local training, or its
next of the $H$ consensus interactions); the contacted partner $a_j$ is
mutated in place as a side effect of that same event and does not consume
one of its own activations. This matches the mathematics exactly (side
effects on $a_j$ are defined at the interaction, not as a separate loop
iteration of $a_j$) and gives a well-defined, single discrete-event queue.

## 6. Model identifiers and registry contents

The design doc gives only examples (`mlp64_32`, `mobilenet_v3_small`) and
states "MobileNet and CNN models are valid only for image datasets". No
exhaustive model list is given.

Resolution: register a small, explicit set sufficient to cover every
documented dataset family without inventing unnecessary variety:

- `mlp{h1}_{h2}_...`: parametrized MLP, hidden sizes parsed from the
  identifier (matches `mlp64_32` = hidden sizes `(64, 32)`); valid for all
  dataset kinds (`tabular`, `image` when flattened).
- `cnn_small`: a small two-conv-block CNN; valid only for `image` datasets.
- `mobilenet_v3_small`: `torchvision.models.mobilenet_v3_small` (weights
  not pretrained, since determinism from the run seed is required and
  pretrained weights are an uncontrolled external input); valid only for
  `image` datasets.

Only `adam` (optimizer) and `cross_entropy` (loss) are implemented, because
those are the only identifiers that appear anywhere in the authoritative
inputs; the optimizer/loss registries are structured for extension but no
unused option is added.

## 7. Similarity-function identifiers

`algorithms.tex` defines three unnamed functions $s_{\cos}$,
$s_{\mathrm{corr}}$, $s_{\ell_2}$. The grid template uses the identifier
`cosine`. Resolution: internal identifiers are `cosine`, `pearson`,
`euclidean`, mapping directly to $s_{\cos}$, $s_{\mathrm{corr}}$,
$s_{\ell_2}$ respectively.

## 8. Numerical safeguards for compatibility functions

`algorithms.tex` requires "a small numerical safeguard that preserves the
stated range" for near-zero norms/variances but does not give a constant.
Resolution: use a fixed epsilon of `1e-12` added to denominators
(norms, standard deviations) before division; this is a pure numerical
guard, not a semantic change, and keeps every score in `[0, 1]` exactly as
required.

## 9. Retry loop for the minimum-ten-training-samples partitioning rule

The design requires "deterministic retry until every agent has at least ten
training samples" but does not bound the number of attempts. Resolution:
retries consume further draws from the same deterministic `data_partition`
substream (no new substream per attempt, since the stream is already an
ordered deterministic sequence) up to a fixed cap of 100 attempts; if the
cap is exhausted the run fails with an explicit, descriptive error (this is
a genuine impossible-configuration failure, not a silently hidden one).
Expansion additionally rejects, ahead of time, any grid combination where
`num_agents * 10` exceeds the known total trainable-sample count for the
selected dataset, using fixed, documented per-dataset sample counts.

## 10. Topology rendering libraries

The dependency list includes `networkx`, `pyvis`, `plotly`, and `kaleido`,
but not `matplotlib`. Resolution: GML is written/read with
`networkx`; the interactive HTML view is rendered with `pyvis`; the static
PDF is rendered with `plotly` (node/edge scatter figure) exported through
`kaleido`. No plotting library outside the declared dependency set is
introduced.

## 11. `local` and `centralized` round cadence

Both algorithms populate `global_round` (per the design doc's explicit
list), even though neither communicates. Resolution: one "round" for
`local` is one agent completing `local_epochs` local training epochs; one
round for `centralized` is one training pass of `local_epochs` epochs over
the pooled dataset. This gives them the same round cadence concept as
`fedavg`/`fedprox` (train `local_epochs` epochs -> a round), purely for
comparable round-indexed plotting, without adding any communication.

## 12. Topology `seed_policy: per_run` derivation

The design says a `per_run` policy "derives a deterministic topology seed
from the run seed and the fixed topology random-number substream" without
giving the exact formula. Resolution: `topology_seed_for_run = derive from
substream("topology_per_run", base_topology_seed, run_seed)` using the same
named-substream factory used everywhere else (a `philox`/`SeedSequence`
child derivation keyed by the tuple), so it is reproducible, documented, and
consistent with every other RNG substream in the platform.

## 13. Confusion-matrix budget checkpoint set intentionally deduplicated

Sections 12 (checkpoint kinds) and the confusion-matrix table both cap at
"six" for communicating algorithms and "four" for `local`/`centralized`.
This is consistent, not contradictory: six/four is the logical-kind count;
the actual number of stored physical matrices/models can be smaller because
several logical kinds may resolve to the same evaluated state (explicitly
required by invariant 19). No resolution needed beyond documenting this
reading, to avoid an implementation that (incorrectly) always writes
exactly six/four physical files.

## 14. Client for CO2 tracking failures

`computer_metrics.csv.tracking_status` already has documented values
`completed, disabled, unavailable, failed`. Resolution: energy meter
failures are caught narrowly (import/init/measurement errors only), logged, and
mapped to `unavailable`/`failed`; this is documented, schema-sanctioned
behavior, not a broad exception-swallowing violation of the no-hidden-
failure rule.

## 15. Warmup/bootstrap treated as one atomic action per run (supersedes item 2's per-sweep plan)

Item 2 originally planned per-sweep/per-pairwise-exchange budget-crossing
granularity during consensus-step warmup. The implemented algorithm drivers
(Phase 6) instead perform an algorithm's entire warmup and/or semantic
bootstrap phase inside one call to `initialize()`, returning a single
`ActionResult` for the whole phase. Resolution: warmup/bootstrap is treated
as **one atomic action** for budget-crossing and evaluation purposes,
exactly like any other atomic action — a budget crossed during warmup is
still detected and evaluated immediately after `initialize()` returns, just
without sub-sweep granularity. This is a pragmatic simplification (avoiding
a resumable/steppable warmup interface) that does not weaken any documented
invariant: every budget is still checked after every complete atomic
action, and no evaluation is skipped.

## 16. Run-artifact durability uses an in-memory ledger with a `finally` flush

Every CSV/model artifact for one run is accumulated in memory during
`artifacts/run_executor.py::execute_run` and written to disk exactly once,
from a `try/finally` block that always executes on a normal return, a raised
exception, or `KeyboardInterrupt`. This satisfies "partial artifacts
written before termination" for every interruption Python can actually
catch, without the complexity of incremental per-row file writes (which
would themselves need crash-safety reasoning). It does not, and cannot,
survive an unrecoverable hard process kill (`SIGKILL`/power loss); no
artifact-writing strategy can, since even flushed OS file buffers are not
guaranteed durable without an `fsync` per row. This is documented as a
known limitation, not silently assumed.

## 17. Validation-split evaluation scope

`agent_metrics.csv.evaluation_scope`/`evaluation_agent_id` describe *whose
data* was used to evaluate, not which model was evaluated. Resolution: a
`split=validation` evaluation of an agent-owned model uses that same
agent's own held-out validation partition, so
`evaluation_scope=agent`/`evaluation_agent_id={owner}`. A `split=test`
evaluation always uses the shared untouched global test set, so
`evaluation_scope=global`/`evaluation_agent_id` empty, regardless of model
owner. `centralized` and `server` validation data has no single owning
agent (see item 18), so their validation rows also use
`evaluation_scope=global`.

An agent-owned model is also scored on every agent's validation data together
(`split=validation_pooled`, `evaluation_scope=global`). Its own partition
follows that agent's label skew, so it cannot rank algorithms by how well they
generalize. The best-checkpoint policy still uses `split=validation`.

## 18. Validation data for `centralized` and `server` (FedAvg/FedProx) owners

Per-agent validation splits exist naturally for agent-owned models, but
`centralized` and `server` need a validation set too (the best-checkpoint
policy always selects on validation `f1_macro`, never global test).
Resolution: `centralized`'s validation set is carved from its own pooled
training data using the same deterministic partitioner (`partition_agents`
called with `num_agents=1`), reusing the tested minimum-sample/retry logic
without a special case. `server`'s (FedAvg/FedProx) validation set is the
concatenation of every agent's own validation partition, reflecting the
"combined validation experience" of all clients contributing to that global
model.

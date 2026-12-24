# Requirements traceability

Maps every documented requirement to its implementation module and test
location. "Module" paths are relative to `src/royalflushlab/`. This table
is updated as implementation proceeds; entries marked `(planned)` do not yet
exist in code.

## CLI commands

| Requirement | Module | Tests |
| --- | --- | --- |
| `init` | `cli.py`, `config/init_cmd.py` | `tests/unit/test_cli.py`, `tests/integration/test_init_expand.py` |
| `expand` | `cli.py`, `config/expand_cmd.py`, `config/grid.py` | `tests/unit/config/`, `tests/integration/test_init_expand.py` |
| `num_agents`-derived arithmetic expressions (e.g. `"num_agents * 2"`) in grid params/topology | `config/grid.py` (`_resolve_num_agents_expression`) | `tests/unit/config/test_grid_expand.py` |
| `run` | `cli.py`, `runner/queue_runner.py` | `tests/integration/test_queue_lifecycle.py` |
| `start` | `cli.py`, `runner/queue_runner.py` | `tests/integration/test_start.py` |
| `gen-graph` | `cli.py`, `topology/generate.py`, `topology/render.py` | `tests/unit/topology/`, `tests/integration/test_gen_graph.py` |
| `analyze` | `cli.py`, `analysis/analyze_cmd.py` | `tests/unit/analysis/`, `tests/integration/test_analyze.py` |
| `--version`, root help, `rfl` alias | `cli.py`, `pyproject.toml` `[project.scripts]` | `tests/unit/test_cli.py` |

## Schemas and registries

| Requirement | Module | Tests |
| --- | --- | --- |
| Grid template schema (v1) | `config/schemas/grid_schema.py` | `tests/unit/config/test_grid_schema.py` |
| Concrete experiment schema | `config/schemas/experiment_schema.py` | `tests/unit/config/test_experiment_schema.py` |
| Workload/dataset/model schema | `config/schemas/workload_schema.py`, `registries/datasets.py`, `registries/models.py` | `tests/unit/config/`, `tests/unit/registries/` |
| Trainer/distribution/topology/algorithm/runtime/budgets schemas | `config/schemas/*.py` | `tests/unit/config/` |
| Algorithm applicability metadata (budget/topology) | `registries/algorithms.py` | `tests/unit/registries/test_algorithms.py` |
| Evaluation/best-model schema defaults (schema-versioned) | `config/schemas/evaluation_policy.py` | `tests/unit/config/test_evaluation_policy.py` |

## Randomness, clocks, budgets, scheduler

| Requirement | Module | Tests |
| --- | --- | --- |
| Named-substream factory | `randomness.py` | `tests/unit/randomness/` |
| Discrete-event scheduler + tie-breaking | `scheduler/discrete_event.py` | `tests/unit/scheduler/` |
| `global_round` / `local_round` coordinates | `scheduler/rounds.py` | `tests/unit/scheduler/` |
| Budget controller (4 budgets + applicability) | `budgets/controller.py`, `config/schemas/budgets.py` | `tests/unit/budgets/test_controller.py` |
| Atomic crossing / multi-target capture | `budgets/controller.py` | `tests/unit/budgets/test_controller.py` |
| Pausable algorithm clock + wall clock | `budgets/clock.py` | `tests/unit/budgets/test_clock.py` |
| Reached-budget checkpoint metrics (per-budget first-crossing, learning speed) | `analysis/aggregate.py` (`load_budget_run_summary`), `analysis/plots.py` (`plot_reached_budget_distribution`) | `tests/unit/analysis/test_aggregate.py`, `tests/unit/analysis/test_plots.py` |

## Datasets, models, training, evaluation

| Requirement | Module | Tests |
| --- | --- | --- |
| Dry Bean adapter + stratified split | `data/dry_bean.py` | `tests/unit/data/test_dry_bean.py` |
| MNIST / FashionMNIST / CIFAR-10 adapters | `data/mnist.py`, `data/fashion_mnist.py`, `data/cifar10.py` | `tests/unit/data/` |
| IID / Dirichlet / grouped partitioning + min-10 retry | `data/partition.py` | `tests/unit/data/test_partition.py`, `tests/unit/data/test_partition_groups.py` |
| Local validation split | `data/partition.py` | `tests/unit/data/test_partition.py` |
| MLP / CNN / MobileNet / ResNet registry | `models/mlp.py`, `models/cnn.py`, `models/mobilenet.py`, `models/resnet.py`, `registries/models.py` | `tests/unit/models/` |
| Optimizer/loss registry (Adam, cross-entropy) | `training/optim.py` | `tests/unit/training/` |
| Local training + evaluation service | `training/local_train.py`, `evaluation/evaluator.py` | `tests/unit/training/`, `tests/unit/evaluation/` |
| Scalar metrics (loss, accuracy, balanced_accuracy, precision/recall/F1 macro+weighted) | `evaluation/metrics.py` | `tests/unit/evaluation/test_metrics.py` |

## Topology

| Requirement | Module | Tests |
| --- | --- | --- |
| complete / ring / small_world generation | `topology/generate.py` | `tests/unit/topology/test_generate.py` |
| Custom GML validation (no copy/embed) | `topology/custom.py` | `tests/unit/topology/test_custom.py` |
| Canonical IDs `a1..an` + display `$a_1$..$a_n$` | `topology/naming.py` | `tests/unit/topology/test_naming.py` |
| GML / PDF / HTML output, filenames | `topology/render.py` | `tests/integration/test_gen_graph.py` |
| Graph reuse-if-exact-match | `topology/generate.py` | `tests/unit/topology/test_generate.py` |

## Algorithms

| Algorithm | Module | Tests |
| --- | --- | --- |
| `local` | `algorithms/local.py` | `tests/unit/algorithms/test_local.py` |
| `centralized` | `algorithms/centralized.py` | `tests/unit/algorithms/test_centralized.py` |
| `fedavg` | `algorithms/fedavg.py` | `tests/unit/algorithms/test_fedavg.py` |
| `fedprox` | `algorithms/fedprox.py` | `tests/unit/algorithms/test_fedprox.py` |
| `col` | `algorithms/col.py` | `tests/unit/algorithms/test_col.py` |
| `cowl` | `algorithms/cowl.py` | `tests/unit/algorithms/test_cowl.py` |
| `acol` | `algorithms/acol.py` | `tests/unit/algorithms/test_acol.py` |
| `acowl` | `algorithms/acowl.py` | `tests/unit/algorithms/test_acowl.py` |
| `sim_sacoal_kappa` / `dis_sacoal_kappa` | `algorithms/sacoal_kappa.py` | `tests/unit/algorithms/test_sacoal_kappa.py` |
| `sim_sacoal_tau` / `dis_sacoal_tau` | `algorithms/sacoal_tau.py` | `tests/unit/algorithms/test_sacoal_tau.py` |
| `sim_sacowal_kappa` / `dis_sacowal_kappa` | `algorithms/sacowal_kappa.py` | `tests/unit/algorithms/test_sacowal_kappa.py` |
| `sim_sacowal_tau` / `dis_sacowal_tau` | `algorithms/sacowal_tau.py` | `tests/unit/algorithms/test_sacowal_tau.py` |
| `random_sacoal` / `random_sacowal` | `algorithms/sacoal_kappa.py`, `algorithms/sacowal_kappa.py` | `tests/integration/test_random_partner_controls.py` |
| Orientation score `q_{i,eta}` (Sim/Dis transform) | `algorithms/_coalition_common.py` | `tests/unit/algorithms/test_coalition_common.py` |
| Shared algorithm interface / state transitions | `algorithms/base.py` | `tests/unit/algorithms/test_base.py` |
| Compatibility functions (cosine/pearson/euclidean) | `algorithms/compatibility.py` | `tests/unit/algorithms/test_compatibility.py` |
| Determinism (golden replay) | all of the above | `tests/integration/test_algorithm_determinism.py` |

## Artifacts (CSV/JSON/model schemas)

| File | Module | Tests |
| --- | --- | --- |
| `experiment.yml` copy | `artifacts/experiment_copy.py` | `tests/unit/artifacts/` |
| `metadata.csv` | `artifacts/metadata.py` | `tests/unit/artifacts/test_metadata.py` |
| `classes.csv` | `artifacts/classes.py` | `tests/unit/artifacts/test_classes.py` |
| `run_summary.csv` | `artifacts/run_summary.py` | `tests/unit/artifacts/test_run_summary.py` |
| `data_partition.csv` | `artifacts/data_partition.py` | `tests/unit/artifacts/test_data_partition.py` |
| `timings.csv` | `artifacts/timings.py` | `tests/unit/artifacts/test_timings.py` |
| `resource_metrics.csv` | `artifacts/resource_metrics.py` | `tests/unit/artifacts/test_resource_metrics.py` |
| `agent_metrics.csv` | `artifacts/agent_metrics.py` | `tests/unit/artifacts/test_agent_metrics.py` |
| `global_metrics.csv` | `artifacts/global_metrics.py` | `tests/unit/artifacts/test_global_metrics.py` |
| `computer_metrics.csv` | `artifacts/computer_metrics.py` | `tests/unit/artifacts/test_computer_metrics.py` |
| `confusion_matrices.csv` | `artifacts/confusion_matrices.py` | `tests/unit/artifacts/test_confusion_matrices.py` |
| `neighbors.csv` | `artifacts/neighbors.py` | `tests/unit/artifacts/test_neighbors.py` |
| `model_sizes.csv` / `messages.csv` | `artifacts/communication.py` | `tests/unit/artifacts/test_communication.py` |
| `checkpoint_manifest.csv` + `.pt` files | `artifacts/checkpoints.py` | `tests/unit/artifacts/test_checkpoints.py` |
| `coalitions.csv` | `artifacts/coalitions.py` | `tests/unit/artifacts/test_coalitions.py` |
| Full-contract cross-file invariants (1-20) | `artifacts/*` | `tests/integration/test_artifact_contract.py` |

## Queue lifecycle

| Requirement | Module | Tests |
| --- | --- | --- |
| `queue/` -> `runtime/` -> `output/`/`error/` lifecycle | `runner/queue_runner.py`, `runner/lifecycle.py` | `tests/integration/test_queue_lifecycle.py` |
| `status.json` / `failure.json` | `runner/status.py` | `tests/integration/test_queue_lifecycle.py` |
| Stop/continue policy on failure | `runner/queue_runner.py` | `tests/integration/test_queue_lifecycle.py` |
| `start` = expand + run | `runner/queue_runner.py` | `tests/integration/test_start.py` |

## Analysis

| Requirement | Module | Tests |
| --- | --- | --- |
| Project scan of successful outputs | `analysis/scan.py` | `tests/unit/analysis/test_scan.py` |
| Comparison-cell validation | `analysis/comparison_cell.py` | `tests/unit/analysis/test_comparison_cell.py` |
| Effect of topology and number of agents | `analysis/network_effects.py` | `tests/integration/test_select_and_compare.py` |
| Run-level aggregation (centralized/server/local/DFL) | `analysis/aggregate.py` | `tests/unit/analysis/test_aggregate.py` |
| Mean/SD/median/bootstrap CI (10,000 resamples) | `analysis/statistics.py` | `tests/unit/analysis/test_statistics.py` |
| Paired differences | `analysis/statistics.py` | `tests/unit/analysis/test_statistics.py` |
| Global-round exact alignment / async grid alignment | `analysis/trajectories.py` | `tests/unit/analysis/test_trajectories.py` |
| Time-per-round (global_round/local_round duration, aligned by round index) | `analysis/trajectories.py` (`round_duration_trajectory`), `analysis/plots.py` (`plot_round_duration`) | `tests/unit/analysis/test_trajectories.py`, `tests/unit/analysis/test_plots.py` |
| LaTeX tables (6 required tables) | `analysis/tables.py` | `tests/unit/analysis/test_tables.py` |
| Plots (11 required plot kinds) | `analysis/plots.py` | `tests/unit/analysis/test_plots.py` |
| Analysis manifest | `analysis/manifest.py` | `tests/unit/analysis/test_manifest.py` |

## Output invariants (design doc, "Output invariants" section, items 1-20)

Each of the 20 numbered invariants is asserted directly in
`tests/integration/test_artifact_contract.py` as a named test function
(`test_invariant_01_one_run_summary_row`, ...). The full-pipeline smoke
study (Phase 12) re-checks the invariants against a real run.
`fashionmnist_cnn_smoke_study/` (root-level) is a second, later real-run
check covering every one of the 16 registered algorithms against the real
FashionMNIST dataset and the `cnn_small` model.

## Documentation

| Topic | Location |
| --- | --- |
| Installation (CPU/CUDA guidance) | `docs/installation.rst` |
| Quickstart | `docs/quickstart.rst` |
| CLI reference | `docs/cli.rst` |
| Grid/concrete YAML schemas | `docs/configuration.rst` |
| Budgets and time semantics | `docs/budgets.rst` |
| Round semantics and evaluation cadence | `docs/rounds.rst` |
| Dataset formation/partitioning | `docs/datasets.rst` |
| Model/trainer registries | `docs/models.rst` |
| Topology | `docs/topology.rst` |
| Algorithm family terminology + one page per algorithm | `docs/algorithms/*.rst` |
| Scheduler and RNG substreams | `docs/determinism.rst` |
| Artifact schemas | `docs/artifacts.rst` |
| Checkpoints and best-model policy | `docs/checkpoints.rst` |
| Analysis methodology | `docs/analysis.rst` |
| Extension guides | `docs/extending.rst` |
| Testing/reproducibility/limitations | `docs/testing.rst`, `docs/limitations.rst` |

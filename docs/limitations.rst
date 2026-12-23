Limitations
==============

These are documented, intentional version-1 scope boundaries, not bugs.
Publications built on Royal Flush Lab should state the applicable ones
explicitly.

Communication model
------------------------

- Reported message counts and byte sizes are **raw application-level
  payload sizes only**. No TCP/HTTP/serialization/encryption/packet-
  header overhead is simulated. Real deployed communication cost will be
  higher.
- Version 1 does not record which endpoint of an asynchronous pairwise
  interaction *initiated* the contact, so the exact fraction of
  initiator partner selections drawn from the intra-coalition set
  :math:`I_i` versus the out-of-coalition set :math:`O_i` cannot be
  measured from ``messages.csv`` alone. This would require an explicit
  ``selection_role``/``selected_set`` field, deferred unless
  coalition-policy auditing becomes a research objective.

- Payload sizes count trained weights only. The running statistics of batch
  normalization (``mobilenet_v3_small``) are averaged with the model but add a
  small amount that is not counted.

Timing and reproducibility
--------------------------------

- Deterministic replay covers data partitioning, model initialization, and
  scheduling on every device: these are fixed by the run seed. It does
  **not** cover physical wall-clock timestamps, which measure the local
  process and hardware, not a network-latency model.
- A run is not expected to match across devices. Each device has its own
  dropout random stream, so weights and metrics differ between a
  ``device: cpu`` run and a GPU run with the same seed whenever the model
  uses dropout. The coalition algorithms compare trained weights, so their
  coalitions and partners can differ as well. Without dropout, GPU
  arithmetic still differs in its low-order bits, which training can
  amplify. Use one device for a whole study.
- Royal Flush Lab does not force CUDA/cuDNN deterministic kernels (no
  ``torch.use_deterministic_algorithms``, ``cudnn.deterministic``, or
  ``CUBLAS_WORKSPACE_CONFIG`` pinning), so repeated GPU runs of one seed can
  also differ slightly.
- Energy covers the CPU, GPU, and memory of the whole machine, so other
  running programs are included, and the screen, storage, and power supply are
  not. On an Apple silicon Mac it is read from hardware counters. On other
  machines CodeCarbon reads the GPU energy counter of every NVIDIA GPU it can
  see, always estimates memory, and estimates the CPU unless the machine lets
  it read the CPU's counters. ``energy_source`` records the method.
- The algorithm's own energy is the sum of the segments between
  evaluations. Reading Apple's counters costs about as much energy as a few
  milliseconds of work, so its average cost is measured at the start of each
  run and subtracted from every segment. Rounds of only a few milliseconds
  still have an error of several percent. CodeCarbon's CPU and memory values
  are estimates, and are less reliable over short segments.
- CO2 uses one fixed carbon intensity for the whole study, not the
  electricity mix at the time of the run. The default, 90 g/kWh, is the Swiss
  consumer mix of 2025 with imported electricity. It varies between years (57
  in 2024), and counting only electricity produced in Switzerland gives a much
  lower value. Set ``carbon_intensity_g_per_kwh`` for any other country.
- GPU utilization is not recorded on Apple GPUs, because PyTorch does not
  report it.
- ``algorithm_time_seconds`` is a real, hardware-dependent pausable
  duration. Two runs with the same seed on different machines (or under
  different load) can legitimately complete a different number of
  rounds before crossing a fixed time budget -- this is expected, not a
  determinism failure, and analysis code (:doc:`analysis`) accounts for
  it by reporting the actual number of contributing runs ``n`` at every
  trajectory point rather than assuming full agreement.
- Resource-metric maxima (``resource_metrics.csv``) are **maximum
  observed values at sampling boundaries** (run start/end, round/
  consensus-iteration completion, evaluation), not true continuous
  peaks, because Royal Flush Lab deliberately does not run a background
  monitoring thread.
- Device-wide GPU utilization is informational only: other processes on
  the same device can affect it, and each sample covers only the driver's
  last sample period (up to one second). ``gpu_device_memory_used_bytes``
  is reserved and always empty.

Training-work accounting
------------------------------

- ``timings.csv``'s cumulative optimizer-step and training-sample
  counters are **run-wide totals** shared across all agents. Version 1
  does not store per-agent optimizer-step or sample-presentation
  trajectories, so a total training budget cannot by itself diagnose
  unequal work distribution across agents in an asynchronous run.

Confusion matrices
-----------------------

- ``confusion_matrices.csv`` is a **sparse diagnostic snapshot store**
  (at most six unique states per model owner for communicating
  algorithms, four for ``local``/``centralized``), not a trajectory
  store. Loss is never derivable from a confusion matrix. Per-class
  trajectories between stored snapshots are not claimed.
- Validation-split confusion matrices and raw predictions are not
  written in version 1.

Statistics
--------------

- ``analyze`` reports descriptive statistics (mean, SD, median,
  percentile-bootstrap CI). Null-hypothesis tests run only for the paired
  comparisons requested with ``--reference`` or ``--selection``, and the Holm
  correction covers one table at a time, not every budget, metric, and
  comparison cell together.
- The bootstrap CI is computed over run-level values only (never agents
  or checkpoints), so its precision is bounded by the number of run
  seeds actually configured -- very small seed counts (as in a smoke
  study) will produce wide, low-informativeness intervals by
  construction, not a bug in the bootstrap implementation.

Execution model
--------------------

- There is no real networking, threading, or uncontrolled concurrency:
  asynchronous algorithms are simulated by a single-process deterministic
  discrete-event scheduler (:doc:`determinism`), not by concurrent
  workers. This is what makes runs replayable, but it also means
  wall-clock timings do not reflect a genuinely distributed deployment's
  network conditions.
- ``col`` and ``cowl`` are simulated with all agents in the same round, although
  they only require waiting for neighbors (:doc:`rounds`). The models of each
  agent and round are the same, but agents being in different rounds at one
  moment is not reproduced.
- Topology in version 1 is static per run (no dynamic agent
  join/leave/failure model beyond the recorded change events that a
  custom topology source could in principle encode).

Comparability constraints
-------------------------------

- Matching ``consensus_iterations`` makes synchronous and asynchronous
  algorithms send about the same amount per local training, not exactly the
  same. An asynchronous run reaches its budget while some agents are still
  between two trainings, and the coalition variants send one extra exchange
  during their bootstrap.

- Results recorded before ``initial_weights`` existed are not comparable with
  newer ones: only the coalition algorithms gave every agent the same starting
  weights, which put the other decentralized algorithms at a disadvantage.
  ``analyze`` keeps them in a separate comparison cell, named
  ``unrecorded_init``.

- Time, energy, carbon, CPU, RAM, and GPU comparisons are valid only
  across runs sharing the same machine class, device policy, package
  environment, resource-monitoring policy, and carbon-tracking
  configuration.
- Time and memory values are also not comparable with results that lack a
  ``run_start`` row in ``resource_metrics.csv``. Those runs shared one
  process, had no warmup, and counted energy tracker startup as algorithm
  time.
- A confusion-matrix-based metric must never be recomputed as a
  replacement for the authoritative ``agent_metrics.csv``/
  ``global_metrics.csv`` scalar values -- pooling agent confusion
  matrices before computing a metric generally yields a different
  (and incorrect) number than aggregating the per-agent scalar values.

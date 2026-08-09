Topology generation and custom graphs
========================================

Canonical node identifiers
-------------------------------

Every topology uses canonical internal agent identifiers ``a1``, ``a2``,
..., ``an``. ``royalflushlab.topology.naming`` is the single canonical
utility for converting these into display form; no other module
implements its own formatting. Two display conventions exist for two
different rendering contexts:

- ``display_label``/``display_label_for_id``: LaTeX math mode
  (``$a_1$``, ..., ``$a_9$`` with no braces, ``$a_{10}$``, ``$a_{11}$``,
  ... with braces for multi-digit subscripts), for GML node labels and
  the pyvis HTML topology view.
- ``subscript_label``/``subscript_label_for_id``/``subscript_label_for_owner``:
  Unicode subscript digits (``a₁``, ..., ``a₁₀``, ...), for
  ``royalflushlab.analysis.plots`` titles and legend entries. Plotly/
  kaleido only reliably renders an embedded ``$...$`` LaTeX span when it
  is the *entire* string; a plot legend combining an algorithm name,
  agent id, and seed number (e.g. ``CoL/a₁/seed1``) needs the id to
  render correctly as plain text mixed with the rest of the string, so
  it uses the Unicode form instead. ``subscript_label_for_owner`` also
  accepts the non-agent model owners ``server``/``centralized``,
  returning them capitalized.

Generated topologies
-------------------------

Three generated topology names, built deterministically with
``networkx``:

- ``complete`` (``nx.complete_graph``): requires at least 2 agents.
- ``ring`` (``nx.cycle_graph``): requires at least 3 agents.
- ``small_world`` (``nx.connected_watts_strogatz_graph``): requires an
  even ``k`` with ``0 < k < num_agents``, a rewiring probability ``p``
  in ``[0, 1]``, and a ``seed`` (its randomized rewiring is the only
  topology that needs one). Rejected at grid-expand time if
  ``k >= 2 * (num_agents // 2)``: at that point the ring-lattice base is
  already a complete graph *before* any rewiring, for every ``p``/
  ``seed`` (rewiring an edge that already exists changes nothing), which
  would silently defeat any comparison against a genuinely sparser
  topology.

Every experiment's communication graph must be connected -- an agent
with no path to another agent could never participate in consensus with
it. ``small_world`` uses ``connected_watts_strogatz_graph`` rather than
plain ``watts_strogatz_graph`` specifically because rewiring can
disconnect the ring lattice (more likely at higher ``p``); it retries
deterministically from the same seeded random state until a connected
graph is found (or raises past its retry limit), so reproducibility is
unaffected. ``royalflushlab.topology.build`` also asserts connectivity
as a general safety net at the single point every generated topology
passes through, regardless of kind. Custom (GML) topologies validate
connectivity separately, at load time (see below).

Filenames follow a fixed convention (zero-padded agent count only in the
filename, so files sort naturally):

.. code-block:: text

   complete__n010.gml
   ring__n010.gml
   small_world__n010__seed42__k4__p0.2.gml

``.pdf`` (via ``plotly``/``kaleido``) and ``.html`` (via ``pyvis``) are
written alongside the ``.gml``. An existing GML file at the expected
filename is **reused** only when it is structurally identical (same node
set, same undirected edge set) to the freshly-built graph for the same
requested definition; a name collision with a genuinely different graph is
a hard error, never a silent overwrite.

A ``.tex`` graph-properties report (node count, undirected edge count,
degree range, diameter, average degree, maximum degree, clustering
coefficient, and average shortest-path length --
``royalflushlab.topology.graph_report.graph_properties_table``) is
written alongside the ``.gml``/``.pdf``/``.html`` files with the same
basename, both from ``rfl gen-graph`` and from every real run (before a
run's topology is ever used, connectivity is already guaranteed -- see
above -- so the diameter is always well-defined). Custom topologies have
no ``.gml``/``.pdf``/``.html`` rendering path of their own, but still get
a ``.tex`` report at run time, named from the source GML file's own stem.

Custom topologies
----------------------

.. code-block:: yaml

   topology:
     source: custom
     seed_policy: fixed
     path: graphs/custom.gml

A custom topology is validated (file exists, is valid GML, is connected,
uses canonical ``a1..an`` node identifiers matching ``num_agents``
exactly) but **never copied or embedded**; only its path is retained in
the concrete experiment. Modifying or deleting the source file after the
run can therefore prevent exact later reconstruction — an accepted
storage-versus-reproducibility trade-off that matches generated topologies
also being reconstructed from their definition and seed rather than
copied.

``seed_policy`` is required (every topology definition declares one), but
for a custom source it must be ``fixed`` -- a static file has no
generation randomness to re-seed per run, so ``per_run`` is rejected.

Seed policy
---------------

``topology.seed_policy`` is ``fixed`` (the default: one topology resolved
once per concrete experiment and reused by every repeated run/seed) or
``per_run`` (a deterministic per-run topology seed derived from the run
seed and the grid's base topology seed, via the ``topology_per_run_seed``
substream — see :doc:`determinism`). All algorithms in the same comparison
cell must use the same policy and the same resolved topology for a given
run seed.

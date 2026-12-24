"""Algorithm construction registry: maps an algorithm name to its driver class."""

from __future__ import annotations

from royalflushlab.algorithms.acol import AcolAlgorithm
from royalflushlab.algorithms.acowl import AcowlAlgorithm
from royalflushlab.algorithms.centralized import CentralizedAlgorithm
from royalflushlab.algorithms.col import ColAlgorithm
from royalflushlab.algorithms.cowl import CowlAlgorithm
from royalflushlab.algorithms.fedavg import FedAvgAlgorithm
from royalflushlab.algorithms.fedprox import FedProxAlgorithm
from royalflushlab.algorithms.local import LocalAlgorithm
from royalflushlab.algorithms.sacoal_kappa import SacoalKappaAlgorithm
from royalflushlab.algorithms.sacoal_tau import SacoalTauAlgorithm
from royalflushlab.algorithms.sacowal_kappa import SacowalKappaAlgorithm
from royalflushlab.algorithms.sacowal_tau import SacowalTauAlgorithm

ALGORITHM_CLASSES: dict[str, type] = {
    "local": LocalAlgorithm,
    "centralized": CentralizedAlgorithm,
    "fedavg": FedAvgAlgorithm,
    "fedprox": FedProxAlgorithm,
    "col": ColAlgorithm,
    "cowl": CowlAlgorithm,
    "acol": AcolAlgorithm,
    "acowl": AcowlAlgorithm,
    # Sim-/Dis- share one driver class per (family, selection-rule); the
    # orientation ("eta") is threaded in by royalflushlab.artifacts.run_executor
    # from the registry key's sim_/dis_ prefix, not stored as a config param.
    "sim_sacoal_kappa": SacoalKappaAlgorithm,
    "dis_sacoal_kappa": SacoalKappaAlgorithm,
    "sim_sacoal_tau": SacoalTauAlgorithm,
    "dis_sacoal_tau": SacoalTauAlgorithm,
    "sim_sacowal_kappa": SacowalKappaAlgorithm,
    "dis_sacowal_kappa": SacowalKappaAlgorithm,
    "sim_sacowal_tau": SacowalTauAlgorithm,
    "dis_sacowal_tau": SacowalTauAlgorithm,
    "random_sacoal": SacoalKappaAlgorithm,
    "random_sacowal": SacowalKappaAlgorithm,
}

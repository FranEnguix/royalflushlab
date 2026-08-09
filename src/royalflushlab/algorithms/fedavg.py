"""`fedavg`: centralized coordinator-based FL with sample-weighted averaging."""

from __future__ import annotations

from royalflushlab.algorithms._fed_common import FedCoordinatorAlgorithm
from royalflushlab.training.local_train import TrainResult, train_local


class FedAvgAlgorithm(FedCoordinatorAlgorithm):
    def _train_agent(self, agent_id: str) -> TrainResult:
        features, labels = self.agent_train_data[agent_id]
        return train_local(
            self.agent_models_[agent_id],
            features=features,
            labels=labels,
            training=self.training_config,
            epochs=self.training_config.local_epochs,
            run_seed=self.run_seed,
            owner_id=agent_id,
            call_index=self._call_index[agent_id],
            device=self.device,
        )

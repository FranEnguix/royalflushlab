"""`communication/model_sizes.csv` and `communication/messages.csv`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from royalflushlab.algorithms.base import Message
from royalflushlab.artifacts.csv_io import write_csv

MODEL_SIZES_FIELDNAMES = ["type", "size"]
MESSAGES_FIELDNAMES = [
    "run_id",
    "message_index",
    "type",
    "sender",
    "recipient",
    "global_round",
    "local_round",
    "consensus_iteration",
    "topic",
    "sent_timestamp",
]


def write_model_sizes_csv(path: Path, sizes: dict[str, int]) -> None:
    rows = [{"type": name, "size": size} for name, size in sizes.items()]
    write_csv(path, MODEL_SIZES_FIELDNAMES, rows)


def build_message_row(
    *,
    run_id: str,
    message_index: int,
    message: Message,
    global_round: int | None,
    local_round: int | None,
    consensus_iteration: int | None,
    sent_timestamp: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "message_index": message_index,
        "type": message.type,
        "sender": message.sender,
        "recipient": message.recipient,
        "global_round": global_round,
        "local_round": local_round,
        "consensus_iteration": consensus_iteration,
        "topic": message.topic,
        "sent_timestamp": sent_timestamp,
    }


def write_messages_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, MESSAGES_FIELDNAMES, rows)

from __future__ import annotations

from pathlib import Path

from royalflushlab.artifacts.csv_io import json_field, write_csv


def test_write_csv_creates_header_and_rows(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    write_csv(path, ["a", "b"], [{"a": 1, "b": 2}, {"a": 3, "b": 4}])
    content = path.read_text(encoding="utf-8")
    assert content == "a,b\r\n1,2\r\n3,4\r\n" or content == "a,b\n1,2\n3,4\n"


def test_write_csv_none_becomes_empty_field(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    write_csv(path, ["a", "b"], [{"a": None, "b": 1}])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[1] == ",1"


def test_write_csv_uses_lf_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    write_csv(path, ["a"], [{"a": 1}, {"a": 2}])
    raw_bytes = path.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert raw_bytes.count(b"\n") == 3  # header + 2 rows


def test_write_csv_empty_rows_still_writes_header(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    write_csv(path, ["a", "b"], [])
    assert path.read_text(encoding="utf-8") == "a,b\n"


def test_write_csv_rejects_unknown_field(tmp_path: Path) -> None:
    import pytest

    path = tmp_path / "out.csv"
    with pytest.raises(ValueError):
        write_csv(path, ["a"], [{"a": 1, "extra": 2}])


def test_json_field_stable_key_order() -> None:
    assert json_field({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_write_csv_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "out.csv"
    write_csv(path, ["a"], [{"a": 1}])
    assert path.exists()

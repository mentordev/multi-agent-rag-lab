"""CSV and JSON readers (Phase 2).

CSV: row-based text with the header kept with each row.
JSON: flattened key-value lines.
Libraries are imported lazily inside functions.
"""

import csv
import json


def _read_csv_file(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return ""
        header = ", ".join(reader.fieldnames)
        lines = [header]
        for row in reader:
            pairs = ", ".join(f"{k}={v}" for k, v in row.items() if v not in (None, ""))
            if pairs:
                lines.append(f"{header} | {pairs}")
    return "\n".join(lines)


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            key_path = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten(item, key_path))
        return lines
    if isinstance(value, list):
        lines = []
        for i, item in enumerate(value):
            lines.extend(_flatten(item, f"{prefix}[{i}]"))
        return lines
    return [f"{prefix}: {value}"]


def _read_json_file(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    return "\n".join(_flatten(data))

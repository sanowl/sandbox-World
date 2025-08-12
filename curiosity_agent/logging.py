from __future__ import annotations

import csv
import os
from typing import Any, Dict


class CSVLogger:
    def __init__(self, path: str | None) -> None:
        if path is None:
            path = os.path.join(os.getcwd(), "metrics.csv")
        self.path = path
        self._file = open(self.path, mode="w", newline="")
        self._writer = None

    def write(self, **row: Any) -> None:
        if self._writer is None:
            fieldnames = list(row.keys())
            self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
            self._writer.writeheader()
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if self._file and not self._file.closed:
            self._file.close()

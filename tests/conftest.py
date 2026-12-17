import csv
from pathlib import Path

import pytest

from rag import build_index


@pytest.fixture(scope="session")
def index():
    return build_index()


@pytest.fixture(scope="session")
def golden():
    with open(Path(__file__).parent / "golden.csv") as f:
        return [(r["question"], {int(p) for p in r["expected_pages"].split("|")}) for r in csv.DictReader(f)]

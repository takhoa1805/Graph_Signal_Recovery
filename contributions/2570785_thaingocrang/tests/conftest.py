"""Cấu hình pytest: thêm ``src`` và thư mục tests vào sys.path, cung cấp fixture dữ liệu đề."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = Path(__file__).resolve().parent
for p in (str(SRC), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

CASES_PATH = ROOT.parents[1] / "assignment" / "public_cases.json"


@pytest.fixture(scope="session")
def cases_path() -> Path:
    return CASES_PATH


@pytest.fixture(scope="session")
def db() -> dict:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def cases(db) -> dict:
    return db["cases"]


@pytest.fixture(scope="session")
def problems(cases):
    from graph_signal_recovery.data import problem_from_case
    return {cid: problem_from_case(case, cid) for cid, case in cases.items()}

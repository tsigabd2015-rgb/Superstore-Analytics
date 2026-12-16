"""Synthetic demo CSV loads through the canonical schema and upload path."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.canonical_loader import default_cleaned_path, load_canonical_dataset

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"
DEMO_DIR = ROOT / "data" / "demo"
DEMO = DEMO_DIR / "synthetic_retail_demo.csv"
GENERATOR = DEMO_DIR / "generate_synthetic_retail_demo.py"


def _generator_module():
    spec = importlib.util.spec_from_file_location("generate_synthetic_retail_demo", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_synthetic_demo_file_is_present_and_documented() -> None:
    assert DEMO.is_file()
    assert GENERATOR.is_file()
    readme = (DEMO_DIR / "README.md").read_text(encoding="utf-8")
    assert "fictional" in readme.lower()
    assert "Sample Superstore" in readme
    module = _generator_module()
    assert str(module.SEED) in readme


def test_synthetic_demo_row_count_and_seed_are_stable() -> None:
    module = _generator_module()
    assert DEMO.is_file()
    first = hashlib.sha256(DEMO.read_bytes()).hexdigest()
    subprocess.check_call([sys.executable, str(GENERATOR)], cwd=ROOT)
    second = hashlib.sha256(DEMO.read_bytes()).hexdigest()
    assert first == second
    rows = module.generate_rows(seed=module.SEED, target_lines=module.TARGET_LINES)
    assert len(rows) == module.TARGET_LINES
    assert 500 <= module.TARGET_LINES <= 1000


def test_synthetic_demo_validates_as_canonical_table() -> None:
    module = _generator_module()
    dataset = load_canonical_dataset(DEMO)
    assert dataset.row_count == module.TARGET_LINES
    assert dataset.column_count >= 15
    assert float(dataset.frame["sales"].sum()) > 0
    frame = dataset.frame
    assert set(frame.columns) >= {
        "order_date",
        "sales",
        "profit",
        "customer_id",
        "product_id",
        "discount",
        "ship_date",
        "ship_mode",
        "region",
        "category",
    }
    assert frame["category"].nunique() >= 3
    assert frame["segment"].nunique() >= 3
    assert frame["ship_mode"].nunique() >= 4
    assert frame["region"].nunique() >= 4
    assert frame["order_id"].astype(str).str.startswith("HR-").all()
    assert frame["customer_id"].astype(str).str.startswith("HR-C-").all()
    names = {item.name for item in dataset.capabilities if item.available}
    assert names >= {
        "sales",
        "product",
        "customer",
        "regional",
        "discount",
        "shipping",
        "profitability",
    }


def test_synthetic_demo_upload_publishes_without_sample(monkeypatch, tmp_path: Path) -> None:
    module = _generator_module()
    missing = tmp_path / "missing-sample.csv"
    monkeypatch.setattr("dashboard.canonical_loader.default_cleaned_path", lambda: missing)
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.run()
    assert not app.exception
    assert app.session_state.get("active_dataset") is None
    payload = DEMO.read_bytes()
    _click(app, "Upload retailer data")
    app.get("file_uploader")[0].upload("synthetic_retail_demo.csv", payload).run()
    assert not app.exception
    for _ in range(2):
        _click(app, "Continue")
    _click(app, "Validate dataset")
    for _ in range(2):
        _click(app, "Continue")
    _click(app, "Publish for the next phase")
    dataset = app.session_state["active_dataset"]
    assert dataset.kind == "retailer"
    assert dataset.source_name == "synthetic_retail_demo.csv"
    assert dataset.row_count == module.TARGET_LINES
    assert default_cleaned_path().name == "superstore_cleaned.csv"


def _click(app: AppTest, label: str) -> None:
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception

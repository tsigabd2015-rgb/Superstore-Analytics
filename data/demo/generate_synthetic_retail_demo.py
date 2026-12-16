"""Generate an independent synthetic retail order-line demonstration CSV.

The output is fictional. It does not read, sample, copy, or transform the
Sample Superstore teaching extract. Recruiters use the file only to exercise
upload, validation, and the seven dashboard sections.

Usage (from the project root):

    .\\.venv\\Scripts\\python.exe data/demo/generate_synthetic_retail_demo.py
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

# Fixed seed for reproducible regenerations of the same demonstration file.
SEED = 20261216
TARGET_LINES = 750
OUTPUT_NAME = "synthetic_retail_demo.csv"

# Column names match common retail headers so the existing schema mapper accepts them.
HEADER = [
    "Order ID",
    "Order Date",
    "Ship Date",
    "Ship Mode",
    "Customer ID",
    "Customer Name",
    "Segment",
    "Country",
    "City",
    "State",
    "Postal Code",
    "Region",
    "Product ID",
    "Category",
    "Sub-Category",
    "Product Name",
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
]

SEGMENTS = ("Consumer", "Corporate", "Home Office")
SHIP_MODES = ("Standard Class", "Second Class", "First Class", "Same Day")
SHIP_LAG = {
    "Same Day": 0,
    "First Class": 1,
    "Second Class": 3,
    "Standard Class": 5,
}

# Entirely invented catalogue — not Sample Superstore product names or ids.
PRODUCTS: tuple[tuple[str, str, str, str, float, float], ...] = (
    ("HR-F-1001", "Furniture", "Chairs", "Cedar Task Chair", 189.0, 0.22),
    ("HR-F-1002", "Furniture", "Chairs", "Rivermouth Stool", 79.0, 0.18),
    ("HR-F-1101", "Furniture", "Tables", "Kauri Side Table", 249.0, -0.05),
    ("HR-F-1102", "Furniture", "Tables", "Harbour Console", 319.0, 0.08),
    ("HR-F-1201", "Furniture", "Bookcases", "Pine Shelf Unit", 210.0, -0.12),
    ("HR-F-1301", "Furniture", "Furnishings", "Desk Organiser Tray", 34.0, 0.28),
    ("HR-O-2001", "Office Supplies", "Paper", "Harbour Notebook Pack", 18.5, 0.35),
    ("HR-O-2002", "Office Supplies", "Paper", "A4 Recycled Ream", 12.0, 0.20),
    ("HR-O-2101", "Office Supplies", "Binders", "Ring Binder Twin Pack", 16.0, 0.30),
    ("HR-O-2201", "Office Supplies", "Storage", "Archive Box Set", 42.0, 0.15),
    ("HR-O-2301", "Office Supplies", "Labels", "Shelf Label Roll", 9.5, 0.40),
    ("HR-O-2401", "Office Supplies", "Supplies", "Desk Stapler Kit", 22.0, -0.08),
    ("HR-T-3001", "Technology", "Phones", "Signal Desk Handset", 145.0, 0.25),
    ("HR-T-3002", "Technology", "Phones", "Quay Cordless Set", 198.0, 0.18),
    ("HR-T-3101", "Technology", "Accessories", "Cable Dock Mini", 39.0, 0.32),
    ("HR-T-3102", "Technology", "Accessories", "USB Hub Four-Port", 28.0, 0.27),
    ("HR-T-3201", "Technology", "Machines", "Label Printer Go", 275.0, -0.06),
    ("HR-T-3301", "Technology", "Copiers", "Compact Scan Pad", 410.0, 0.12),
)

# Invented people and places — not Sample Superstore customers or geographies.
FIRST_NAMES = (
    "Ava", "Liam", "Mia", "Noah", "Isla", "Leo", "Chloe", "Jack", "Amelia", "Ethan",
    "Sophie", "Oliver", "Grace", "Hunter", "Zoe", "Mason", "Lily", "Lucas", "Ella", "Ryan",
)
LAST_NAMES = (
    "North", "Brook", "Harbour", "Ridge", "Quay", "Fern", "Moss", "Blake", "Reed", "Shaw",
    "Walsh", "Craig", "Holloway", "Bennett", "Fraser", "Patel", "Nguyen", "Singh", "Chen", "Kaur",
)
PLACES: tuple[tuple[str, str, str, str, str], ...] = (
    ("New Zealand", "North", "Auckland", "Auckland", "1010"),
    ("New Zealand", "North", "Hamilton", "Waikato", "3200"),
    ("New Zealand", "North", "Tauranga", "Bay of Plenty", "3110"),
    ("New Zealand", "Central", "Wellington", "Wellington", "6011"),
    ("New Zealand", "Central", "Palmerston North", "Manawatu", "4410"),
    ("New Zealand", "South", "Christchurch", "Canterbury", "8011"),
    ("New Zealand", "South", "Dunedin", "Otago", "9016"),
    ("New Zealand", "South", "Nelson", "Nelson", "7010"),
    ("Australia", "East", "Sydney", "New South Wales", "2000"),
    ("Australia", "South", "Melbourne", "Victoria", "3000"),
    ("Australia", "West", "Perth", "Western Australia", "6000"),
    ("Australia", "North", "Brisbane", "Queensland", "4000"),
)

DISCOUNTS = (0.0, 0.0, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30)


def _customers(rng: random.Random, count: int) -> list[tuple[str, str, str]]:
    people: list[tuple[str, str, str]] = []
    used: set[str] = set()
    while len(people) < count:
        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        name = f"{first} {last}"
        if name in used:
            continue
        used.add(name)
        cust_id = f"HR-C-{len(people) + 1:04d}"
        people.append((cust_id, name, rng.choice(SEGMENTS)))
    return people


def generate_rows(seed: int = SEED, target_lines: int = TARGET_LINES) -> list[list[object]]:
    """Return synthetic order-line rows without reading any external dataset."""
    rng = random.Random(seed)
    customers = _customers(rng, 80)
    start = date(2024, 1, 3)
    end = date(2025, 6, 30)
    span_days = (end - start).days
    rows: list[list[object]] = []
    order_number = 0
    while len(rows) < target_lines:
        order_number += 1
        order_id = f"HR-2024-{order_number:05d}"
        order_date = start + timedelta(days=rng.randint(0, span_days))
        ship_mode = rng.choice(SHIP_MODES)
        ship_date = order_date + timedelta(days=SHIP_LAG[ship_mode])
        customer = rng.choice(customers)
        place = rng.choice(PLACES)
        line_count = rng.choice((1, 1, 2, 2, 3))
        for _ in range(line_count):
            if len(rows) >= target_lines:
                break
            product = rng.choice(PRODUCTS)
            quantity = rng.randint(1, 5)
            discount = rng.choice(DISCOUNTS)
            list_price = product[4]
            sales = round(list_price * quantity * (1.0 - discount), 2)
            # Independent margin rule: base product margin adjusted by discount pressure.
            base_margin = product[5]
            profit = round(sales * (base_margin - 0.35 * discount), 2)
            rows.append(
                [
                    order_id,
                    order_date.isoformat(),
                    ship_date.isoformat(),
                    ship_mode,
                    customer[0],
                    customer[1],
                    customer[2],
                    place[0],
                    place[2],
                    place[3],
                    place[4],
                    place[1],
                    product[0],
                    product[1],
                    product[2],
                    product[3],
                    f"{sales:.2f}",
                    str(quantity),
                    f"{discount:.2f}",
                    f"{profit:.2f}",
                ]
            )
    return rows


def write_csv(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)


def main() -> None:
    here = Path(__file__).resolve().parent
    output = here / OUTPUT_NAME
    rows = generate_rows()
    write_csv(output, rows)
    print(f"Wrote {len(rows)} lines to {output}")
    print(f"Seed={SEED}")


if __name__ == "__main__":
    main()

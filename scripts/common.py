"""Shared helpers used by every step script.

Keeps paths, data loading and output saving in one place so each step
script can focus on the analysis itself.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage

# Project root = the folder that contains scripts/ and data/
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "winequality-red.csv"
OUTPUTS = ROOT / "outputs"

SEED = 42           # same seed everywhere so results are repeatable
TEST_SIZE = 0.2     # 80/20 train/test split
GOOD_CUTOFF = 7     # quality 7 or higher counts as "good"
TARGET = "quality"


def load_data(drop_duplicates=False):
    """Read the red wine CSV.

    Handles both versions of the file: the Kaggle copy uses commas,
    the UCI original uses semicolons.
    """
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE}. Put winequality-red.csv in the data folder."
        )
    df = pd.read_csv(DATA_FILE)
    if df.shape[1] == 1:  # UCI version: everything landed in one column
        df = pd.read_csv(DATA_FILE, sep=";")
    df.columns = [c.strip().strip('"') for c in df.columns]
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def add_good_label(df):
    """Add a 0/1 column: 1 if quality >= GOOD_CUTOFF."""
    df = df.copy()
    df["good"] = (df[TARGET] >= GOOD_CUTOFF).astype(int)
    return df


def step_dirs(step_name):
    """Create outputs/<step_name>/csv and /charts automatically."""
    base = OUTPUTS / step_name
    csv_dir = base / "csv"
    chart_dir = base / "charts"
    csv_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    return base, csv_dir, chart_dir


def save_chart(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_tables(tables, csv_dir):
    """Save each DataFrame in a {name: df} dict as a CSV."""
    for name, table in tables.items():
        table.to_csv(csv_dir / f"{name}.csv", index=False)


def write_workbook(path, tables, chart_paths):
    """One Excel workbook per step: a sheet per table plus a Charts sheet."""
    wb = Workbook()
    wb.remove(wb.active)
    for name, table in tables.items():
        ws = wb.create_sheet(title=name[:31])  # Excel sheet names max 31 chars
        ws.append(list(table.columns))
        for row in table.itertuples(index=False):
            ws.append([v.item() if hasattr(v, "item") else v for v in row])
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(width + 2, 45)
    if chart_paths:
        ws = wb.create_sheet(title="Charts")
        row = 1
        for p in chart_paths:
            img = XLImage(str(p))
            scale = 640 / img.width  # keep charts a readable size
            img.width, img.height = img.width * scale, img.height * scale
            ws.add_image(img, f"A{row}")
            row += int(img.height / 20) + 3
    wb.save(path)


def finish_step(step_name, tables, chart_paths):
    """Save CSVs and the Excel workbook, then print where everything went."""
    base, csv_dir, _ = step_dirs(step_name)
    save_tables(tables, csv_dir)
    workbook = base / f"{step_name}.xlsx"
    write_workbook(workbook, tables, chart_paths)
    print(f"\nSaved {len(tables)} tables and {len(chart_paths)} charts to {base}")

import os
from pathlib import Path

import torch


_DATA_DIR = Path.cwd() / "data"
_ROOT_CSV = Path.cwd() / "pdb_df.csv"

CSV_FILE = os.environ.get(
    "UPSCALER_CSV",
    str(_ROOT_CSV if _ROOT_CSV.is_file() else _DATA_DIR / "pdb_df.csv"),
)
DATA_FOLDER = os.environ.get("UPSCALER_DATA_DIR")
if DATA_FOLDER is None:
    archive = Path.cwd() / "old" / "mini_data"
    has_structures = _DATA_DIR.is_dir() and any(
        p.suffix in (".pdb", ".cif") and p.is_file() for p in _DATA_DIR.iterdir()
    )
    DATA_FOLDER = str(archive if archive.is_dir() and not has_structures else _DATA_DIR)

RESOLUTION_GOOD = float(os.environ.get("UPSCALER_RES_GOOD", 2.0))
RESOLUTION_BAD = float(os.environ.get("UPSCALER_RES_BAD", 3.5))

# --- Фильтрация пар по качеству supervision (см. data/dataset.py) ---
# Порог identity при sequence-выравнивании цепей bad↔good.
SEQ_IDENTITY_MIN = float(os.environ.get("UPSCALER_SEQ_IDENTITY_MIN", 0.8))
# Минимальная доля совпавших остатков относительно меньшей структуры.
COVERAGE_MIN = float(os.environ.get("UPSCALER_COVERAGE_MIN", 0.6))
# Максимальный допустимый post-Kabsch RMSD пары (Å). Выше — пара считается
# несовместимой конформацией и в обучение не берётся.
PAIR_RMSD_MAX = float(os.environ.get("UPSCALER_PAIR_RMSD_MAX", 15.0))
# Кап на число атомов в образце (защита от OOM на гигантских комплексах).
MAX_ATOMS = int(os.environ.get("UPSCALER_MAX_ATOMS", 3000))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

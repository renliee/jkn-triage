import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("JKN_ROOT", Path(__file__).resolve().parents[2]))


@lru_cache
def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    p = ROOT / load_config()["paths"][key]
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def categories() -> list[str]:
    return list(load_config()["categories"])


SEED_NAME_TO_LABEL = {
    "Akun & Login": "akun_login",
    "Error/Teknis": "error_teknis",
    "Layanan utama": "layanan",
    "Keluhan umum": "keluhan_umum",
    "Bukan keluhan": "bukan_keluhan",
}

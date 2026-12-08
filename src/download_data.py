"""Download species metadata and official artwork from PokéAPI.

Outputs
    data/pokemon.csv        one row per species (default form only)
    data/images/<id>.png    official artwork (RGBA, transparent background)
    data/raw/<id>.json      cached per-species records, so reruns skip the API

Only the default form of each species is used (e.g. regular Vulpix, not Alolan
Vulpix). Types are the current types reported by PokéAPI.

Usage
    python src/download_data.py            # all species
    python src/download_data.py --limit 30 # quick test
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from common import DATA, IMAGES

API = "https://pokeapi.co/api/v2"
RAW = DATA / "raw"
HEADERS = {"User-Agent": "sta370-course-project/1.0 (pokemon type classification)"}
N_WORKERS = 4  # keep this small: PokéAPI is a free, rate-limited service

_local = threading.local()


def session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update(HEADERS)
    return _local.s


def get(url: str, retries: int = 5) -> requests.Response:
    for attempt in range(retries):
        try:
            r = session().get(url, timeout=30)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed to fetch {url}")


def id_from_url(url: str) -> int:
    return int(url.rstrip("/").split("/")[-1])


def fetch_record(species_id: int) -> dict:
    path = RAW / f"{species_id}.json"
    if path.exists():
        return json.loads(path.read_text())

    sp = get(f"{API}/pokemon-species/{species_id}/").json()
    default = next(v for v in sp["varieties"] if v["is_default"])["pokemon"]
    pk = get(default["url"]).json()

    types = sorted(pk["types"], key=lambda t: t["slot"])
    chain = sp.get("evolution_chain")
    rec = {
        "id": species_id,
        "name": sp["name"],
        "generation": id_from_url(sp["generation"]["url"]),
        # A species with no chain is its own family; negative ids can't collide.
        "chain_id": id_from_url(chain["url"]) if chain else -species_id,
        "type1": types[0]["type"]["name"],
        "type2": types[1]["type"]["name"] if len(types) > 1 else "",
        "is_legendary": sp["is_legendary"],
        "is_mythical": sp["is_mythical"],
        "artwork_url": pk["sprites"]["other"]["official-artwork"]["front_default"],
    }
    path.write_text(json.dumps(rec))
    return rec


def download_image(rec: dict) -> bool:
    path = IMAGES / f"{rec['id']}.png"
    if path.exists():
        return True
    if not rec["artwork_url"]:
        return False
    path.write_bytes(get(rec["artwork_url"]).content)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first N species")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)

    listing = get(f"{API}/pokemon-species/?limit=5000").json()["results"]
    ids = sorted(id_from_url(s["url"]) for s in listing)
    if args.limit:
        ids = ids[: args.limit]
    print(f"{len(ids)} species")

    with ThreadPoolExecutor(N_WORKERS) as pool:
        records = list(pool.map(fetch_record, ids))
    print("metadata done")

    with ThreadPoolExecutor(N_WORKERS) as pool:
        ok = list(pool.map(download_image, records))
    missing = [r["name"] for r, good in zip(records, ok) if not good]
    if missing:
        print(f"no artwork for {len(missing)} species (dropped): {missing}")

    df = pd.DataFrame([r for r, good in zip(records, ok) if good])
    df.to_csv(DATA / "pokemon.csv", index=False)
    print(f"wrote {len(df)} rows to {DATA / 'pokemon.csv'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
High-Speed RCSB PDB Dataset Collector & Parallel Downloader
for Protein Structure Upscaling (Good < 2.0 A vs Bad 3.5 - 6.0 A).

Usage:
    python download_rcsb_dataset.py --output-dir ./rcsb_dataset --max-uniprots 500 --download-workers 16
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("RCSBDownloader")

SEARCH_API_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_API_URL = "https://data.rcsb.org/graphql"
FILES_BASE_URL = "https://files.rcsb.org/download"


def create_retrying_session(pool_maxsize: int = 32) -> requests.Session:
    """Creates an HTTP session with connection pooling and automatic exponential retries."""
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=pool_maxsize,
        pool_maxsize=pool_maxsize,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "ProteinUpscaler-DatasetCollector/1.0"})
    return session


# ==============================================================================
# 1. RCSB SEARCH API: DISCOVER CANDIDATE ENTRY IDs
# ==============================================================================

def query_rcsb_entry_ids(
    session: requests.Session,
    res_min: float,
    res_max: float,
    methods: tuple[str, ...] = ("X-RAY DIFFRACTION", "ELECTRON MICROSCOPY"),
    max_polymer_entities: int = 4,
) -> list[str]:
    """Queries RCSB Search API for protein entries within a resolution window."""
    query_payload = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "range",
                        "value": {
                            "from": res_min,
                            "to": res_max,
                            "include_lower": True,
                            "include_upper": True,
                        },
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "exptl.method",
                        "operator": "in",
                        "value": list(methods),
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "range",
                        "value": {
                            "from": 1,
                            "to": max_polymer_entities,
                            "include_lower": True,
                            "include_upper": True,
                        },
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.selected_polymer_entity_types",
                        "operator": "exact_match",
                        "value": "Protein (only)",
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "return_all_hits": True,
            "results_content_type": ["experimental"],
        },
    }

    resp = session.post(SEARCH_API_URL, json=query_payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    result_set = data.get("result_set", [])
    return [item["identifier"].strip().upper() for item in result_set]


# ==============================================================================
# 2. RCSB GRAPHQL API: BATCH FETCH METADATA & UNIPROT MAPPINGS
# ==============================================================================

GRAPHQL_BATCH_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    exptl {
      method
    }
    rcsb_entry_info {
      resolution_combined
      deposited_atom_count
      polymer_entity_count_protein
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        uniprot_ids
      }
      entity_poly {
        rcsb_sample_sequence_length
      }
    }
  }
}
"""


def fetch_graphql_metadata(
    session: requests.Session,
    entry_ids: list[str],
    batch_size: int = 500,
    max_atoms: int = 12000,
) -> pd.DataFrame:
    """Fetches resolution, method, atom count, and UniProt IDs in batches via GraphQL."""
    records: list[dict[str, Any]] = []
    total = len(entry_ids)

    for start in range(0, total, batch_size):
        chunk = entry_ids[start : start + batch_size]
        resp = session.post(
            GRAPHQL_API_URL,
            json={"query": GRAPHQL_BATCH_QUERY, "variables": {"ids": chunk}},
            timeout=60,
        )
        resp.raise_for_status()
        entries = resp.json().get("data", {}).get("entries") or []

        for entry in entries:
            if not entry:
                continue
            pdb_id = entry.get("rcsb_id", "").strip().upper()
            info = entry.get("rcsb_entry_info") or {}
            res_list = info.get("resolution_combined") or []
            if not res_list:
                continue
            resolution = float(res_list[0])
            atom_count = int(info.get("deposited_atom_count") or 0)
            if max_atoms > 0 and atom_count > max_atoms:
                continue

            exptl = entry.get("exptl") or []
            method = exptl[0].get("method", "UNKNOWN") if exptl else "UNKNOWN"

            poly_entities = entry.get("polymer_entities") or []
            uniprots: set[str] = set()
            max_seq_len = 0
            for pe in poly_entities:
                identifiers = pe.get("rcsb_polymer_entity_container_identifiers") or {}
                uids = identifiers.get("uniprot_ids") or []
                for u in uids:
                    if u:
                        uniprots.add(str(u).strip().upper())
                seq_len = int((pe.get("entity_poly") or {}).get("rcsb_sample_sequence_length") or 0)
                max_seq_len = max(max_seq_len, seq_len)

            if len(uniprots) != 1:
                continue
            uniprot_id = next(iter(uniprots))

            records.append({
                "pdb": pdb_id,
                "uniprot_id": uniprot_id,
                "resolution": resolution,
                "method": method,
                "atom_count": atom_count,
                "seq_length": max_seq_len,
            })

        if (start // batch_size) % 5 == 0 or (start + batch_size) >= total:
            logger.info(f"GraphQL метаданные: обработано {min(start + batch_size, total)}/{total} записей...")

    return pd.DataFrame(records)


# ==============================================================================
# 3. PAIR BALANCING & SELECTION (PREVENT COMBINATORIAL SKEW)
# ==============================================================================

def select_balanced_dataset(
    df: pd.DataFrame,
    res_good: float = 2.0,
    res_bad_min: float = 3.5,
    res_bad_max: float = 6.0,
    max_good_per_uid: int = 2,
    max_bad_per_uid: int = 5,
    max_uniprots: int | None = None,
) -> pd.DataFrame:
    """
    Filters UniProt groups having both high-res (< res_good) and low-res
    (res_bad_min .. res_bad_max) structures, capping per-UniProt counts to prevent
    polyprotein dominance.
    """
    if df.empty:
        return df

    df = df.drop_duplicates(subset=["pdb"]).copy()
    df["class"] = "mid"
    df.loc[df["resolution"] < res_good, "class"] = "good"
    df.loc[(df["resolution"] > res_bad_min) & (df["resolution"] <= res_bad_max), "class"] = "bad"
    df = df[df["class"].isin(["good", "bad"])].copy()

    valid_rows = []
    uid_groups = list(df.groupby("uniprot_id"))
    uid_groups.sort(
        key=lambda item: (
            (item[1]["method"] == "ELECTRON MICROSCOPY").any(),
            len(item[1]),
        ),
        reverse=True,
    )

    selected_uids = 0
    for _, grp in uid_groups:
        goods = grp[grp["class"] == "good"].sort_values("resolution", ascending=True)
        bads = grp[grp["class"] == "bad"].sort_values("resolution", ascending=True)

        if goods.empty or bads.empty:
            continue

        chosen_good = goods.head(max_good_per_uid)

        em_bads = bads[bads["method"] == "ELECTRON MICROSCOPY"]
        xray_bads = bads[bads["method"] != "ELECTRON MICROSCOPY"]
        ordered_bads = pd.concat([em_bads, xray_bads], axis=0)
        chosen_bad = ordered_bads.head(max_bad_per_uid)

        valid_rows.append(chosen_good)
        valid_rows.append(chosen_bad)
        selected_uids += 1

        if max_uniprots is not None and selected_uids >= max_uniprots:
            break

    if not valid_rows:
        return pd.DataFrame(columns=["pdb", "uniprot_id", "resolution", "method", "class", "atom_count", "seq_length"])

    return pd.concat(valid_rows, axis=0).reset_index(drop=True)


# ==============================================================================
# 4. PARALLEL DOWNLOAD & MULTIPROCESSING DECOMPRESSION
# ==============================================================================

def _download_single_file(
    pdb_id: str,
    raw_dir: Path,
    file_format: str,
    session: requests.Session,
) -> tuple[str, bool, str]:
    """Downloads <pdb_id>.cif.gz or <pdb_id>.pdb.gz using HTTP Keep-Alive."""
    ext = "cif.gz" if file_format == "cif" else "pdb.gz"
    out_path = raw_dir / f"{pdb_id}.{ext}"

    if out_path.exists() and out_path.stat().st_size > 100:
        return pdb_id, True, "cached"

    url = f"{FILES_BASE_URL}/{pdb_id}.{ext}"
    try:
        with session.get(url, stream=True, timeout=45) as resp:
            if resp.status_code == 404:
                return pdb_id, False, "404_not_found"
            resp.raise_for_status()
            tmp_path = out_path.with_suffix(".tmp")
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            tmp_path.replace(out_path)
        return pdb_id, True, "downloaded"
    except Exception as exc:
        return pdb_id, False, f"error:{type(exc).__name__}"


def _decompress_worker(task: tuple[str, str, bool]) -> tuple[str, bool]:
    """Multiprocessing worker to decompress .gz into .cif/.pdb."""
    gz_path_str, out_path_str, remove_gz = task
    gz_path = Path(gz_path_str)
    out_path = Path(out_path_str)

    if out_path.exists() and out_path.stat().st_size > 100:
        if remove_gz and gz_path.exists():
            gz_path.unlink()
        return out_path.name, True

    try:
        with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out, length=131072)
        if remove_gz:
            gz_path.unlink()
        return out_path.name, True
    except Exception:
        return out_path.name, False


# ==============================================================================
# 5. MAIN PIPELINE
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fast RCSB PDB Search, GraphQL Filtering & Parallel Downloader"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("rcsb_dataset"), help="Корневая папка для сохранения pdb_df.csv и data/")
    parser.add_argument("--format", choices=("cif", "pdb"), default="cif", help="Формат файлов (cif рекомендуется)")
    parser.add_argument("--res-good", type=float, default=2.0, help="Макс. разрешение для good-структур (A)")
    parser.add_argument("--res-bad-min", type=float, default=3.5, help="Мин. разрешение для bad-структур (A)")
    parser.add_argument("--res-bad-max", type=float, default=6.0, help="Макс. разрешение для bad-структур (A)")
    parser.add_argument("--max-atoms", type=int, default=12000, help="Макс. число атомов в депозиции")
    parser.add_argument("--max-good-per-uid", type=int, default=2, help="Макс. число good-структур на один UniProt ID")
    parser.add_argument("--max-bad-per-uid", type=int, default=5, help="Макс. число bad-структур на один UniProt ID")
    parser.add_argument("--max-uniprots", type=int, default=None, help="Ограничить число уникальных белков")
    parser.add_argument("--download-workers", type=int, default=16, help="Число потоков для скачивания по сети")
    parser.add_argument("--cpu-workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="Число процессов multiprocessing для распаковки")
    parser.add_argument("--keep-gz", action="store_true", help="Сохранять сжатые .gz файлы")
    parser.add_argument("--metadata-only", action="store_true", help="Только собрать pdb_df.csv без скачивания файлов")
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.perf_counter()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    session = create_retrying_session(pool_maxsize=args.download_workers + 4)

    logger.info(f"1/4 Поиск кандидатов в RCSB Search API (good < {args.res_good} A, bad: {args.res_bad_min}..{args.res_bad_max} A)...")
    good_ids = query_rcsb_entry_ids(session, res_min=0.1, res_max=args.res_good)
    bad_ids = query_rcsb_entry_ids(session, res_min=args.res_bad_min, res_max=args.res_bad_max)
    all_candidate_ids = sorted(set(good_ids) | set(bad_ids))
    logger.info(f"Найдено кандидатов: good={len(good_ids)}, bad={len(bad_ids)}, всего уникальных={len(all_candidate_ids)}")

    logger.info("2/4 Загрузка метаданных и UniProt ID через RCSB GraphQL API...")
    raw_meta_df = fetch_graphql_metadata(
        session,
        all_candidate_ids,
        batch_size=500,
        max_atoms=args.max_atoms,
    )
    logger.info(f"После фильтрации по одному UniProt и числу атомов осталось: {len(raw_meta_df)} структур")

    logger.info("3/4 Формирование сбалансированной выборки пар good <-> bad...")
    selected_df = select_balanced_dataset(
        raw_meta_df,
        res_good=args.res_good,
        res_bad_min=args.res_bad_min,
        res_bad_max=args.res_bad_max,
        max_good_per_uid=args.max_good_per_uid,
        max_bad_per_uid=args.max_bad_per_uid,
        max_uniprots=args.max_uniprots,
    )

    n_uids = selected_df["uniprot_id"].nunique() if not selected_df.empty else 0
    n_good = int((selected_df["class"] == "good").sum()) if not selected_df.empty else 0
    n_bad = int((selected_df["class"] == "bad").sum()) if not selected_df.empty else 0
    logger.info(f"Отобрано: {len(selected_df)} структур ({n_good} good, {n_bad} bad) по {n_uids} уникальным UniProt ID")

    csv_path = args.output_dir / "pdb_df.csv"
    selected_df.to_csv(csv_path, index=True)
    logger.info(f"Таблица метаданных сохранена в: {csv_path}")

    if args.metadata_only or selected_df.empty:
        logger.info(f"Завершено за {time.perf_counter() - t0:.2f} сек.")
        return

    pdb_list = sorted(selected_df["pdb"].unique())
    logger.info(f"4/4 Параллельное скачивание {len(pdb_list)} файлов ({args.format}.gz, threads={args.download_workers})...")

    downloaded_gz: list[Path] = []
    stats = {"downloaded": 0, "cached": 0, "failed": 0}
    ext_gz = "cif.gz" if args.format == "cif" else "pdb.gz"

    with ThreadPoolExecutor(max_workers=args.download_workers) as executor:
        futures = {
            executor.submit(_download_single_file, pdb, data_dir, args.format, session): pdb
            for pdb in pdb_list
        }
        for idx, fut in enumerate(as_completed(futures), 1):
            pdb_id, ok, status = fut.result()
            if ok:
                stats[status] = stats.get(status, 0) + 1
                downloaded_gz.append(data_dir / f"{pdb_id}.{ext_gz}")
            else:
                stats["failed"] += 1
                logger.debug(f"Не удалось скачать {pdb_id}: {status}")

            if idx % 200 == 0 or idx == len(pdb_list):
                logger.info(
                    f"    Прогресс загрузки: {idx}/{len(pdb_list)} "
                    f"(скачано: {stats['downloaded']}, из кэша: {stats['cached']}, ошибок: {stats['failed']})"
                )

    if not args.keep_gz and downloaded_gz:
        logger.info(f"Параллельная распаковка {len(downloaded_gz)} архивов (processes={args.cpu_workers})...")
        decomp_tasks = [
            (str(gz), str(gz.with_suffix("")), True)
            for gz in downloaded_gz
            if gz.exists()
        ]
        ok_decomp = 0
        with ProcessPoolExecutor(max_workers=args.cpu_workers) as pool:
            for _, ok in pool.map(_decompress_worker, decomp_tasks, chunksize=16):
                if ok:
                    ok_decomp += 1
        logger.info(f"Распаковано файлов: {ok_decomp}/{len(decomp_tasks)}")

    valid_pdbs = {
        p.name.split(".")[0].upper()
        for p in data_dir.iterdir()
        if p.is_file() and p.stat().st_size > 100
    }
    final_df = selected_df[selected_df["pdb"].isin(valid_pdbs)].reset_index(drop=True)
    final_df.to_csv(csv_path, index=True)

    elapsed = time.perf_counter() - t0
    logger.info("=" * 65)
    logger.info(f"СБОР ДАТАСЕТА ЗАВЕРШЁН ЗА {elapsed:.2f} СЕК")
    logger.info(f"Итоговый CSV: {csv_path} ({len(final_df)} структур, {final_df['uniprot_id'].nunique()} UniProt ID)")
    logger.info(f"Папка со структурами: {data_dir.resolve()}")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
    
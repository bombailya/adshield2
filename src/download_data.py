"""Воспроизводимая загрузка реальных открытых датасетов AdShield KZ.

Запуск: python -m src.download_data
Все файлы сохраняются в data/raw/. Повторный запуск пропускает уже скачанные файлы.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

RAW_DIR = Path("data/raw")

DATASETS: dict[str, str] = {
    "phishing_url_train.parquet": (
        "https://huggingface.co/datasets/pirocheto/phishing-url/resolve/main/data/train.parquet"
    ),
    "phishing_url_test.parquet": (
        "https://huggingface.co/datasets/pirocheto/phishing-url/resolve/main/data/test.parquet"
    ),
    "openphish_feed.txt": (
        "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"
    ),
    "emscad_jobs.csv": (
        "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv"
    ),
    "conpro_bad_ads.csv": (
        "https://raw.githubusercontent.com/eric-zeng/conpro-bad-ads-data/master/dataset.csv"
    ),
    "difraud_phishing_train.jsonl": (
        "https://huggingface.co/datasets/redasers/difraud/resolve/main/phishing/train.jsonl"
    ),
    "difraud_phishing_test.jsonl": (
        "https://huggingface.co/datasets/redasers/difraud/resolve/main/phishing/test.jsonl"
    ),
    "difraud_job_train.jsonl": (
        "https://huggingface.co/datasets/redasers/difraud/resolve/main/job_scams/train.jsonl"
    ),
    "difraud_job_test.jsonl": (
        "https://huggingface.co/datasets/redasers/difraud/resolve/main/job_scams/test.jsonl"
    ),
}


def download_file(url: str, dest: Path, timeout: int = 120, attempts: int = 2) -> int:
    """Скачивает файл потоком, проверяя непустой размер."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
                resp.raise_for_status()
                size = 0
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 64):
                        if chunk:
                            f.write(chunk)
                            size += len(chunk)
                if size == 0:
                    raise ValueError(f"Empty download from {url}")
            tmp.replace(dest)
            return size
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            print(f"[retry {attempt}/{attempts}] {dest.name}: {exc}", flush=True)
    raise RuntimeError(f"Не удалось скачать {dest.name} из {url}: {last_err}")


def ensure_all_datasets(raw_dir: Path = RAW_DIR, force: bool = False) -> dict[str, dict]:
    """Гарантирует наличие всех 9 реальных датасетов в data/raw/."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for filename, url in DATASETS.items():
        dest = raw_dir / filename
        if dest.exists() and dest.stat().st_size > 0 and not force:
            size = dest.stat().st_size
            print(f"[skip] {filename} ({size / 1024:.1f} KB)", flush=True)
            summary[filename] = {"bytes": size, "status": "cached", "url": url}
            continue
        print(f"[download] {filename} ...", flush=True)
        size = download_file(url, dest)
        print(f"[ok] {filename} ({size / 1024:.1f} KB)", flush=True)
        summary[filename] = {"bytes": size, "status": "downloaded", "url": url}

    manifest = raw_dir / "manifest.json"
    manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ensure_all_datasets()

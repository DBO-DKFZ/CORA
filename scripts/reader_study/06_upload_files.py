"""
Upload reader-study source files and save a URL map to file_urls.json.

Keys in the map: "{group_name}/{stem}"  e.g. "group_01/case_01_source_1"
Values: public URL string.

Re-running is safe — already-uploaded files are skipped.

For ImgBB (PNG):   add IMGBB_API_KEY to .env
For R2    (PDF):   add R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY,
                       R2_BUCKET_NAME, R2_PUBLIC_URL to .env
"""

import argparse
import base64
import json
import os
import time
from pathlib import Path

import boto3
import requests
from botocore.config import Config
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
UPLOAD_BACKEND = "r2"   # "imgbb" (PNG) | "r2" (PDF)

INPUT_DIR = Path("./reader_studies/dermatology/materials/de")
URL_MAP   = INPUT_DIR / "file_urls.json"

# Local groups use the language-neutral group_XX convention. Keep German files
# under their existing group_XX_de remote keys so published URLs remain stable
# and never collide with the English materials.
REMOTE_GROUP_SUFFIX = "_de"

# Bucket-level namespace for a study, e.g. "gastroenterology_mcq". Empty keeps the
# dermatology keys ("group_01_de/...") unchanged. Any other study MUST set one:
# without it its group_01 would overwrite dermatology's live group_01 PDFs.
REMOTE_PREFIX = ""

# Set to a list of group names to upload only those, or None for all.
GROUPS_TO_UPLOAD: list[str] | None = ["group_19", "group_20"]
# ──────────────────────────────────────────────────────────────────────────────

_BACKEND_EXT = {"imgbb": "png", "r2": "pdf"}


# ── ImgBB ──────────────────────────────────────────────────────────────────────
def _remote_group_name(path: Path) -> str:
    if REMOTE_PREFIX:
        return f"{REMOTE_PREFIX}/{path.parent.name}"
    return f"{path.parent.name}{REMOTE_GROUP_SUFFIX}"


def _imgbb_upload(path: Path) -> str:
    api_key = os.environ["IMGBB_API_KEY"]
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    resp = requests.post(
        "https://api.imgbb.com/1/upload",
        data={"key": api_key, "image": b64, "name": f"{_remote_group_name(path)}_{path.stem}"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("success"):
        raise RuntimeError(f"ImgBB error for {path.name}: {data}")
    return data["data"]["url"]


# ── Cloudflare R2 ──────────────────────────────────────────────────────────────
def _make_r2_client():
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )


def _r2_upload(path: Path, client) -> str:
    key = f"{_remote_group_name(path)}/{path.name}"
    client.upload_file(
        str(path),
        os.environ["R2_BUCKET_NAME"],
        key,
        ExtraArgs={"ContentType": "application/pdf"},
    )
    public_url = os.environ["R2_PUBLIC_URL"].rstrip("/")
    return f"{public_url}/{key}"


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    global INPUT_DIR, URL_MAP, GROUPS_TO_UPLOAD, REMOTE_PREFIX
    ap = argparse.ArgumentParser(description="Upload reader-study source files.")
    ap.add_argument("--input-dir", type=Path, default=None,
                    help=f"Materials root with group_XX/ subdirs (default: {INPUT_DIR})")
    ap.add_argument("--remote-prefix", default=None,
                    help="Bucket namespace for this study, e.g. gastroenterology_mcq. "
                         "Required with --input-dir so studies can't overwrite each other.")
    ap.add_argument("--groups", nargs="+", default=None,
                    help=f"Only upload these groups (default: {GROUPS_TO_UPLOAD or 'all'}; "
                         "with --input-dir: all)")
    args = ap.parse_args()
    if args.input_dir is not None:
        if not args.remote_prefix:
            ap.error("--remote-prefix is required with --input-dir")
        INPUT_DIR, GROUPS_TO_UPLOAD = args.input_dir, None
        URL_MAP = INPUT_DIR / "file_urls.json"
    if args.remote_prefix:
        REMOTE_PREFIX = args.remote_prefix.strip("/")
    if args.groups:
        GROUPS_TO_UPLOAD = args.groups

    ext = _BACKEND_EXT[UPLOAD_BACKEND]

    url_map: dict[str, str] = {}
    if URL_MAP.exists():
        with open(URL_MAP, encoding="utf-8") as f:
            url_map = json.load(f)
        print(f"Loaded {len(url_map)} existing entries from {URL_MAP}")

    files = sorted(INPUT_DIR.glob(f"group_*/*.{ext}"))
    if not files:
        raise FileNotFoundError(f"No .{ext} files found under {INPUT_DIR}/group_*/")
    if GROUPS_TO_UPLOAD is not None:
        files = [p for p in files if p.parent.name in GROUPS_TO_UPLOAD]

    pending = [p for p in files if f"{p.parent.name}/{p.stem}" not in url_map]
    print(f"{len(files)} total files, {len(pending)} to upload  [backend: {UPLOAD_BACKEND}]")
    if pending:
        print(f"  remote keys like: {_remote_group_name(pending[0])}/{pending[0].name}")

    r2_client = _make_r2_client() if UPLOAD_BACKEND == "r2" else None

    for path in tqdm(pending, desc="Uploading"):
        key = f"{path.parent.name}/{path.stem}"
        try:
            if UPLOAD_BACKEND == "imgbb":
                url_map[key] = _imgbb_upload(path)
                time.sleep(0.1)
            else:
                url_map[key] = _r2_upload(path, r2_client)
        except Exception as e:
            print(f"\n  FAILED {key}: {e}")
            continue

        with open(URL_MAP, "w", encoding="utf-8") as f:
            json.dump(url_map, f, indent=2)

    print(f"\nDone. {len(url_map)} URLs saved to {URL_MAP}")


if __name__ == "__main__":
    main()

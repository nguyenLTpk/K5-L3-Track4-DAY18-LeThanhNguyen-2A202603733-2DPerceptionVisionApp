"""Thu thập và sàng lọc ảnh mở đa nguồn từ Wikimedia Commons.

Lọc theo license mở (CC0 / Public domain / CC BY / CC BY-SA), loại icon/biểu đồ/ảnh người,
chuẩn hoá xoay EXIF, khử trùng lặp bằng dHash và nhóm nguồn theo tác giả (author_key).
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "runs" / "raw_pool"
USER_AGENT = "AI20K-Day18-SmartSort/1.0 (https://github.com/VinUni-AI20k)"

ALLOWED_LICENSE_PREFIXES = (
    "CC0",
    "Public domain",
    "CC BY ",
    "CC BY-SA ",
    "CC-BY-",
)

REJECT_KEYWORDS = re.compile(
    r"\b(icon|logo|symbol|flag|diagram|chart|map|banner|poster|boy|girl|man|woman|"
    r"person|people|portrait|selfie|crowd|worker|factory|plant|museum|building|"
    r"station|stamp|coin|banknote|truck|lorry|bin|dumpster|landfill|machine|vending|"
    r"advertising|advert|billboard|patent|drawing|sketch|cartoon|illustration)\b",
    re.I,
)

QUERIES: dict[str, list[tuple[str, str]]] = {
    "chai_nhua": [
        ("cat", "Category:Plastic_bottles"),
        ("cat", "Category:PET_bottles"),
        ("cat", "Category:Water_bottles"),
        ("search", "empty plastic bottle"),
        ("search", "plastic water bottle"),
        ("search", "mineral water bottle plastic"),
    ],
    "lon_nhom": [
        ("cat", "Category:Beverage_cans"),
        ("cat", "Category:Aluminium_cans"),
        ("cat", "Category:Soft_drink_cans"),
        ("search", "soda can aluminum"),
        ("search", "beverage can crushed"),
        ("search", "beer can aluminum"),
    ],
    "hop_giay": [
        ("cat", "Category:Milk_cartons"),
        ("cat", "Category:Tetra_Pak"),
        ("search", "milk carton"),
        ("search", "juice carton"),
        ("search", "tetra pak drink carton"),
        ("search", "beverage carton"),
    ],
    "hard_negative": [
        ("cat", "Category:Glass_bottles"),
        ("cat", "Category:Coffee_mugs"),
        ("search", "empty glass bottle"),
    ],
}

TARGET_LIMITS = {
    "chai_nhua": 55,
    "lon_nhom": 55,
    "hop_giay": 55,
    "hard_negative": 18,
}


def strip_html(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(raw or ""))
    return re.sub(r"\s+", " ", text).strip()


def normalize_author(artist_raw: str, title: str) -> str:
    clean = strip_html(artist_raw)
    if not clean or clean.lower() in {"unknown", "unknown author", "anonymous"}:
        stem = re.sub(r"\d+", "", Path(title).stem).strip(" _-")[:24]
        return f"anon_{hashlib.sha1(stem.encode('utf-8')).hexdigest()[:8]}"
    key = re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_")[:32]
    return key or f"auth_{hashlib.sha1(clean.encode('utf-8')).hexdigest()[:8]}"


def dhash_hex(img: Image.Image, size: int = 8) -> str:
    gray = img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    bits = []
    for row in range(size):
        offset = row * (size + 1)
        for col in range(size):
            bits.append("1" if pixels[offset + col] < pixels[offset + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def fetch_json(params: dict) -> dict:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 3:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    return {}


def download_bytes(url: str) -> bytes | None:
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except Exception:
            return None
    return None


def license_ok(lic: str) -> bool:
    return any(lic.startswith(prefix) for prefix in ALLOWED_LICENSE_PREFIXES)


def collect() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    seen_pageids: set[str] = set()
    seen_hashes: list[str] = []
    rows: list[dict[str, str]] = []

    for cls, qlist in QUERIES.items():
        cls_dir = RAW_DIR / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        limit = TARGET_LIMITS[cls]
        print(f"--- Collecting {cls} (target {limit}) ---")

        for kind, qstr in qlist:
            if count >= limit:
                break
            params = {
                "action": "query",
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 640,
                "format": "json",
            }
            if kind == "cat":
                params.update({
                    "generator": "categorymembers",
                    "gcmtitle": qstr,
                    "gcmtype": "file",
                    "gcmlimit": 45,
                })
            else:
                params.update({
                    "generator": "search",
                    "gsrsearch": f"filetype:bitmap {qstr}",
                    "gsrnamespace": 6,
                    "gsrlimit": 45,
                })

            try:
                data = fetch_json(params)
            except Exception as exc:
                print(f"  query error ({qstr}): {exc}")
                time.sleep(1.5)
                continue

            pages = data.get("query", {}).get("pages", {})
            for pid, page in sorted(pages.items(), key=lambda kv: int(kv[0])):
                if count >= limit:
                    break
                if pid in seen_pageids:
                    continue
                title = page.get("title", "")
                ii = page.get("imageinfo", [{}])[0]
                mime = ii.get("mime", "")
                if mime not in ("image/jpeg", "image/png", "image/webp"):
                    continue
                w, h = int(ii.get("width", 0)), int(ii.get("height", 0))
                if min(w, h) < 260 or max(w, h) / max(1, min(w, h)) > 2.6:
                    continue

                meta = ii.get("extmetadata", {})
                lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
                if not license_ok(lic):
                    continue

                desc = strip_html(meta.get("ImageDescription", {}).get("value", ""))
                if REJECT_KEYWORDS.search(f"{title} {desc}"):
                    continue

                dl_url = ii.get("thumburl") or ii.get("url")
                if not dl_url:
                    continue
                raw_bytes = download_bytes(dl_url)
                time.sleep(0.25)
                if not raw_bytes:
                    continue

                try:
                    img = Image.open(io.BytesIO(raw_bytes))
                    img = ImageOps.exif_transpose(img).convert("RGB")
                except Exception:
                    continue

                if max(img.size) > 720:
                    img.thumbnail((720, 720), Image.Resampling.LANCZOS)
                if min(img.size) < 200:
                    continue

                dh = dhash_hex(img)
                if any(hamming_hex(dh, prev) <= 6 for prev in seen_hashes):
                    continue

                seen_pageids.add(pid)
                seen_hashes.append(dh)
                count += 1

                author_key = normalize_author(meta.get("Artist", {}).get("value", ""), title)
                fname = f"{cls}_{author_key}_{pid}.jpg"
                out_path = cls_dir / fname
                img.save(out_path, format="JPEG", quality=92)

                rows.append({
                    "image_id": fname,
                    "primary_class": cls,
                    "author_key": author_key,
                    "pageid": str(pid),
                    "wikimedia_title": title,
                    "source_url": ii.get("descriptionurl", dl_url),
                    "license": lic,
                    "width": str(img.width),
                    "height": str(img.height),
                    "dhash": dh,
                    "query": qstr,
                })
            time.sleep(0.7)
        print(f"  collected {count} images for {cls}")

    manifest = RAW_DIR / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} total candidate images to {manifest}")


if __name__ == "__main__":
    collect()

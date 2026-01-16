#!/usr/bin/env python3
# scripts/fetch_frageladan.py
import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import html
import requests
from bs4 import BeautifulSoup

# Setting up paths where data lives
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "frageladan"
PAGES_RAW_DIR = RAW_DIR / "api_pages_raw"
PAGES_CLEAN_DIR = RAW_DIR / "api_pages_clean"
OUT_DIR = RAW_DIR / "exports"
for d in [RAW_DIR, PAGES_RAW_DIR, PAGES_CLEAN_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Regex to remove non-printing control characters
CTRL_RE = re.compile(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]')

def strip_controls(s: str) -> str:
    return CTRL_RE.sub("", s)

def html_to_text(s: str) -> str:
    # Converting HTML to clean text
    # 1. Unescape entities
    s = html.unescape(s or "")
    # 2. Fix newlines
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # 3. Strip tags
    text = BeautifulSoup(s, "lxml").get_text(separator="\n")
    # 4. Collapse whitespace but keep paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return strip_controls(text).strip()

def clean_faq_item(item: Dict[str, Any]) -> Dict[str, Any]:
    # Extracting only ID and text fields
    return {
        "id": item.get("id"),
        "published_question": html_to_text(item.get("published_question") or ""),
        "published_answer": html_to_text(item.get("published_answer") or ""),
    }

# API helpers
def build_page_url(base: str, info_set: int, page: int) -> str:
    base = base.rstrip("/")
    return f"{base}/v1/get-frequently-asked-questions/{info_set}/{page}/"

def fetch_json(url: str, session: Optional[requests.Session] = None, timeout: int = 30) -> Dict[str, Any]:
    s = session or requests.Session()
    r = s.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()

def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# Main logic
def fetch_first_and_total(base: str, info_set: int, page: int = 1) -> Dict[str, Any]:
    # Fetching the first page to find out total page count
    url = build_page_url(base, info_set, page)
    data = fetch_json(url)
    save_json(PAGES_RAW_DIR / f"page_{page:04d}.json", data)
    return data

def clean_and_save_page(data: Dict[str, Any], page: int) -> Dict[str, Any]:
    # Saving a clean version of the data immediately
    faqs = data.get("frequently_asked_questions", []) or []
    cleaned = [clean_faq_item(x) for x in faqs]
    out = {
        "information_set_id": data.get("information_set_id"),
        "page": data.get("page"),
        "page_size": data.get("page_size"),
        "total_faq_count": data.get("total_faq_count"),
        "total_page_count": data.get("total_page_count"),
        "returned_faq_count": len(cleaned),
        "frequently_asked_questions": cleaned,
    }
    save_json(PAGES_CLEAN_DIR / f"page_{page:04d}.json", out)
    return out

def fetch_all_pages(base: str, info_set: int, delay_sec: float = 0.25) -> List[Path]:
    session = requests.Session()
    
    # Page 1
    first = fetch_json(build_page_url(base, info_set, 1), session=session)
    save_json(PAGES_RAW_DIR / "page_0001.json", first)
    clean_and_save_page(first, 1)
    
    total_pages = first.get("total_page_count")
    if not isinstance(total_pages, int) or total_pages < 1:
        total_pages = 1

    print(f"[info] Total pages: {total_pages}")
    saved = [PAGES_CLEAN_DIR / "page_0001.json"]

    # Pages 2..N
    page = 2
    while True:
        if total_pages and page > total_pages:
            break
        url = build_page_url(base, info_set, page)
        try:
            data = fetch_json(url, session=session)
        except requests.HTTPError as e:
            print(f"[warn] Error on page {page}: {e}. Stopping.")
            break
        except requests.RequestException as e:
            print(f"[warn] Network error page {page}: {e}. Retrying.")
            time.sleep(1.0)
            continue

        save_json(PAGES_RAW_DIR / f"page_{page:04d}.json", data)
        cleaned = clean_and_save_page(data, page)
        saved.append(PAGES_CLEAN_DIR / f"page_{page:04d}.json")

        returned = cleaned.get("returned_faq_count", 0)
        if returned == 0 and not first.get("total_page_count"):
            print(f"[info] Page {page} empty. Stopping.")
            break

        page += 1
        time.sleep(delay_sec)

    return saved

def assemble_qna_texts(clean_files: List[Path]) -> None:
    """
    Creating a single file with ID and Text for the next steps.
    Text = Question + Answer.
    """
    seen = set()
    jsonl_path = OUT_DIR / "qna_texts.jsonl"
    txt_path = OUT_DIR / "qna_texts.txt"
    csv_path = OUT_DIR / "qna_texts.csv"

    import csv
    with open(jsonl_path, "w", encoding="utf-8") as jf, \
         open(txt_path, "w", encoding="utf-8") as tf, \
         open(csv_path, "w", encoding="utf-8", newline="") as cf:

        writer = csv.writer(cf)
        writer.writerow(["id", "text"])

        for path in sorted(clean_files):
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for item in data.get("frequently_asked_questions", []):
                qid = item.get("id")
                if qid in seen:
                    continue
                seen.add(qid)

                question = item.get("published_question") or ""
                answer = item.get("published_answer") or ""
                text = (question + ("\n\n" if question and answer else "") + answer).strip()

                row = {"id": qid, "text": text}

                jf.write(json.dumps(row, ensure_ascii=False) + "\n")
                tf.write(text + "\n\n")
                writer.writerow([row["id"], row["text"]])

    print(f"[ok] processed {len(seen)} unique entries.")

# CLI entry point
def main():
    ap = argparse.ArgumentParser(description="Fetch and clean Frågelådan FAQs.")
    ap.add_argument("--base", required=True, help="Base URL")
    ap.add_argument("--info-set", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.25)
    ap.add_argument("--only-first", action="store_true", help="Fetch only first page for testing")
    args = ap.parse_args()

    if args.only_first:
        data = fetch_first_and_total(args.base, args.info_set, page=1)
        clean_and_save_page(data, 1)
        files = [PAGES_CLEAN_DIR / "page_0001.json"]
    else:
        files = fetch_all_pages(args.base, args.info_set, delay_sec=args.delay)

    assemble_qna_texts(files)
    print("[done] Finished.")

if __name__ == "__main__":
    main()

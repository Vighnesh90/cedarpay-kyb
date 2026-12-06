"""Freeze the CedarGuard panel from the official public Find it again! archive."""

import argparse
import ast
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


ROOT = Path(__file__).resolve().parent
SOURCE = "https://l3i-share.univ-lr.fr/2023Finditagain/"
ARCHIVE = SOURCE + "findit2.zip"
ARCHIVE_SHA = "6f8c6f134951956627edcc06c7e8fc298abb9e984073ab193174aee204d46261"
RETRIEVED = "2026-12-06"
REVISION = "Official findit2.zip, Last-Modified 2025-10-16, SHA-256 " + ARCHIVE_SHA
SOURCE_NAME = "Find it again! (ICDAR 2023)"
RIGHTS = (
    "Public author release for benchmarking. Source release and ZIP contain no separate licence notice. "
    "Use locally for research evaluation with attribution and keep receipt images outside the repository. "
    "The underlying SROIE competition source is documented separately."
)
METHODS = {
    "CPI": "within-document copy-paste",
    "CPO": "cross-document copy-paste",
    "IMI": "font imitation",
    "CUT": "text removal",
    "PIX": "freehand pixel modification",
    "Autre": "other edit",
}
PRIVATE_FIELDS = re.compile(
    r"\b(?:customer|card\s*holder|patient|buyer|payer|member|recipient|guest|purchaser|"
    r"cashier|employee)\s+(?:full\s+)?(?:name|id|(?:mobile|phone)(?:\s+no)?|email)\b|"
    r"\b(?:passport\s*(?:no|number)|identity\s*card|national\s*id|nr ic|nric)\b|"
    r"\b[A-Z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|icloud)\.[A-Z.]+\b",
    re.IGNORECASE,
)


def stable_key(value):
    return hashlib.sha256(f"cedarguard-findit-v1/{value}".encode()).hexdigest()


def payment_number(text):
    for value in re.findall(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)", text):
        digits = [int(ch) for ch in value if ch.isdigit()]
        check = sum(d if i % 2 == 0 else ((2 * d - 1) % 9 + 1 if d else 0)
                    for i, d in enumerate(reversed(digits)))
        if check % 10 == 0:
            return True
    return False


def methods_for(row):
    if row["forged"] != "1":
        return ()
    try:
        annotation = ast.literal_eval(row["forgery annotations"])
        methods = set()
        for region in annotation["regions"]:
            attributes = region["region_attributes"]
            if attributes.get("Original area") == "yes":
                continue
            area = attributes.get("Modified area", {})
            if isinstance(area, str):
                area = {area: True}
            if isinstance(area, dict):
                methods.update(METHODS[method] for method, present in area.items() if present and method in METHODS)
        return tuple(sorted(methods))
    except (KeyError, SyntaxError, TypeError, ValueError):
        return ()


def read_candidates(archive):
    rows = []
    for publisher_split in ("train", "val", "test"):
        data = archive.read(f"findit2/{publisher_split}.txt").decode("utf-8-sig")
        for row in csv.DictReader(io.StringIO(data)):
            if not re.fullmatch(r"[A-Za-z0-9_-]+\.png", row["image"]) or row["forged"] not in {"0", "1"}:
                raise ValueError("Unexpected filename or label in the publisher's split table.")
            rows.append({**row, "publisher_split": publisher_split})

    counts = Counter(row["image"] for row in rows)
    rejected = Counter()
    candidates = []
    for row in rows:
        filename, split = row["image"], row["publisher_split"]
        if counts[filename] != 1:
            rejected["repeated source filename"] += 1
            continue
        source_member = f"findit2/{split}/{filename}"
        transcription_member = source_member.removesuffix(".png") + ".txt"
        try:
            text = archive.read(transcription_member).decode("utf-8", errors="replace")
            size = archive.getinfo(source_member).file_size
        except KeyError:
            rejected["missing source image or transcript"] += 1
            continue
        with archive.open(source_member) as image_data, Image.open(image_data) as image:
            if image.format != "PNG" or image.width * image.height > 24_000_000 or size > 12_000_000:
                rejected["outside application image intake limits"] += 1
                continue
        if PRIVATE_FIELDS.search(text) or payment_number(text):
            rejected["potential private detail in published transcript"] += 1
            continue
        manipulated = row["forged"] == "1"
        methods = methods_for(row)
        if manipulated and not methods:
            rejected["missing usable manipulation annotation"] += 1
            continue
        first_line = next((line for line in text.splitlines() if re.search(r"[A-Za-z]{4}", line)), "")
        merchant_header = re.sub(r"[^a-z]", "", first_line.casefold())[:44]
        annotations = []
        if row["handwritten annotation"] == "1":
            annotations.append("handwritten")
        if row["digital annotation"] == "1":
            annotations.append("digital")
        candidates.append({"source_member": source_member, "publisher_split": split,
                           "split": "holdout" if split == "test" else "development", "manipulated": manipulated,
                           "annotations": annotations, "methods": methods, "source_group": filename[:-4],
                           "merchant_header": merchant_header or filename})
    return candidates, rejected


def sample_group(candidates, count, manipulated):
    method_counts = Counter(method for case in candidates for method in case["methods"])
    strata = defaultdict(deque)
    for candidate in sorted(candidates, key=lambda case: stable_key(case["source_member"])):
        if manipulated:
            stratum = min(candidate["methods"], key=lambda name: (method_counts[name], name))
        else:
            stratum = ", ".join(candidate["annotations"]) or "unmarked"
        strata[stratum].append(candidate)

    selected = []
    seen_merchants = set()
    deferred = deque()
    keys = sorted(strata, key=lambda name: (len(strata[name]), name))
    while len(selected) < count and any(strata.values()):
        for key in keys:
            while strata[key] and len(selected) < count:
                candidate = strata[key].popleft()
                if candidate["merchant_header"] in seen_merchants:
                    deferred.append(candidate)
                    continue
                selected.append(candidate)
                seen_merchants.add(candidate["merchant_header"])
                break
    selected.extend(list(deferred)[:count - len(selected)])
    if len(selected) != count:
        raise ValueError("Insufficient diverse candidates for the requested evaluation cell.")
    return selected


def freeze(archive_path, output):
    with archive_path.open("rb") as stream:
        original_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if original_sha != ARCHIVE_SHA:
        raise ValueError("The source archive does not match the frozen author release.")
    snapshots = output / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    records = []
    checksums = set()
    with ZipFile(archive_path) as archive:
        candidates, rejected = read_candidates(archive)
        for split, count in (("development", 50), ("holdout", 10)):
            for manipulated in (False, True):
                selected = sample_group([case for case in candidates if case["split"] == split
                                         and case["manipulated"] == manipulated], count, manipulated)
                for case in selected:
                    member = case["source_member"]
                    source = archive.read(member)
                    sha = hashlib.sha256(source).hexdigest()
                    if sha in checksums:
                        raise ValueError("A duplicate document image was selected.")
                    checksums.add(sha)
                    case_id = f"CG-{stable_key(member)[:12].upper()}"
                    path = snapshots / f"{case_id}.png"
                    with Image.open(io.BytesIO(source)) as image:
                        if image.format != "PNG" or image.width * image.height > 24_000_000 or len(source) > 12_000_000:
                            raise ValueError(f"Source image {case_id} is outside ingestion limits.")
                        image.verify()
                    path.write_bytes(source)
                    methods = ", ".join(case["methods"]) if manipulated else None
                    records.append({"id": case_id, "split": split, "source_type": "real_world", "dataset_name": SOURCE_NAME,
                                    "source_url": SOURCE, "revision": REVISION, "retrieved_on": RETRIEVED,
                                    "answer_provenance": "Author-supplied forged label in the published split table.",
                                    "evidence_mode": "saved public benchmark snapshot", "path": path.relative_to(output).as_posix(),
                                    "group": case["source_group"], "manipulated": manipulated, "sha256": sha,
                                    "source_member": member, "publisher_split": case["publisher_split"],
                                    "alteration_origin": "researcher_constructed" if manipulated else "none",
                                    "manipulation_type": methods, "legitimate_annotations": case["annotations"],
                                    "document_type": "scanned receipt"})
    records.sort(key=lambda record: (record["split"], record["id"]))
    manifest = {"name": SOURCE_NAME, "dataset_version": "findit2-2025-10-16-cedarguard-v1",
                "assessment_date": RETRIEVED, "source_url": SOURCE, "archive_url": ARCHIVE, "archive_sha256": ARCHIVE_SHA,
                "rights": RIGHTS, "rights_url": SOURCE, "screened_out": dict(rejected), "cases": records}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(Counter((case["split"], case["manipulated"]) for case in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official findit2.zip downloaded from the authors")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    freeze(args.archive, args.out)


if __name__ == "__main__":
    main()

"""Policy, document intake, decision gate and reversible fictional account state."""
import hashlib
import io
import json
import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 12 * 1024 * 1024
MAX_PAGES = 240
MAX_MODEL_PAGES = 12
FIELDS = ("legal_name", "registration_number", "address", "expiry_date")
MONTHS = dict(zip(
    ("january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"),
    range(1, 13),
))
MONTHS.update({name[:3]: number for name, number in MONTHS.items()})
MONTHS.update(zip(
    ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
     "octubre", "noviembre", "diciembre"),
    range(1, 13),
))
OUTCOMES = {
    "pending": "Verification pending", "verified": "Automatically verified",
    "resubmit": "Document unacceptable", "rejected": "Verification rejected",
    "review": "Human review required", "more_evidence": "Additional evidence required",
    "error": "Verification unavailable", "human_verified": "Verified by Risk Operations",
}


def read_json(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text())


def tick():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def policy_reference_date(policy):
    return date.fromisoformat(policy["reference_date"]) if policy.get("reference_date") else datetime.now(timezone.utc).date()


def parse_source_date(value):
    """Interpret unambiguous year-first or English/Spanish named-month dates."""
    if not isinstance(value, str):
        return None
    value = value.strip().casefold()
    numeric = re.fullmatch(r"([0-9]{4})([-/.])([0-9]{1,2})\2([0-9]{1,2})", value)
    named = re.fullmatch(r"([a-z]+)\.?\s+([0-9]{1,2}),?\s+([0-9]{4})", value)
    day_first = re.fullmatch(r"([0-9]{1,2})\s+(?:de\s+)?([a-z]+)\.?,?\s+(?:de\s+)?([0-9]{4})", value)
    if numeric:
        year, _, month, day = numeric.groups()
    elif named:
        month, day, year = named.groups()
        month = MONTHS.get(month)
    elif day_first:
        day, month, year = day_first.groups()
        month = MONTHS.get(month)
    else:
        return None
    if month is None:
        return None
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


@dataclass(frozen=True)
class Document:
    name: str
    data: bytes
    mime: str
    pages: int
    selected: tuple[int, ...]

    def preview(self, page, zoom=1):
        if self.mime != "application/pdf":
            return self.data
        with pymupdf.open(stream=self.data, filetype="pdf") as pdf:
            source = pdf[page - 1]
            scale = min(zoom, 1800 / max(source.rect.width, source.rect.height, 1))
            return source.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")

    def pdf_payload(self):
        if self.pages == len(self.selected):
            return self.data
        with pymupdf.open(stream=self.data, filetype="pdf") as source:
            source.select([page - 1 for page in self.selected])
            return source.tobytes(garbage=4, deflate=True)

    def source_text(self, page):
        if self.mime == "application/pdf":
            with pymupdf.open(stream=self.data, filetype="pdf") as source:
                return source[page - 1].get_text()[:100_000]
        return ""


def ingest(name, data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a non-empty PDF, PNG or JPEG under 12 MB.")
    name = Path(name).name
    if data.startswith(b"%PDF-"):
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                pages = len(pdf)
                if pdf.needs_pass or pdf.is_repaired or not 1 <= pages <= MAX_PAGES:
                    raise ValueError("Use an intact, unlocked PDF with 1–240 pages.")
                if pages <= MAX_MODEL_PAGES:
                    selected = tuple(range(1, pages + 1))
                else:
                    anchors = {1, 2, pages}
                    terms = re.compile(r"registration|incorporat|legal name|address|expiry|domicilio|registro|vencimiento", re.I)
                    scores = []
                    for page in pdf:
                        text = page.get_text()[:40_000]
                        scores.append((len(terms.findall(text)), page.number + 1))
                    ranked = sorted(scores, key=lambda x: (-x[0], x[1]))
                    selected = tuple(sorted(anchors | set(
                        page for _, page in [item for item in ranked if item[1] not in anchors][:MAX_MODEL_PAGES - len(anchors)]
                    )))
            return Document(name, data, "application/pdf", pages, selected)
        except (RuntimeError, ValueError) as exc:
            raise ValueError("Use an intact, unlocked PDF with 1–240 pages.") from exc
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format not in {"PNG", "JPEG"} or source.width * source.height > 24_000_000:
                    raise ValueError("Use a PNG or JPEG under 24 megapixels.")
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((2200, 2200))
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=91)
        return Document(name, out.getvalue(), "image/jpeg", 1, (1,))
    except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("The document image could not be read.") from exc


def plain(value):
    return re.sub(r"[^\w ]", " ", value.casefold()).split()


def normalized(field, value):
    if field == "expiry_date":
        parsed = parse_source_date(value)
        return parsed.isoformat() if parsed else None
    parts = plain(value)
    if field == "address":
        equivalents = {"street": "st", "avenue": "ave", "road": "rd", "suite": "ste",
                       "boulevard": "blvd", "drive": "dr", "lane": "ln"}
        return " ".join(equivalents.get(p, p) for p in parts)
    if field == "legal_name" and parts:
        suffixes = {"incorporated": "inc", "corporation": "corp", "limited": "ltd"}
        return " ".join([*parts[:-1], suffixes.get(parts[-1], parts[-1])])
    if field == "registration_number":
        return "".join(parts)
    return " ".join(parts)


def compare(field, observed, submitted):
    if not observed or not plain(observed):
        return "Missing from document"
    if not submitted or not plain(submitted):
        return "Missing from application"
    observed_normalized = normalized(field, observed)
    if not observed_normalized or observed_normalized != normalized(field, submitted):
        return "Material mismatch"
    return "Exact match" if observed == submitted else "Normalized match"


def mask(field, value):
    if value is None:
        return "—"
    return f"••-•••{value[-4:]}" if field == "ein" else value


def new_case(profile, document):
    return {
        "profile": profile.copy(), "document": document, "outcome": "pending",
        "history": [{"time": tick(), "actor": "Merchant", "action": "Submitted synthetic evidence"}],
        "corrections": [], "audit": "Not selected", "decision": None,
    }


def valid_evidence(ref, document, require_text=False):
    if ref is None or ref.page not in document.selected or not plain(ref.snippet):
        return False
    return not require_text or contains_phrase(document.source_text(ref.page), ref.snippet)


def contains_phrase(source, phrase):
    words = " ".join(plain(phrase))
    return bool(words) and f" {words} " in f" {' '.join(plain(source))} "


def field_evidence_supported(item, doc):
    """Corroborate a complete source value for the fixture's labeled field layout."""
    if not item.value or item.certainty != "readable" or not valid_evidence(item.evidence, doc, True):
        return False
    value = plain(item.value)
    if not contains_phrase(item.evidence.snippet, item.value):
        return False
    source = doc.source_text(item.evidence.page)
    if item.name == "expiry_date":
        labeled, issue = source_expiry(source)
        return not issue and labeled is not None and parse_source_date(item.value) == labeled
    if item.name == "issuing_authority":
        return any(plain(issuer_caption(line)) == value for line in source.splitlines())
    return any(plain(line) == value for line in source.splitlines())


def incomplete_pagination(layer, pages):
    pagination = re.findall(
        r"^ *(?:filing )?page +(\d{1,4}) +of +(\d{1,4})(?=\s|[.,;:]|$)",
        layer, flags=re.I | re.M,
    )
    return any(1 <= int(page) <= int(total) > pages for page, total in pagination)


def source_expiry(layer):
    """Read explicit expiry labels from the text layer without guessing date formats."""
    label = re.compile(
        r"(?:expiry(?: date)?|expiration(?: date)?|date of expiry|date of expiration|"
        r"expires(?: on)?|valid until|valid through|fecha de vencimiento|fecha de caducidad|v[áa]lido hasta)"
        r"(?:\s*[:–—]\s*(.*)|\s+(.+))?", re.I,
    )
    lines = [line.strip() for line in layer.splitlines() if line.strip()]
    dates = set()
    for position, line in enumerate(lines):
        match = label.fullmatch(line)
        if not match:
            continue
        value = match[1] or match[2] or (lines[position + 1] if position + 1 < len(lines) else "")
        parsed = parse_source_date(value)
        if not parsed:
            return None, "The source expiry date needs independent interpretation."
        dates.add(parsed)
    if len(dates) > 1:
        return None, "The document contains conflicting labeled expiry dates."
    return next(iter(dates), None), None


def expiry_check(item, doc, layer, reference_date):
    expires, issue = source_expiry(layer)
    if issue:
        return "review", issue
    if item and item.value:
        if not expires or not field_evidence_supported(item, doc):
            return "review", "An expiry date was reported without reliable, labeled source evidence."
        if parse_source_date(item.value) != expires or (item.normalized and item.normalized != expires.isoformat()):
            return "review", "The extracted expiry date disagrees with the source date."
    if not expires:
        return "more_evidence", "Provide a document that states its expiry date."
    if expires < reference_date:
        return "resubmit", "The submitted document has expired."
    if not item or not item.value:
        return "review", "A specialist needs to confirm the printed expiry date."
    return None


def issuer_caption(line):
    return re.sub(
        r"^\s*(?:issued by(?:\s*:\s*|\s+|$)|(?:issuing authority|issuer|autoridad emisora|entidad emisora)"
        r"(?:\s*:\s*|\s*$))", "", line, flags=re.I,
    ).strip()


def document_header(source):
    """Keep the small heading and caption block before the labeled field grid."""
    headers = []
    field_start = re.compile(
        r"^(?:legal name|business legal name|legal business name|razón social|registration number|número de registro|"
        r"business address|registered address|registered business address|registered office address|"
        r"domicilio comercial|domicilio social|dirección registrada|expiry date|"
        r"expiration date|fecha de vencimiento|fecha de caducidad)\s*(?::|$)", re.I,
    )
    for line in source.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(headers) == 6 or field_start.match(line):
            break
        headers.append(line)
    return headers


def semantic_identification(policy, config, doc, extraction, result):
    """Apply the configured allowlist to Agent 1's source-supported semantic classification."""
    kind = extraction.document_kind
    result.update(kind=kind, category=kind, subtype=extraction.document_heading or "",
                  jurisdiction=extraction.jurisdiction)
    grounded = next((ref for ref in extraction.classification_evidence if valid_evidence(ref, doc, True)), None)
    if not grounded or kind == "unknown" or extraction.classification_uncertainty:
        result["uncertainty"] = "The document type could not be corroborated from the source."
        return result
    result["evidence"] = {"page": grounded.page, "snippet": grounded.snippet}
    if kind not in config["types"]:
        result.update(verdict="unacceptable", uncertainty="The document type is excluded by this policy.")
    jurisdictions = config.get("jurisdictions", [policy["country"]])
    if extraction.jurisdiction == "unknown":
        if result["verdict"] == "uncertain":
            result["uncertainty"] = "The issuing jurisdiction could not be established."
        return result

    issuer = next((item for item in extraction.fields if item.name == "issuing_authority"), None)
    if not issuer or not field_evidence_supported(issuer, doc):
        if result["verdict"] == "uncertain":
            result["uncertainty"] = "The issuing authority could not be corroborated from the source."
        return result
    captions = [issuer_caption(line) for line in document_header(doc.source_text(issuer.evidence.page))]
    allowed = {tuple(plain(value)) for value in config["issuers"]}
    known = {tuple(plain(value)) for rule in policy["requirements"].values() for value in rule["issuers"]}
    issuer_label = tuple(plain(issuer.value))
    if (issuer_label not in {tuple(plain(line)) for line in captions}
            or ({tuple(plain(line)) for line in captions} & known) - {issuer_label}):
        if result["verdict"] == "uncertain":
            result["uncertainty"] = "The issuer is missing or conflicts with another authority in the source header."
        return result
    result["issuer"] = issuer.value
    if result["verdict"] == "unacceptable":
        return result
    if extraction.jurisdiction not in jurisdictions:
        result.update(verdict="unacceptable", uncertainty="The issuing jurisdiction is excluded by this policy.")
    elif issuer_label not in allowed:
        result.update(verdict="unacceptable", uncertainty="The issuing authority is excluded by this policy.")
    else:
        result.update(verdict="acceptable", uncertainty=None)
    return result


def identify_document(policy, profile, doc, extraction):
    """Resolve eligibility with the configured policy and corroborated source evidence."""
    requirement = profile["requirement"]
    config = policy["requirements"].get(requirement, {})
    result = {
        "kind": "other", "subtype": "", "issuer": "", "language": getattr(extraction, "language", "Unknown"),
        "jurisdiction": "unknown", "requirement": requirement, "category": "", "verdict": "uncertain",
        "policy_id": config.get("id", ""), "evidence": None,
        "uncertainty": "The document heading could not be corroborated from the source header.",
    }
    if not config or profile.get("country") != policy["country"]:
        result["uncertainty"] = "No policy is configured for the selected jurisdiction and requirement."
        return result
    if hasattr(extraction, "classification_evidence"):
        return semantic_identification(policy, config, doc, extraction, result)
    # Historical extraction objects predate semantic evidence. Retain their original interpretation.
    heading = getattr(extraction, "document_heading", None)
    ref = getattr(extraction, "heading_evidence", None)
    if not heading or not valid_evidence(ref, doc, True) or ref.page != 1 or not contains_phrase(ref.snippet, heading):
        return result
    titles = {tuple(plain(title)): kind for title, kind in policy.get("document_headings", {}).items()}
    headers = document_header(doc.source_text(ref.page))
    recognized = [(index, titles.get(tuple(plain(line)))) for index, line in enumerate(headers)]
    recognized = [(index, kind) for index, kind in recognized if kind is not None]
    if len(recognized) != 1:
        result["uncertainty"] = "The source header does not contain exactly one recognized document heading."
        return result
    index, kind = recognized[0]
    if plain(headers[index]) != plain(heading):
        return result
    result.update(kind=kind, subtype=heading, category=kind, evidence={"page": ref.page, "snippet": ref.snippet})
    type_allowed = kind in config["types"]
    if type_allowed:
        result["uncertainty"] = "The issuing authority could not be corroborated from the source header."
    else:
        result.update(verdict="unacceptable", uncertainty="The document type is excluded by this policy.")
    issuers = [item for item in extraction.fields if item.name == "issuing_authority"]
    if len(issuers) != 1:
        return result
    issuer = issuers[0]
    if not field_evidence_supported(issuer, doc) or issuer.evidence.page != ref.page:
        return result
    captions = [issuer_caption(line) for line in headers[index + 1:]]
    if not captions:
        return result
    if not captions[0]:
        captions = captions[1:]
    if not captions or plain(captions[0]) != plain(issuer.value):
        return result
    known_issuers = {tuple(plain(value)) for rule in policy["requirements"].values() for value in rule["issuers"]}
    if any(tuple(plain(value)) in known_issuers for value in captions[1:]):
        if type_allowed:
            result["uncertainty"] = "The source header contains conflicting issuer captions."
        return result
    result.update(issuer=issuer.value, jurisdiction=policy["country"], uncertainty=None)
    if not type_allowed or not any(plain(issuer.value) == plain(value) for value in config["issuers"]):
        result["verdict"] = "unacceptable"
    else:
        result["verdict"] = "acceptable"
    return result


def identification_agrees(identification, result):
    return all(getattr(identification, field) == result[field]
               for field in ("kind", "issuer", "jurisdiction", "requirement", "verdict", "policy_id"))


def visual_tampering_risk(guard, pages):
    """Return a valid assessment only when its visual evidence refers to supplied pages."""
    assessment = getattr(guard, "visual_tampering", None)
    if assessment is None or not assessment.rationale.strip():
        return None
    risk = assessment.risk_level
    if risk not in {"LOW", "HIGH", "UNABLE_TO_ASSESS"}:
        return None
    if (risk == "LOW" and assessment.signals) or (risk == "HIGH" and not assessment.signals):
        return None
    if any(signal.page_number not in pages or not signal.signal.strip() or not signal.supporting_evidence.strip()
           for signal in assessment.signals):
        return None
    return risk


def address_lookup_eligible(policy, profile, doc, extraction, identification, guard):
    """Authorize lookup only for a grounded business and a truly absent document address."""
    config = policy["requirements"].get(profile["requirement"], {})
    if (not config.get("allow_address_lookup")
            or not (extraction and identification) or len(doc.selected) != doc.pages
            or visual_tampering_risk(guard, doc.selected) != "LOW"):
        return False
    resolved = identify_document(policy, profile, doc, extraction)
    if resolved["verdict"] != "acceptable" or not identification_agrees(identification, resolved):
        return False
    layer = "\n".join(doc.source_text(page) for page in doc.selected)
    if incomplete_pagination(layer, doc.pages) or re.search(
        r"^[^\S\n]*(?:address|business address|street address|domicilio comercial|domicilio social|"
        r"dirección registrada|registered address|registered business address|registered office address|"
        r"principal address|mailing address)(?=[^\S\n]*:|[^\S\n]*$)",
        layer, flags=re.I | re.M,
    ):
        return False
    fields = {field.name: field for field in extraction.fields}
    address = fields.get("address")
    if (len(fields) != len(extraction.fields) or address is None
            or address.value is not None or address.certainty != "missing"):
        return False
    if expiry_check(fields.get("expiry_date"), doc, layer, policy_reference_date(policy)):
        return False
    for name in ("legal_name", "registration_number"):
        item = fields.get(name)
        if (not item or not field_evidence_supported(item, doc)
                or compare(name, item.value, profile.get(name)) not in {"Exact match", "Normalized match"}):
            return False
    if compare("expiry_date", fields["expiry_date"].value, profile.get("expiry_date")) not in {
        "Exact match", "Normalized match",
    } or not profile.get("address"):
        return False
    pattern = config.get("identifier_patterns", {}).get("registration_number")
    if pattern:
        candidates = {normalized("registration_number", value) for value in re.findall(pattern, layer, re.I)}
        if candidates != {normalized("registration_number", profile["registration_number"])}:
            return False
    return True


def decision(policy, profile, doc, stages, address):
    """Resolve verification using independently checked evidence and deterministic policy."""
    config = policy["requirements"].get(profile["requirement"])
    if config is None or profile["country"] != policy["country"]:
        return "review", "Outside the US automation policy."
    if set(config.get("fields", ())) != set(FIELDS):
        return "error", "The verification policy is missing a supported field configuration."
    guard = stages.get("cedar_guard")
    risk = visual_tampering_risk(guard.output if guard else None, doc.selected)
    if risk == "HIGH":
        return "rejected", "Material visual signs of document manipulation were detected."
    if risk == "UNABLE_TO_ASSESS":
        return "review", "A reviewer needs to assess inconclusive visual evidence."
    if risk is None:
        return "review", "A reviewer needs to assess the document because the visual tampering check was unavailable."
    if any(stage not in stages or stages[stage].output is None for stage in ("extraction", "identification", "validation")):
        return "error", "An analysis stage was unavailable. Payments stay disabled."
    return _policy_decision(policy, profile, doc, stages, address, config)


def _policy_decision(policy, profile, doc, stages, address, config):
    e, c, guard, m = (stages[name].output for name in ("extraction", "identification", "cedar_guard", "validation"))
    if len(doc.selected) != doc.pages:
        return "review", "Only selected pages were analyzed. Review the full document."
    layer = "\n".join(doc.source_text(page) for page in doc.selected)
    if incomplete_pagination(layer, doc.pages):
        return "resubmit", "The source pagination calls for more pages than the upload contains."
    resolved = identify_document(policy, profile, doc, e)
    if not identification_agrees(c, resolved):
        return "review", "The identification result conflicts with the independent policy checks."
    if resolved["verdict"] == "unacceptable":
        return "resubmit", "This document type or issuing authority does not meet the selected policy."
    if resolved["verdict"] != "acceptable":
        return "review", resolved["uncertainty"]
    registration_pattern = config.get("identifier_patterns", {}).get("registration_number")
    if registration_pattern:
        candidates = {normalized("registration_number", value)
                      for value in re.findall(registration_pattern, layer, re.I)}
        if len(candidates) > 1:
            return "review", "Source text contains conflicting registration number candidates."
    fields = {f.name: f for f in e.fields}
    if len(fields) != len(e.fields):
        return "review", "Extraction returned conflicting entries for the same field."
    expiry_issue = expiry_check(fields.get("expiry_date"), doc, layer, policy_reference_date(policy))
    if expiry_issue:
        return expiry_issue
    for field in FIELDS:
        item = fields.get(field)
        if field == "address" and (not item or not item.value):
            if not address_lookup_eligible(policy, profile, doc, e, c, guard):
                return "review", "The document address could not be established, and independent lookup is ineligible."
            lookup = stages.get("address_verification")
            if not lookup or not lookup.output:
                return "review", "The required independent business address lookup was unavailable."
            if lookup.tool_result != address:
                return "review", "The lookup result does not match its provider receipt."
            if lookup.output.status == address.get("status") == "not_found":
                return "more_evidence", "The registry lookup did not identify a business address. Provide address evidence."
            observed = lookup.output.address
            if (lookup.output.status != "found" or address.get("status") != "found"
                    or address.get("trusted") is not True or not address.get("source") or not observed
                    or observed != address.get("address") or address.get("country") != profile["country"]
                    or compare("legal_name", address.get("legal_name"), profile.get("legal_name"))
                    not in {"Exact match", "Normalized match"}
                    or compare("registration_number", address.get("registration_number"), profile.get("registration_number"))
                    not in {"Exact match", "Normalized match"}
                    or any(
                        profile.get(part) and compare(part, address.get(part), profile[part])
                        not in {"Exact match", "Normalized match"} for part in ("locality", "region")
                    )):
                return "review", "The lookup did not corroborate the address of the same registered business."
        elif not item or not item.value:
            return "more_evidence", f"Provide a document with the required {field.replace('_', ' ')}."
        else:
            if not field_evidence_supported(item, doc):
                return "review", f"Reliable source evidence is required for the complete {field.replace('_', ' ')}."
            if field == "address" and "address_verification" in stages:
                return "review", "The lookup ran despite address evidence already being present."
            observed = item.value
        if field == "registration_number" and registration_pattern and not re.fullmatch(
            registration_pattern, observed.strip(), re.I,
        ):
            return "resubmit", "The registration number does not match the allowed registry format."
        status = compare(field, observed, profile.get(field))
        if status not in {"Exact match", "Normalized match"}:
            return "review", f"The submitted and corroborated {field.replace('_', ' ')} do not match."
        observations = [row for row in m.fields if row.name == field]
        # The gate computes the exact-vs-normalized distinction. The model must agree
        # that the values match and must preserve both independently checked strings.
        if (len(observations) != 1 or observations[0].state not in {"Exact match", "Normalized match"}
                or observations[0].submitted != profile.get(field) or observations[0].observed != observed):
            return "review", f"The model and deterministic check disagree on {field.replace('_', ' ')}."
    if m.concern:
        return "review", "Reconciliation identified an unresolved concern."
    return "verified", "Required document, evidence and matching checks passed under the fictional US policy."


def record_event(case, actor, action):
    case["history"].append({"time": tick(), "actor": actor, "action": action})


def apply_result(case, result, policy, audit_demo=False):
    case["decision"] = result
    case["outcome"] = result["outcome"]
    record_event(case, "Policy engine", f'{result["outcome"]} · {result["reason"]}')
    if case["outcome"] != "verified":
        return
    fields = {item.name: item for item in result["stages"]["extraction"].output.fields}
    proposals = result["stages"]["validation"].output.fields
    for row in proposals:
        if row.name not in policy["correctable_fields"] or row.state != "Normalized match":
            continue
        item = fields.get(row.name)
        old = case["profile"].get(row.name)
        if (item and row.proposed == item.value and row.observed == item.value and row.submitted == old
                and field_evidence_supported(item, case["document"])
                and compare(row.name, item.value, old) == "Normalized match"):
            case["profile"][row.name] = item.value
            case["corrections"].append({"field": row.name, "old": old, "new": item.value,
                                        "page": item.evidence.page, "reversed": False})
            record_event(case, "Correction service", f"Standardized {row.name} using page {item.evidence.page}.")
    bucket = int(hashlib.sha256(case["document"].data + case["profile"]["account_id"].encode()).hexdigest()[:8], 16) / 2**32
    if audit_demo or bucket < policy["audit_rate"]:
        case["audit"] = "Selected for audit"
        record_event(case, "Audit service", "Selected by explicit demo action." if audit_demo else "Selected by stable audit sampling.")


def reverse_corrections(case):
    for change in reversed(case["corrections"]):
        if not change["reversed"] and case["profile"].get(change["field"]) == change["new"]:
            case["profile"][change["field"]] = change["old"]
            change["reversed"] = True
            record_event(case, "Risk Operations", f'Reversed {change["field"]} standardization.')


def review_case(case, outcome, note):
    if outcome not in {"human_verified", "review", "resubmit"} or not note.strip():
        raise ValueError("A valid disposition and reviewer rationale are required.")
    if outcome != "human_verified":
        reverse_corrections(case)
    case["outcome"] = outcome
    if case["audit"] == "Selected for audit":
        case["audit"] = "Audit completed"
    record_event(case, "Risk Operations", f"{outcome} · {note.strip()[:350]}")

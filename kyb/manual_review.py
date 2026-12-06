"""Interactive evidence review for the fictional Before AI activation walkthrough."""

from functools import lru_cache
from io import BytesIO

import streamlit as st
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

from kyb.core import compare, ingest

MANUAL_REVIEW_PROFILE = {
    "account_id": "CP-KM01",
    "legal_name": "Larkspur Supply LLC",
    "country": "US",
    "entity_type": "LLC",
    "requirement": "Business registration",
    "registration_number": "CS-74142",
    "address": "12 Willow Junction, Portland, OR 97205",
    "expiry_date": "2028-12-05",
}
DOCUMENT_REGISTRATION = "CS-74142"
DIRECTORY_REGISTRATION = "CS-74124"
DIRECTORY_ADDRESS = "21 Willow Junction, Portland, OR 97205"
CHECKS = {"typography": "Reveal typography check", "registry": "Search business registry"}
MATCH_STATES = {"Exact match", "Normalized match"}


@lru_cache(maxsize=1)
def certificate_bytes():
    """Render an original training record with two visibly altered glyphs."""
    output = BytesIO()
    pdf = Canvas(output, pagesize=letter, invariant=1)
    pdf.setTitle("Larkspur Supply LLC - Fictional Certificate of Registration")
    pdf.setAuthor("CedarPay training fixtures")
    ink = HexColor("#242c32")
    rule = HexColor("#8e969c")
    muted = HexColor("#525c64")

    pdf.setStrokeColor(ink)
    pdf.setLineWidth(1.2)
    pdf.rect(31, 42, 550, 708)
    pdf.setStrokeColor(rule)
    pdf.setLineWidth(.5)
    pdf.rect(37, 48, 538, 696)
    pdf.setFillColor(muted)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawCentredString(306, 718, "FICTIONAL TRAINING RECORD")

    pdf.setFillColor(ink)
    pdf.setFont("Times-Bold", 25)
    pdf.drawCentredString(306, 670, "Cedar State Business Registry")
    pdf.setFont("Helvetica", 10)
    pdf.drawCentredString(306, 651, "BUSINESS SERVICES DIVISION")
    pdf.line(76, 626, 536, 626)
    pdf.setFont("Times-Bold", 30)
    pdf.drawCentredString(306, 580, "Certificate of Registration")
    pdf.setFont("Times-Italic", 15)
    pdf.drawCentredString(306, 555, "Limited Liability Company")
    pdf.setFont("Times-Roman", 14)
    pdf.drawCentredString(306, 507, "The Business Services Division records the registration of")
    pdf.setFont("Times-Bold", 29)
    pdf.drawCentredString(306, 467, MANUAL_REVIEW_PROFILE["legal_name"])

    pdf.setFillColor(HexColor("#f3f5f6"))
    pdf.rect(76, 264, 460, 148, fill=1, stroke=1)
    pdf.line(306, 264, 306, 412)
    pdf.line(76, 338, 536, 338)
    for label, value, x, y in (
        ("REGISTRATION NUMBER", DOCUMENT_REGISTRATION, 96, 385),
        ("REGISTERED LOCALITY", "Portland, Oregon", 326, 385),
        ("DATE ISSUED", "December 5, 2023", 96, 311),
        ("VALID THROUGH", "December 5, 2028", 326, 311),
    ):
        pdf.setFillColor(muted)
        pdf.setFont("Helvetica-Bold", 9)
        pdf.drawString(x, y, label)
        pdf.setFillColor(ink)
        pdf.setFont("Times-Roman", 20)
        if label == "REGISTRATION NUMBER":
            unchanged, altered = value[:-2], value[-2:]
            pdf.drawString(x, y - 24, unchanged)
            altered_x = x + pdf.stringWidth(unchanged, "Times-Roman", 20)
            pdf.setFont("Helvetica-Bold", 17.3)
            pdf.drawString(altered_x, y - 24, altered)
        else:
            pdf.drawString(x, y - 24, value)

    pdf.setFont("Times-Roman", 13)
    pdf.drawString(76, 217, "This certificate records the entity name and registration number on file")
    pdf.drawString(76, 199, "with the Business Services Division as of the date issued.")
    pdf.line(76, 154, 244, 154)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(76, 137, "Office of the Business Registrar")

    pdf.line(76, 102, 536, 102)
    pdf.setFillColor(muted)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(76, 82, "Training specimen. No legal or government authority.")
    pdf.drawRightString(536, 82, "Page 1 of 1")
    pdf.save()
    return output.getvalue()


def manual_demo_document():
    """Return the original evidence used for the manual submission."""
    return ingest("CP-KM01.pdf", certificate_bytes())


def manual_review(case, preview, approve, refer=None):
    """Collect the reviewer’s entries and optional checks for the approval record."""
    checks = case.setdefault("manual_checks", {})
    profile = case["profile"]
    document = case["document"]
    demo_document = document.data == certificate_bytes()
    applicable_checks = CHECKS if demo_document else {"registry": CHECKS["registry"]}
    complete = case.get("manual_review")

    def reviewer_values():
        number = st.session_state.get("cedar-manual-registration-number", "")
        street = st.session_state.get("cedar-manual-address", "")
        matches_number = compare("registration_number", number, profile["registration_number"]) in MATCH_STATES
        matches_street = compare("address", street, profile["address"]) in MATCH_STATES
        return number, street, matches_number, matches_street

    def finish(approving):
        number, street, matches_number, matches_street = reviewer_values()
        if not (number.strip() and street.strip()) or (approving and not (matches_number and matches_street)):
            return
        report = {
            "recorded_registration_number": number,
            "recorded_address": street,
            "registration_match_assumed": matches_number,
            "address_matches_submission": matches_street,
            "registry_lookup_performed": bool(checks.get("registry")),
            "registration_matches_registry": compare("registration_number", number, DIRECTORY_REGISTRATION)
            in MATCH_STATES,
            "address_matches_registry": compare("address", street, DIRECTORY_ADDRESS) in MATCH_STATES,
            "omitted_checks": [label for check, label in applicable_checks.items() if not checks.get(check)],
            "demo_document": demo_document,
            "disposition": "human_verified" if approving else "review",
        }
        (approve if approving else refer)(report)

    st.subheader("Manual verification")
    st.caption("Fictional business and registration document")

    review, source = st.columns([1, 1.05], gap="large")
    with source:
        st.markdown("**Submitted registration document**")
        st.caption(document.name)
        preview(document, f'manual-{profile["account_id"]}')
        if demo_document:
            if st.button(CHECKS["typography"], key="cedar-manual-typography"):
                checks["typography"] = True
            if checks.get("typography"):
                st.warning("The final two digits, 42, use a different typeface and weight from the surrounding text.")

    with review:
        with st.container(border=True):
            st.markdown("**Submitted business details**")
            for label, field in (
                ("Legal business name", "legal_name"),
                ("Registration number", "registration_number"),
                ("Registered business address", "address"),
                ("Document expiry date", "expiry_date"),
            ):
                st.caption(label)
                st.text(profile[field])

        if complete:
            if complete.get("disposition") == "review":
                st.info("Case kept in review")
            else:
                st.success("Manual review complete")
            if "recorded_registration_number" in complete and "recorded_address" in complete:
                st.markdown("**Recorded by the reviewer**")
                st.text(complete["recorded_registration_number"])
                st.text(complete["recorded_address"])
        else:
            st.markdown("**Record the evidence you checked**")
            st.text_input("Verified registration number", key="cedar-manual-registration-number")
            if demo_document:
                st.caption("The certificate shows the city and state. Search the registry for the street address.")
            else:
                st.caption("Use the submitted document or the registry to verify the street address.")

        if st.button(CHECKS["registry"], key="cedar-manual-registry-search"):
            checks["registry"] = True
        if checks.get("registry"):
            with st.container(border=True):
                st.markdown("**Independent registry result**")
                st.caption("Fictional business registry · Search by legal business name")
                st.text(MANUAL_REVIEW_PROFILE["legal_name"])
                st.text(f"Registration number: {DIRECTORY_REGISTRATION}")
                st.text(f"Registered address: {DIRECTORY_ADDRESS}")
                st.warning("The registry lists a different registration number and street address from the submission.")

        if not complete:
            st.text_input("Verified registered street address", key="cedar-manual-address")
            registration_number, address, registration_matches, address_matches = reviewer_values()
            entries_present = bool(registration_number.strip() and address.strip())
            approval_enabled = entries_present and registration_matches and address_matches
            if entries_present and not approval_enabled:
                st.warning("The recorded values differ from the business submission.")
            st.button("Approve manually", type="primary", key="cedar-manual-approve",
                      disabled=not approval_enabled, on_click=finish, args=(True,))
            if refer is not None:
                st.button("Keep in review", key="cedar-manual-refer", disabled=not entries_present,
                          on_click=finish, args=(False,))

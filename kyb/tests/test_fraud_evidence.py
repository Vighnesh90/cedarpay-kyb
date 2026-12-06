import unittest
from unittest.mock import patch

import pymupdf

from kyb.agents import fraud_signals
from kyb.core import ingest


class FraudEvidenceTest(unittest.TestCase):
    def test_mixed_field_typography_and_editor_metadata_are_observations(self):
        with pymupdf.open() as source:
            page = source.new_page()
            label = "Registration number: "
            origin = 45
            page.insert_text((origin, 80), label, fontname="helv", fontsize=12)
            offset = pymupdf.get_text_length(label, fontname="helv", fontsize=12)
            page.insert_text((origin + offset, 80), "CS-99999", fontname="hebo", fontsize=13)
            source.set_metadata({"creator": "Document editor fixture"})
            document = ingest("mixed-style.pdf", source.tobytes())

        receipt = {"source": "Test fraud provider", "status": "hit", "reference": "HIT-001"}
        with patch("kyb.agents.external_fraud_signal", return_value=receipt):
            result = fraud_signals({"account_id": "SYNTHETIC"}, document)
        self.assertEqual(result["metadata"]["creator"], "Document editor fixture")
        self.assertEqual(result["third_party"], receipt)
        line = result["font_analysis"]["mixed_style_lines"][0]
        self.assertIn("CS-99999", line["snippet"])
        self.assertEqual(len(line["styles"]), 2)


if __name__ == "__main__":
    unittest.main()

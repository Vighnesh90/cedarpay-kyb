# CedarPay KYB Intelligence

CedarPay is a fictional payments company. This prototype compares manual business verification with an OpenAI-assisted workflow. Merchants submit registration evidence, reviewers inspect cases in Risk Operations, and Evaluation Lab includes the CedarLens language and CedarGuard visual tampering benchmarks, plus recorded workflow results on fictional documents.

## Run locally

Use Python 3.11 or newer. Run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r kyb/requirements.txt
python -m streamlit run kyb/app.py --server.address 127.0.0.1 --server.port 8512
```

Open the local app and select **Before AI** for the manual review walkthrough, or open **Evaluation Lab** to browse the bundled results and sample documents. Both work without an API key. To run live analysis in **After AI** or start a new evaluation, copy `kyb/.env.example` to `kyb/.env` and set `OPENAI_API_KEY` locally. [Open the local app](http://127.0.0.1:8512)

| Explore | Where to start |
|---|---|
| Architecture, setup, and evaluation methods | [Project documentation](kyb/README.md) |
| Merchant onboarding and Risk Operations | [Demo walkthrough](kyb/docs/DEMO.md) |
| Model performance and evaluation methods | [Recorded matrices](kyb/docs/EVALUATION_RESULTS.md) · [Model selection](kyb/docs/MODEL_SELECTION.md) |
| Source specimens and grading labels | [Sample documents](kyb/data/documents) · [Answer key](kyb/data/golden.json) |

The public repository bundles benchmark summaries and fictional specimens. Genuine document snapshots and full benchmark API traces are kept locally.

Run the tests with `python -m unittest discover -s kyb/tests -v`.

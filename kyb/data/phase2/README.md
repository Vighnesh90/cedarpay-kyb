# CedarGuard benchmark

The panel uses the official author release of **Find it again!**, a benchmark of SROIE receipt scans with independently supplied manipulation labels. Volunteers created the edited variants for research and the authors manually reviewed the annotations. A publisher label of forged maps to CedarGuard **HIGH** and a publisher label of authentic maps to **LOW**. Here, “authentic” means unmanipulated according to the benchmark, which includes ordinary handwriting and annotations. Visual document manipulation is the measured proxy. The resulting scores characterize this receipt benchmark and provide limited evidence about business-registration records or confirmed merchant fraud. [Official dataset](https://l3i-share.univ-lr.fr/2023Finditagain/) · [ICDAR 2023 paper](https://l3i.univ-larochelle.fr/app/uploads/sites/12/2024/05/ICDAR_2023_Find_it_again.pdf)

| Panel | Publisher source | Manipulated | Unmanipulated | Total |
|---|---|---:|---:|---:|
| Model comparison | Train and validation | 50 | 50 | 100 |
| Independent holdout | Test | 10 | 10 | 20 |

The comparison contains 77 author training items and 23 author validation items. The holdout contains 20 author test items. CedarGuard uses these partitions for measurement, with the holdout reserved until configuration selection. All 120 source receipt IDs and image checksums are distinct. The preparer excludes both occurrences of the duplicate source ID in the published split files before sampling.

The selection fills each class with deterministic strata. Manipulated documents rotate through the author edit methods, giving rarer methods priority when an image has multiple labels. Unmanipulated documents rotate through four published annotation strata covering ordinary digital and handwritten markup and pages without markup. Repeated merchant-header signatures are deferred when selecting within a class and split. Legitimate markup appears in 35 of 50 unmanipulated comparison documents and 8 of 10 unmanipulated holdout documents.

| Publisher manipulation annotation | Comparison | Holdout |
|---|---:|---:|
| Within-document copy-paste | 36 | 3 |
| Text removal | 13 | 2 |
| Freehand pixel modification | 8 | 1 |
| Font imitation | 4 | 3 |
| Cross-document copy-paste | 2 | 2 |
| Other edit | 3 | 0 |

An image can have several published manipulation types, so the annotation counts can exceed the number of manipulated images in a panel. The receipt pixels come from real-world scans. The material edits were constructed for the benchmark. The class balance was chosen for model comparison and differs from the prevalence in the authors’ full corpus and any production traffic.

## Provenance and handling

- The archive was retrieved on 6 December 2026. The server reported a last modification date of 16 October 2025. The archive SHA-256 is **6f8c6f134951956627edcc06c7e8fc298abb9e984073ab193174aee204d46261**. [Official archive](https://l3i-share.univ-lr.fr/2023Finditagain/findit2.zip)
- The frozen manifest records each case’s neutral CedarGuard ID, source archive member, publisher split, group ID, label, alteration origin, and SHA-256. The frozen manifest SHA-256 is **c86ffa39316dfc66960567eaaa563000f1ff1e561e3ed8f49655627093db7b7e**. [Frozen manifest](manifest.json)
- Transcript screening excluded 72 cases with possible private customer or payment details. Intake checks excluded 136 images outside the application’s size limits. A duplicate source ID accounted for two exclusions and one manipulated document had no usable method annotation. Transcript screening can miss text, including handwriting. The Git-ignored snapshots stay local.
- Each snapshot preserves the original publisher PNG under a neutral filename. CedarGuard receives the full page through the application's standard ingestion and image preparation. The label and author region annotations remain evaluation metadata.
- The official project site and archive were checked for terms. The authors publish the archive as research benchmark material and provide attribution guidance. The ZIP and project page do not state a separate redistribution licence. CedarPay uses a local copy for the requested research evaluation, attributes the source, and excludes the images from Git. The underlying competition data is also documented separately. [SROIE competition](https://rrc.cvc.uab.es/?ch=13&com=downloads) · [SROIE licence documentation](https://github.com/jsdnrs/ICDAR2019-SROIE/blob/main/DATASET.md)
- AIForge-Doc v2 was reviewed as the fallback. Its download is gated and its card states CC BY-NC-SA 4.0. The preferred benchmark provided sufficient coverage. [AIForge-Doc v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2)

## Reproduce the panel

Download the official archive and verify its SHA-256. The preparation command verifies the frozen release and writes snapshots and manifest deterministically. Run from the repository root using the CedarPay virtual environment.

```sh
.venv/bin/python kyb/data/phase2/prepare_find_it_again.py /path/to/findit2.zip
```

All 120 frozen snapshot checksums and source groups were verified, and there were no identical normalized transcriptions across the two panels. Each image passed the application's intake validation with its sole page selected.

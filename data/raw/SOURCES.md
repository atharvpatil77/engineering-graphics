# Source Registry

This directory contains a registry of intended sources, not collected source documents. A registry entry does not authorize copying, ingestion, training use, redistribution, or derivative content.

## Lifecycle

`DISCOVERED → REVIEWED → APPROVED → COLLECTED → INGESTED → PROCESSED`

Phase 2B-2 records original collected files and provenance. Collection does not mean ingestion, processing, permission for unrestricted reuse, or ownership.

## Collection locations

Original, approved source files may be placed without modification in the directory for their provider:

- `spce/` — S1 and S2 original syllabus files, when physically provided.
- `nptel/` — approved original files from S3, S5, S3-A, or S4-A.
- `iitg/` — approved original files from S4, S3-B, or S3-C.
- Provider-specific folders for other approved sources must be added only as part of an approved collection action.

Before a file is marked collected, its registry record must include its relative local path, original filename and URL where applicable, collection date, file type, and optional SHA-256 checksum. A source index may list multiple original files in `collections`. A file is not extracted, chunked, or otherwise ingested during collection.

## Registered sources

| ID | Source | Status | Role | Collected? |
| --- | --- | --- | --- | --- |
| S1 | SPCE ES-BTM101 Engineering Graphics syllabus | user_provided | Machine-readable user-provided curriculum record | Yes; not an original syllabus document |
| S2 | SPCE ES-BTM101 practical/tutorial syllabus | user_provided | Practical, CAD, and AR curriculum boundary | No standalone local file |
| S3 | NPTEL / IIT Guwahati Engineering Drawing | public_reference; license_unknown | Candidate primary technical reference | No |
| S4 | IIT Guwahati Engineering Drawing resources | public_reference; license_unknown | Supplementary institutional candidate | No |
| S5 | NPTEL archived Engineering Drawing material | public_reference; license_unknown | Potential structured reference candidate | No |
| S3-A | NPTEL Engineering Drawing — IIT Guwahati | public_reference; license_unknown | Core technical source | No |
| S3-B | IIT Guwahati ME111 lecture resources | public_reference; license_unknown | Core technical/reference source | Yes; 10 official PDFs |
| S3-C | IIT Guwahati ME111 practical/lab material | public_reference; license_unknown | Practical reference | No |
| S4-A | NPTEL Engineering Drawing and Computer Graphics — IIT Kharagpur | public_reference; license_unknown | CAD/digital Engineering Graphics | No |
| S4-B | IIT Kharagpur method-of-points/isometric notes | public_reference; license_unknown | Targeted technical source | Yes |
| S5-A | Engineering LibreTexts Engineering Drawing and Design | public_reference; CC BY 4.0 verified | Open educational/visual supplementary source | Yes; official course index HTML |
| S6 | SZABIST Engineering Geometry material — Helix | public_reference; license_unknown | Targeted helix gap-filler | Yes |
| S7-A | Augmented Reality for Engineering Graphics | public_reference; license_unknown | AR/Engineering Graphics reference | No |
| S7-B | EDINAR AR system for Engineering Drawing | public_reference; license_unknown | AR research/technical reference | No |

S1 and S2 are the only user-provided primary sources recorded. S1 has a machine-readable record derived from the supplied curriculum information; it is not an original SPCE syllabus document. S2 still has no standalone local file. S5-A is verified CC BY 4.0 and remains subject to attribution, license-link, and change-indication conditions. All other public candidate references have unverified licenses; public access is not permission for unrestricted reuse.

## Separation of concerns

`Source Registry ≠ Raw Documents ≠ Processed Documents ≠ Knowledge Base ≠ Training Dataset ≠ Evaluation Dataset`

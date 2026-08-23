# Ingestion Prototype Report

## Scope

Only the approved IIT Guwahati Lecture 2 and Lecture 10 PDFs were processed. No diagram interpretation, embedding, retrieval, or model inference was performed.

## OCR status

Local OCR is unavailable in the current environment. The pipeline records an unavailable fallback status for sparse or fragmented pages and retains the original extracted text unchanged.

## Documents

### Lecture2 Geometrical construction.pdf

- Source ID: `S3-B`
- Pages: 31
- Pages with extracted text: 31
- Text quality: good 18; sparse 4; fragmented 9; empty 0
- Pages with visual content: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
- Pages with rendered references: 31
- Taxonomy mappings observed: M1
- Pages with no extracted text: none

### Lecture10 Projection of solids.pdf

- Source ID: `S3-B`
- Pages: 40
- Pages with extracted text: 39
- Text quality: good 33; sparse 1; fragmented 5; empty 1
- Pages with visual content: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40
- Pages with rendered references: 40
- Taxonomy mappings observed: M4, M4/M4-T01, M4/M4-T02, M4/M4-T03, M4/M4-T04, M4/M4-T05
- Pages with no extracted text: 40

## Limitations

Visual content preservation does not mean engineering-drawing understanding. A visual classification is structural and deterministic; pages without enough evidence remain `unknown`. Text extraction quality depends on the source PDF text layer. OCR is an optional local fallback architecture and was unavailable for this run.

## Readiness

The refined prototype is ready for review before scaling. Scaling should occur only after provenance, rendered-page, visual-classification, and text-quality checks are accepted for this two-document sample.

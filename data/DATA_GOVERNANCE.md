# Data Governance, Privacy and Provenance

## 1. Core rule

Publicly discoverable does not automatically mean unrestricted. Each dataset has its own license, data-use terms, consent restrictions, privacy conditions, citation requirements and redistribution rules.

## 2. Required manifest

Create one JSON or YAML manifest per dataset version under `data/manifests/`. Required fields:

```yaml
schema_version: 1
source_name: ""
source_url: ""
dataset_title: ""
accession_or_persistent_id: ""
version: ""
retrieved_at_utc: ""
species: ""
brain_region: "unknown"
modality: ""
experiment_or_task: ""
license_spdx: "unknown"
license_url: ""
data_use_terms_url: ""
access_requirements: []
redistribution_allowed: false
raw_data_location: "external path, not Git"
checksums: []
source_paper_doi: ""
notes: ""
```

Do not set `license_spdx` to a guessed value. Use `unknown` until verified. Set `redistribution_allowed` to false unless the dataset terms clearly permit redistribution.

## 3. Sensitive and human-subject data

- Do not download controlled or restricted human data without explicit authorization and required approvals.
- Do not attempt re-identification, linkage or deanonymization.
- Do not store direct identifiers or participant contact information.
- Keep participant IDs pseudonymous as provided by the data source; do not attempt to reverse them.
- Do not upload raw human-subject datasets to public cloud services or public repositories.
- Do not include human brain data in model artifacts shared publicly unless terms and approvals explicitly permit it.
- Never use clinical data to make a diagnosis or medical recommendation.

## 4. Storage layout

Raw and processed data belong outside the Git repository, for example:

```text
NEUROGENESIS_DATA_ROOT/
  raw/<source>/<dataset-id>/<version>/
  interim/<dataset-id>/<pipeline-version>/
  processed/<dataset-id>/<pipeline-version>/
  manifests/<dataset-id>/<version>.yaml
  checksums/<dataset-id>/<version>.sha256
```

Only small, synthetic fixtures created by the project and explicitly cleared for redistribution may be committed. Avoid personal data in fixtures.

## 5. Reproducibility and provenance

Record source version, query parameters, retrieval timestamp, download command, tool version, checksums, transformations and outputs. Processed datasets must point back to their raw inputs and exact code commit.

## 6. Deletion and retention

Respect source terms and institutional/data-owner deletion requirements. If a dataset is withdrawn or access permission expires, stop new processing and follow the source's instructions. Record the event in the manifest without retaining prohibited data.

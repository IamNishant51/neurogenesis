# Data Sources and Exact Access Paths

This file is a curated discovery map, not blanket permission to download or redistribute every dataset. **The dataset-specific landing page and terms are authoritative.** The project should begin without any human-subject data; use synthetic environments first. Neuroscience datasets are a later calibration/validation stream.

## Dataset selection table

| Source | Exact portal / docs | Main content | Likely role | Important limitation |
|---|---|---|---|---|
| Allen Brain Map | https://brain-map.org/ | Reference atlases and multiple data products | Cell/morphology/electrophysiology pilots | Species and modality differ by product; do not treat all Allen data as human |
| Allen Cell Types Database API | https://brain-map.org/support/documentation/cell-types-database-api | Electrophysiology, morphology, feature tables, neuronal models | Fit/compare single-neuron model responses | Widely used cell types recordings are mouse; verify exact specimen metadata |
| AllenSDK | https://allensdk.readthedocs.io/en/latest/ | Python interfaces to selected Allen data | Data access for supported datasets | Check maintenance, compatible Python and API status before depending on it |
| Human Connectome Project | https://www.humanconnectome.org/ | Human MRI, functional connectivity and behavioural measures | Human systems-level comparison | ConnectomeDB account and study-specific data-use terms may apply; not single-neuron data |
| ConnectomeDB | https://db.humanconnectome.org/ | HCP data access portal | Controlled/registered downloads | Never automate agreement acceptance or bypass terms |
| DANDI Archive | https://dandiarchive.org/ | Neurophysiology, optical physiology and behaviour, often animal studies | Neural time-series pilots | Dataset modality/species/license vary; pin immutable version |
| DANDI download guide | https://docs.dandiarchive.org/user-guide-using/accessing-data/downloading/ | Official CLI and download instructions | Reproducible acquisition | Download only selected files/subsets; storage can be large |
| OpenNeuro | https://openneuro.org/ | BIDS-formatted MRI/fMRI/EEG/MEG/iEEG and other studies | Human brain/behaviour observation | Each dataset has its own license, terms, modality and access path |
| OpenNeuro docs | https://docs.openneuro.org/ | Search, CLI, API and dataset access | Programmatic discovery | Verify current anonymous/public access and authentication behaviour |
| BICCN | https://biccn.org/ | Cell census and multimodal brain atlas projects | Cell taxonomy/omics and spatial reference | Discover exact linked portal, project and data-use rules; not a dynamic whole-brain recording |
| NWB / PyNWB | https://nwb.org/ and https://pynwb.readthedocs.io/ | Data format and API | Read/validate neurophysiology | NWB is a format, not a dataset or a license |
| BIDS | https://bids-specification.readthedocs.io/ | Neuroimaging organization and metadata standard | Validate imaging/ephys dataset organization | BIDS is a specification, not a dataset or license |

## 1. Allen Brain Map / Cell Types Database

Official overview: https://brain-map.org/

Cell Types API: https://brain-map.org/support/documentation/cell-types-database-api

AllenSDK docs: https://allensdk.readthedocs.io/en/latest/

The Cell Types API documentation describes downloading electrophysiology in NWB, computed electrophysiology features, morphology images/reconstructions and neuronal models. Its current documentation lists both mouse and human electrophysiology records. AllenSDK documents access to supported resources. The project must inspect each cell's species, region, protocol, model type and metadata; do not assume that every record is human or mouse.

**Agent acquisition workflow:**

1. Read the official API and data documentation.
2. Query the database for one small, suitable set of cells.
3. Save query parameters and all returned specimen/model IDs in a manifest.
4. Record species, region, cell type, protocol, units and source URL for every record.
5. Download NWB/SWC/model files to the external data directory.
6. Validate NWB and morphology file structure, then compute a small feature summary.
7. Cite the Allen resource and any dataset-specific paper in experiment output.

Do not write guessed API query strings. Copy a tested query from official documentation or construct it from current API schema and include a test.

## 2. Human Connectome Project

Project: https://www.humanconnectome.org/
ConnectomeDB: https://db.humanconnectome.org/
Access instructions: https://wiki.humanconnectome.org/docs/How%20to%20Access%20Data%20on%20ConnectomeDB.html

HCP resources can support systems-level analysis of human brain structure/function and behavioural task associations. Access may require account registration and data-use terms. The exact requirements depend on the study/release. Do not assume that every HCP dataset is open download or unrestricted redistribution.

HCP MRI/fMRI/behavioural data cannot be relabelled as neuron-level spikes or direct thoughts. Use it only for questions its measurement modality can support.

## 3. DANDI

Archive: https://dandiarchive.org/
Docs: https://docs.dandiarchive.org/
Download documentation: https://docs.dandiarchive.org/user-guide-using/accessing-data/downloading/

Install the CLI using the command currently shown by official docs; the documentation currently describes `pip install dandi`. Discover Dandisets from the official portal/CLI. A typical CLI pattern documented by DANDI is `dandi download DANDI:<ID>`, but agents must not copy an example ID as the project's dataset choice. Pin a published version (not `draft`) for reproducibility.

Suggested process:

```bash
# Install in the project's isolated data environment after checking current docs
python -m pip install dandi

# Discover datasets and inspect current command options
dandi --help

# Inspect a verified Dandiset
dandi ls DANDI:<VERIFIED_ID>

# Download a specific pinned version / asset using the exact resource identifier
# copied from that dataset's official download panel or current DANDI documentation
dandi download "<OFFICIAL_VERSIONED_DOWNLOAD_IDENTIFIER>"
```

The placeholder is intentional: obtain the exact identifier and version from the selected Dandiset page. Do not run a command containing the placeholder. The official docs show `dandi download DANDI:<ID>` for a whole Dandiset and versioned asset URL/resource identifiers for reproducible subsets. Use the smallest relevant files/subjects. Record the Dandiset version, asset paths, checksums and metadata. Many DANDI recordings are from animal models; label species correctly.

## 4. OpenNeuro

Portal: https://openneuro.org/
Documentation: https://docs.openneuro.org/
BIDS standard: https://bids-specification.readthedocs.io/

Search for human datasets only when a specific experimental question is defined. Inspect `dataset_description.json`, participants metadata, task events, modalities, license, citation and access terms. Use OpenNeuro's current CLI/API instructions rather than inventing endpoints. Validate BIDS layout before analysis.

Do not assume all datasets have identical CC0/PDDL rights. The dataset's actual license file/metadata is authoritative. Git access documentation notes DataLad/git-annex conventions; large data files should not be committed as ordinary Git objects.

## 5. BICCN

Portal: https://biccn.org/

BICCN is a network of cell census projects covering human and model-organism brains. Use the main portal to identify a specific study and follow its data links to the authoritative repository. Record the actual data host, project, accession, version and terms. Do not cite BICCN in general as the exact location of an unspecified file.

## 6. Data formats

- NWB: https://nwb.org/ ; Python API: https://pynwb.readthedocs.io/
- BIDS: https://bids-specification.readthedocs.io/
- HDF5: https://www.hdfgroup.org/solutions/hdf5/
- NeuroML (if needed for model exchange): https://docs.neuroml.org/

NWB and BIDS describe data organization. They do not grant data rights.

## 7. Initial data priorities

M0-M1: no external neuroscience data; use deterministic procedural environments.

M2: use small synthetic spike trains and public tutorial datasets to test parsers and learning rules.

M3: choose one Allen Cell Types record subset or one well-described DANDI neural dataset after suitability review.

M4: choose one OpenNeuro or HCP study only if a human behavioural/neuroimaging hypothesis has been preregistered and data terms allow the intended use.

Do not download entire archives to “see what is useful”. Dataset selection follows a research question, not the other way around.

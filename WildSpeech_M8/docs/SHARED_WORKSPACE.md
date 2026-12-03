# WildSpeech shared workspace contract

The canonical collaborative root is the Google Drive folder
`WildSpeech_M87_ACCESS`. All active accounts must have editor access and add a
shortcut with that exact name to **My Drive** so Colab mounts expose the same
path:

```text
/content/drive/MyDrive/WildSpeech_M87_ACCESS
```

## Canonical layout

| Folder | Purpose |
| --- | --- |
| `00_ADMIN` | workspace manifest, account setup, and policies |
| `01_DATA/OFFICIAL_CSVS_V1` | immutable copy of the six official CSV inputs |
| `02_FROZEN_REFERENCES` | verified M8.4/M8.6 folds and OOF references |
| `03_FEATURE_CACHES` | reusable speech, ASR, acoustic, and representation caches |
| `10_EXPERIMENTS` | active versioned experiment workspaces |
| `20_RESULTS` | promoted OOF metrics, submissions, and comparison tables |
| `30_REPORTS` | research reports, figures, and presentation artifacts |
| `90_ARCHIVE` | superseded exports retained for reproducibility |

Existing top-level M8.7–M8.12 folders remain in place because moving them would
invalidate recorded notebook and checkpoint paths. M8.13 and later experiments
use the canonical folders above.

## Notebook contract

Every Colab notebook must:

1. mount Google Drive;
2. set `WORKSPACE` to the canonical shared root;
3. read official CSVs from `01_DATA/OFFICIAL_CSVS_V1`;
4. read reusable caches and references from their canonical directories;
5. write active runs below `10_EXPERIMENTS/<experiment>`;
6. copy only promoted summaries to `20_RESULTS` or `30_REPORTS`;
7. never write a project output directly to an account-specific Drive root.

Recommended bootstrap:

```python
from pathlib import Path

WORKSPACE = Path('/content/drive/MyDrive/WildSpeech_M87_ACCESS')
DATA_ROOT = WORKSPACE / '01_DATA' / 'OFFICIAL_CSVS_V1'
EXPERIMENT_ROOT = WORKSPACE / '10_EXPERIMENTS' / 'WildSpeech_M813'

if not WORKSPACE.is_dir():
    raise FileNotFoundError(
        'Add the shared WildSpeech_M87_ACCESS folder as a My Drive shortcut.'
    )
```

## Safety

- Raw audio and large immutable caches should not be duplicated without a
  storage or portability reason.
- New artifacts use atomic writes and run fingerprints.
- Existing files are not overwritten unless the code verifies their run
  signature.
- Public-link permissions are not part of the collaboration contract; named
  account access is preferred.

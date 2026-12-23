# ADNI input tables

This folder is empty in the repository. ADNI data cannot be redistributed;
download the tables yourself (see the main README) and place them here.
`.gitignore` keeps everything in this folder except this file out of git.

Expected layout, with the row and column counts and SHA-256 hashes of the
files used for the paper:

| Path | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| `data/KeyADNItablesMerged/ADNIMERGE_14Apr2026.csv` | 16,421 | 116 | `b8af95d55fc43e92700adf027498f036a8655cedfbfd19c90399a2867e093a19` |
| `data/DiagnosisSummary/DXSUM_14Apr2026.csv` | 16,045 | 41 | `c9dcc9b1361c852c15300f5c881c7ba9e1cb00b2e17b7858b9ec3c5f3df336d7` |
| `data/UCSF-Cross-SectionFreeSurfer/UCSFFSX7_14Apr2026.csv` | 12,167 | 347 | `c818a71dad921238e3ebd4dfd38aa38ce18ca37624c8b671c71bed0196156dff` |
| `data/MRIQC_07May2026.csv` | 91,495 | 26 | `7ec2508d43bb9cfa244589becd87539cf76c7e974a4ca621b73d808effba39e6` |
| `data/UCBERKELEY_AMY_6MM_07May2026.csv` | 4,728 | 344 | `177e839ba3cdf41587af6e19fca001ee6eca93a554ec0ea29b9766119cf95499` |

The pipeline reads only the columns it needs from each table. When it runs it
writes the same inventory for your files to
`outputs/cohort/source_inventory.csv`. If every hash
matches, you have the paper's inputs and the pipeline reproduces the paper's
cohort and split. If the hashes differ (for example, a newer export), the
pipeline still runs, but the cohort, split and results will differ from the
paper.

To check the hashes yourself:

```bash
shasum -a 256 data/*.csv data/*/*.csv   # macOS
sha256sum data/*.csv data/*/*.csv       # Linux
```

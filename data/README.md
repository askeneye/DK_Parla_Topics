# Data

Data files are excluded from Git. Extract `Parlament_Topics_Dataset_prepared_snapshot.zip` into the repository root to restore:

- `data/prepared/`: tables, historical CAP links and model partitions.
- `data/annotations/`: completed bill annotations.
- `data/figure_inputs/`: plotting inputs and saved coordinates.

Run `python assemble_dataset.py` to generate `data/release/`. Public downloads do not include the project's annotations or prepared inputs.

## Original sources

| Source | Link | Local folder |
|---|---|---|
| Historical CAP bills | [Danish Policy Agendas](https://compagendas.la.utexas.edu/project/dk/datasets) | `raw/cap/` |
| ParlaMint-DK 4.1 | [CLARIN release](https://hdl.handle.net/11356/1912), file `ParlaMint-DK.tgz` | `raw/parlamint/` |
| ODA cases, votes and subjects | [Folketing open data](https://oda.ft.dk/) | `raw/oda_metadata/`, `raw/oda_topics/` |
| Original voting files and candidate tests | [Study replication material](https://www.michelecoscia.com/?page_id=2497); candidate tests originally supplied by Altinget | `raw/parliament/`, `raw/candidate_test/` |

Candidate-question labels and manual bill decisions are project annotations. Historical CAP data were collected by Christoffer Green-Pedersen and Peter Bjerre Mortensen. Downloaded versions may differ from the recorded snapshots; checksums are in `sources_and_settings/`.

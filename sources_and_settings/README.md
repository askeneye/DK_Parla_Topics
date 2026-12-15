# Sources and settings

This folder records where the data came from, which settings were used, and which results belong to the final dataset.

- `settings/`: processing, training and comparison settings.
- `test_metrics.csv`: reported historical test results.
- `final_topic_maps.json`: all 2,919 bills included in the current PCA and PaCMAP maps.
- `final_snapshot_inventory.json` and `final_20261210.json`: prepared snapshot and assembly information.
- `oda_extension_20261210.json`: the later ODA collection and its coverage checks.
- `original_runs/`: records of earlier processing runs. Their counts describe those runs, not necessarily the final dataset. They are retained as an audit trail.
- `local_snapshot_inventory.json`: file sizes and checksums for the original local inputs. This is a technical inventory, not required reading.

A checksum identifies a particular file version. These records help explain and check the work; they do not contain the underlying raw data or trained model weights.

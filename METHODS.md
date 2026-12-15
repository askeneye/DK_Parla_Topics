# Methods

## Parliamentary records and candidate links

The voting data combine the original Andersen and Coscia files with records collected from ODA. Individual For/Against responses are retained with actor, roll-call and case identifiers. Candidate records are linked within electoral periods using unique exact names, followed by the original Danish-character replacement key. Ambiguous names remain unmatched. Birth-date and party differences are retained as identity checks.

The passed-bill table contains 2,919 legislative cases with adopted or ratified status. A successful amendment or procedural vote alone does not establish adoption. Individual For/Against records exist for 2,887 bills; 32 have none. The broader voting dataset contains 712,076 records, including cases outside the passed-bill table.

## Historical CAP classification

Historical descriptions are divided chronologically: training 1953–2009, validation 2010–2013 and testing 2014–2016. The 2017 reserve is unused. Duplicate, conflict and overlap checks leave 10,618 training descriptions, 854 validation descriptions and 593 unique unseen test descriptions. All 622 original test records are also evaluated as a sensitivity check.

TF-IDF/SVM uses word unigrams and bigrams, balanced class weights and validation macro-F1 to select C. XLM-RoBERTa uses the same training and validation populations; epoch two is selected by validation macro-F1. Historical test accuracy/macro-F1 is 65.43%/59.17% for TF-IDF/SVM and 73.86%/69.96% for XLM-RoBERTa. These are historical evaluation results, not contemporary accuracy estimates.

The implementation is in `models/`; settings are in `sources_and_settings/settings/`.

## Additional topic sources and review

ODA subject tags are compared with CAP subtopic descriptions using multilingual E5. ParlaMint debate sections are linked to cases by parliamentary session and normalised case number, with uniqueness and date checks. The project's domain-to-CAP mapping converts ParlaMint information into possible CAP topics. Missing information remains unknown.

Review priority is calculated as `1 − highest softmax score + 0.1 × available source disagreements`. This is a heuristic, not a calibrated error probability. The 300 completed manual decisions include 168 transferred annotations and 132 additional reviews: 106 prioritised cases and 26 random checks. The manual labels differ from the original model prediction in 178 cases and agree in 122. The selected sample does not estimate overall accuracy.

## Final labels and assembly

Final label priority is manual decision, matched historical CAP annotation, then model prediction. There are 300 manual-review labels, 1,040 historical CAP labels and 1,579 model labels.

Historical matches require the same full title after Unicode, case, whitespace and terminal-period normalisation; the same calendar year; and one agreed major code among matching historical records. The year uses the official law date, falling back to the last recorded vote. This is a text-and-year linkage rather than an official identifier join. Manual decisions are retained.

`data/prepared/historical_cap_links.csv` records the historical annotations used by assembly. Original model predictions, manual decisions, historical labels and selected topics remain separate. Auxiliary compatibility fields refer to the original predictions.

`assemble_dataset.py` validates prepared inputs and completed annotations, applies label priority and exports the release tables and checksums. Reproduction requires the supplied prepared snapshot; this script does not reconstruct the pipeline from raw downloads alone.

## Text projections and retrieval

PCA and PaCMAP show all 2,919 passed bills, with colours based on final labels. The saved E5 and classifier embeddings are projected with seed 42. The plotting notebook redraws the saved coordinates. Classifier geometry reflects supervised CAP training; visual separation does not independently validate labels.

The TF-IDF retrieval diagnostic retains its original 2,514-case pool. It is an exploratory matching result, separate from the final bill release. The coverage notebook uses final topic labels and observed votes. Counts of MPs in both sources require at least one nonzero answer and one observed vote in the topic, rather than complete pairwise coverage.

Source inventories, configurations, projection diagnostics and original run records are in `sources_and_settings/` and `results/`. Original run records describe their recorded inputs and outputs, which can differ from the current release.

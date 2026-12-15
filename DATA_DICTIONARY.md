# Release tables

Files are generated in `data/release/`.

| Table | One row | Key |
|---|---|---|
| `bills.csv` / `.parquet` | Passed bill | `sagid` |
| `candidate_questions.csv` / `.parquet` | Question in an election | `election`, `question_id` |
| `candidate_answers.parquet` | Candidate response | `election`, `candidate_id`, `question_text` |
| `votes.parquet` | MP's recorded vote | `roll_call_id`, `actor_id` |

## Bill labels

| Field | Meaning |
|---|---|
| `cap_topic`, `cap_topic_name` | Final CAP code and name |
| `cap_label_source` | `human_review`, `historical_cap` or `model_prediction` |
| `human_cap_code` | Completed manual decision |
| `historical_cap_code` | Matched historical annotation; supporting fields record source rows and matching method |
| `predicted_cap_major_code` | Original XLM-RoBERTa prediction |
| `prediction_oda_compatible`, `prediction_parlamint_compatible` | Comparison with the original prediction; missing means unknown |
| `has_eligible_final_law_vote` | At least one type-1 roll call with an empty comment |
| `n_for_against_records`, `has_individual_for_against_records` | Observed voting coverage |

Label priority: manual decision, matched historical CAP annotation, model prediction. Historical matching uses the normalised full title and calendar year.

## Joins and encodings

- Votes to bills: `sagid` (many-to-one). Some votes concern cases outside the bill table.
- Answers to questions: `election` and `question_text` (many-to-one).
- Accepted candidate matches to votes: `election` and `actor_id`.
- Candidate answers retain their original encoding; zero means nonresponse.
- Votes contain For/Against records. Missing records are not inferred votes.
- Party labels identify the supplied source party, not necessarily the party on the voting date.

The term CSVs `P11_15_DK.csv`, `P15_19_DK.csv`, `P19_22_DK.csv` and `P22_26_DK.csv` contain the same votes. Their legacy names are `afstemningid` (roll-call ID), `aktørid` (actor ID), `typeid_x` (vote code), `dato` (date) and `party`. `Unnamed: 0` is a source index, not a join key.

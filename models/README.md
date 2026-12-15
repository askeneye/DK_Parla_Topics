# Model code

Run commands from the repository root. Training runs only through the commands below.

## Inputs and installation

Restore the prepared-data archive supplied alongside the repository. Training and evaluation read `data/prepared/cap/train.parquet`, `validation.parquet` and `test.parquet`. These are the original, uncleaned temporal partitions with text audit keys; the training code performs the documented duplicate, conflict and overlap checks. No neighbouring project folder is required.

```bash
python -m pip install -r models/requirements.txt
```

The settings used in the project are in `sources_and_settings/settings/cap_training.json`. The XLM-RoBERTa training implementation retains the original CUDA/GPU and mixed-precision setup. Pretrained weights are downloaded on explicit execution if not cached. Large weights and generated data are excluded from Git.

## Train the CAP classifiers (optional)

```bash
python models/train_tfidf.py --output results/reproduction/classifiers
python models/train_roberta.py --output results/reproduction/classifiers
```

TF-IDF/SVM selects C using validation macro-F1. XLM-RoBERTa selects its checkpoint using validation macro-F1. Training reads neither the test nor reserved 2017 data. Both commands refuse to overwrite an existing model folder. This is the original training implementation, adapted to local repository paths; reruns can vary with hardware and package versions. The reported historical scores remain saved separately.

## Evaluate saved classifiers (optional)

```bash
python models/evaluate_classifiers.py --model-dir results/reproduction/classifiers --output results/reproduction/test_metrics.json
```

This evaluates the 593 unique unseen test descriptions and all 622 original test records after model selection. It never fits a model. Run this only after fixing the development choices.

## Use pretrained E5 (optional; no training)

E5 is `intfloat/multilingual-e5-base`, at the original pinned revision. It uses attention-mask mean pooling, L2 normalization and a 512-token input limit.

```bash
python models/encode_e5.py --input data/release/bills.csv --text-column case_title --id-column sagid --role passage --output results/reproduction/bill_embeddings.npz
python models/encode_e5.py --input data/release/candidate_questions.csv --text-column question_text --id-column question_id --role query --output results/reproduction/question_embeddings.npz
```

Use `--offline` to require cached weights. Embedding rows retain the input order; question IDs can repeat across elections. The dot product of two normalized vectors equals their cosine similarity. Similarity does not establish a valid policy match or vote direction. This encoder reproduces the embedding method on the final release, not the smaller historical retrieval experiment's exact candidate pool. It does not fine-tune E5 or regenerate the saved PaCMAP coordinates.



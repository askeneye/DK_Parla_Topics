"""Development-only CAP training. Never loads test/reserve files or predicts ODA bills."""
import argparse
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score

from common import ROOT, digest, write_json


def clean_development(training, validation):
    """Apply independent within-split checks, with training-only overlap removal."""
    selected, audits = [], []
    training_keys = set(training.text_audit_key)
    for name, source in [("train", training), ("validation", validation)]:
        data = source.copy()
        conflicts = data.groupby("text_audit_key").cap_major_code.transform("nunique").gt(1)
        reason = pd.Series("", index=data.index)
        reason.loc[conflicts] = "conflicting_labels_within_" + name
        if name == "validation":
            reason.loc[data.text_audit_key.isin(training_keys)] = "text_seen_in_original_training"
        remaining = reason.eq("")
        duplicates = data.loc[remaining].duplicated("text_audit_key", keep="first")
        reason.loc[duplicates[duplicates].index] = "repeated_text_within_" + name
        audit = data[["cap_record_id", "text_group_id", "cap_major_code", "calendar_year_clean"]].copy()
        audit["split"] = name
        audit["exclusion_reason"] = reason
        audits.append(audit)
        selected.append(data.loc[reason.eq("")].copy().reset_index(drop=True))
    train, val = selected
    assert not set(train.text_audit_key) & set(val.text_audit_key)
    assert train.text_audit_key.is_unique and val.text_audit_key.is_unique
    return train, val, pd.concat(audits, ignore_index=True)


def score(y, predicted, codes):
    return {"accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=codes, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, predicted, labels=codes, average="weighted", zero_division=0)),
            "macro_recall": float(recall_score(y, predicted, labels=codes, average="macro", zero_division=0))}


def save_evaluation(folder, validation, predicted, codes):
    folder.mkdir(parents=True, exist_ok=True)
    metrics = score(validation.cap_major_code, predicted, codes)
    write_json(folder / "validation_metrics.json", metrics)
    report = classification_report(validation.cap_major_code, predicted, labels=codes,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(folder / "validation_classification_report.csv")
    pd.DataFrame(confusion_matrix(validation.cap_major_code, predicted, labels=codes),
                 index=codes, columns=codes).to_csv(folder / "validation_confusion_matrix.csv")
    predictions = validation[["cap_record_id", "text", "cap_major_code", "cap_topic_name", "calendar_year_clean"]].copy()
    predictions["predicted_cap_code"] = predicted
    predictions["correct"] = predictions.cap_major_code.eq(predictions.predicted_cap_code)
    predictions.to_parquet(folder / "validation_predictions.parquet", index=False)
    return metrics


def train_tfidf(train, val, codes, folder, settings):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    best_score, best, rows = -1, None, []
    folder.mkdir()
    for c in settings["tfidf_C"]:
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                       max_features=100000)),
            ("classifier", LinearSVC(C=c, class_weight="balanced", random_state=settings["seed"], dual="auto", max_iter=20000))])
        pipeline.fit(train.text, train.cap_major_code.astype(int))
        predictions = pipeline.predict(val.text)
        metrics = score(val.cap_major_code, predictions, codes)
        rows.append({"C": c, **metrics})
        print("TF-IDF", rows[-1], flush=True)
        if metrics["macro_f1"] > best_score:
            best_score, best = metrics["macro_f1"], pipeline
    pd.DataFrame(rows).to_csv(folder / "validation_candidates.csv", index=False)
    joblib.dump(best, folder / "model.joblib")
    return save_evaluation(folder, val, best.predict(val.text), codes)


def train_roberta(train, val, codes, folder, settings):
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("This training configuration requires the available CUDA GPU")
    set_seed(settings["seed"])
    torch.set_num_threads(4)
    mapping = {int(code): index for index, code in enumerate(codes)}
    tokenizer = AutoTokenizer.from_pretrained(settings["model_name"], revision=settings["revision"], local_files_only=False)
    encoded, lengths = [], {}
    for name, frame in [("train", train), ("validation", val)]:
        tokens = tokenizer(frame.text.tolist(), truncation=False)
        lengths[name] = {"rows": len(frame), "over_max_length": sum(len(x) > settings["max_length"] for x in tokens["input_ids"]),
                         "maximum_tokens": max(map(len, tokens["input_ids"]))}
        data = []
        for i, label in enumerate(frame.cap_major_code):
            item = tokenizer(frame.text.iloc[i], truncation=True, max_length=settings["max_length"])
            item["labels"] = mapping[int(label)]
            data.append(item)
        encoded.append(data)
    folder.mkdir()
    write_json(folder / "token_lengths.json", lengths)
    def collate(items):
        labels = torch.tensor([item["labels"] for item in items], dtype=torch.long)
        batch = tokenizer.pad([{k: v for k, v in item.items() if k != "labels"} for item in items],
                              padding=True, pad_to_multiple_of=8, return_tensors="pt")
        batch["labels"] = labels
        return batch
    generator = torch.Generator().manual_seed(settings["seed"])
    train_loader = DataLoader(encoded[0], batch_size=settings["batch_size"], shuffle=True,
                              collate_fn=collate, generator=generator)
    val_loader = DataLoader(encoded[1], batch_size=settings["batch_size"] * 2, collate_fn=collate)
    model = AutoModelForSequenceClassification.from_pretrained(
        settings["model_name"], revision=settings["revision"], local_files_only=False, num_labels=len(codes),
        id2label={i: str(code) for code, i in mapping.items()}, label2id={str(code): i for code, i in mapping.items()})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda")
    counts = train.cap_major_code.value_counts()
    weights = torch.tensor([len(train) / (len(codes) * counts[code]) for code in codes], device="cuda", dtype=torch.float)
    write_json(folder / "runtime.json", {"torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0), "class_weights": {str(code): float(weights[i]) for i, code in enumerate(codes)},
        "precision": "fp16 autocast with gradient scaling", "gradient_checkpointing": True})
    decay = [p for n, p in model.named_parameters() if not (n.endswith("bias") or "LayerNorm.weight" in n)]
    no_decay = [p for n, p in model.named_parameters() if n.endswith("bias") or "LayerNorm.weight" in n]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": settings["weight_decay"]},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=settings["learning_rate"], foreach=False)
    accumulation = settings["gradient_accumulation"]
    updates = math.ceil(len(train_loader) / accumulation) * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(updates * settings["warmup_ratio"]), updates)
    scaler = torch.amp.GradScaler("cuda")
    history, best, started = [], -1, time.time()
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            labels = batch.pop("labels")
            # Normalize weighted losses by sample count, not batch-specific weight sum.
            # This keeps class weighting coherent across small accumulated microbatches.
            window_size = min(accumulation, len(train_loader) - ((step - 1) // accumulation) * accumulation)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=weights, reduction="sum")
                loss = loss / (settings["batch_size"] * window_size)
            scaler.scale(loss).backward()
            loss_sum += float(loss.detach()) * window_size
            if step % accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 100 == 0 or step == len(train_loader):
                progress = {"epoch": epoch, "batch": step, "batches": len(train_loader),
                            "elapsed_seconds": round(time.time() - started, 1)}
                write_json(folder / "progress.json", progress)
                print("XLM-R progress", progress, flush=True)
        model.eval()
        predictions = []
        with torch.inference_mode():
            for batch in val_loader:
                batch.pop("labels")
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(**{k: v.to("cuda") for k, v in batch.items()}).logits
                predictions.extend([codes[i] for i in logits.argmax(-1).cpu().tolist()])
        metrics = score(val.cap_major_code, predictions, codes)
        history.append({"epoch": epoch, "mean_training_loss": loss_sum / len(train_loader), **metrics})
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
        print("XLM-R validation", history[-1], flush=True)
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            model.save_pretrained(folder / "model")
            tokenizer.save_pretrained(folder / "model")
            save_evaluation(folder, val, predictions, codes)
            write_json(folder / "selected_checkpoint.json", {"epoch": epoch, "validation_macro_f1": best})
    return json.loads((folder / "validation_metrics.json").read_text())


def run(destination, method):
    import sklearn
    destination = Path(destination)
    if not destination.is_absolute():
        destination = ROOT / destination
    requested = [name for name in ["tfidf", "xlmr"] if method in ["both", name]]
    if any((destination / name).exists() for name in requested):
        raise FileExistsError("Choose a fresh output directory; existing models are protected")
    destination.mkdir(parents=True, exist_ok=True)
    settings_path = ROOT / "sources_and_settings/settings/cap_training.json"
    settings = json.loads(settings_path.read_text())
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in [settings_path,
        ROOT / "data/prepared/cap/train.parquet", ROOT / "data/prepared/cap/validation.parquet"]}
    train, val, audit = clean_development(pd.read_parquet(ROOT / "data/prepared/cap/train.parquet"),
                                         pd.read_parquet(ROOT / "data/prepared/cap/validation.parquet"))
    codes = sorted(train.cap_major_code.astype(int).unique().tolist())
    if len(codes) != 21 or set(val.cap_major_code) - set(codes):
        raise ValueError("Unexpected training/validation topic coverage")
    print("Modelling rows", len(train), len(val), flush=True)
    audit.to_csv(destination / "development_row_audit.csv", index=False)
    pd.crosstab(audit.split, audit.exclusion_reason.replace("", "included")).to_csv(destination / "row_audit_summary.csv")
    manifest_path = destination / "run_manifest.json"
    manifest = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
                "settings": settings, "train_rows": len(train), "validation_rows": len(val), "cap_codes": codes,
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "training_run": True, "training_complete": False, "bill_classification_complete": False,
                "test_evaluated": False, "selection": "validation macro F1 only",
                "policy": "Within-split conflicting text excluded; exact repeats collapsed; validation overlap with original train excluded; no test/reserve data read."}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["inputs"] != inputs:
            raise ValueError("Run inputs changed; choose a fresh output directory")
        for name in ["tfidf", "xlmr"]:
            if name in old:
                manifest[name] = old[name]
    write_json(manifest_path, manifest)
    for name, function in [("tfidf", train_tfidf), ("xlmr", train_roberta)]:
        if method not in ["both", name]:
            continue
        folder = destination / name
        if folder.exists():
            raise FileExistsError(f"Protecting existing model: {folder}")
        metrics = function(train, val, codes, folder, settings)
        manifest[name] = metrics
        write_json(manifest_path, manifest)
    for path, expected in inputs.items():
        assert digest(ROOT / path) == expected
    manifest["training_complete"] = all((destination / name / "validation_metrics.json").exists() for name in ["tfidf", "xlmr"])
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--method", choices=["tfidf", "xlmr", "both"], default="both")
    parser.add_argument("--output", default="results/reproduction/classifiers")
    args = parser.parse_args()
    run(args.output, args.method)

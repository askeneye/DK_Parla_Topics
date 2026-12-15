"""Evaluate saved classifiers on historical test data; never train or tune."""
import argparse
from pathlib import Path
from common import ROOT, write_json
from classifier_training import score

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='Directory containing tfidf/ and xlmr/')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a fresh results filename')
    import numpy as np
    import pandas as pd
    import joblib
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    cap = ROOT / 'data/prepared/cap'
    train, val, test = [pd.read_parquet(cap / (name+'.parquet')) for name in ['train','validation','test']]
    seen = set(train.text_audit_key) | set(val.text_audit_key)
    mask = ~test.text_audit_key.isin(seen) & ~test.text_audit_key.duplicated(keep='first')
    codes = sorted(train.cap_major_code.astype(int).unique().tolist())
    predictions = {'tfidf':joblib.load(args.model_dir/'tfidf/model.joblib').predict(test.text)}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    folder = args.model_dir/'xlmr/model'
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).to(device).eval()
    output = []
    with torch.inference_mode():
        for start in range(0,len(test),8):
            batch = tok(test.text.iloc[start:start+8].tolist(),padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
            output.extend(int(model.config.id2label[int(i)]) for i in model(**batch).logits.argmax(-1).cpu())
    predictions['xlmr'] = np.array(output)
    rows = []
    for name,predicted in predictions.items():
        for population,selected in [('primary_unseen_unique',mask.to_numpy()),('all_original_test_records',np.ones(len(test),dtype=bool))]:
            rows.append({'model':name,'population':population,'rows':int(selected.sum()),**score(test.cap_major_code.to_numpy()[selected],predicted[selected],codes)})
    write_json(args.output,rows)

if __name__ == '__main__':
    main()

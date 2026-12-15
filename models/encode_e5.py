"""Encode titles/questions with the original pretrained E5 model; no training."""
import argparse
from pathlib import Path
from common import digest, write_json

MODEL = 'intfloat/multilingual-e5-base'
REVISION = 'd128750597153bb5987e10b1c3493a34e5a4502a'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--text-column', required=True)
    parser.add_argument('--id-column', required=True)
    parser.add_argument('--role', choices=['query', 'passage'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--offline', action='store_true', help='Use cached weights only')
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Choose a fresh output filename')
    if args.batch_size < 1:
        raise ValueError('Batch size must be positive')
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModel, AutoTokenizer
    frame = pd.read_parquet(args.input) if args.input.suffix == '.parquet' else pd.read_csv(args.input)
    if frame.empty or frame[args.text_column].isna().any() or frame[args.id_column].isna().any():
        raise ValueError('Input must contain nonempty rows with text and IDs')
    texts = frame[args.text_column].astype(str).tolist()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=args.offline)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=args.offline).to(device).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), args.batch_size):
            inputs = [args.role + ': ' + text for text in texts[start:start+args.batch_size]]
            batch = tok(inputs, padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    vectors = np.concatenate(vectors)
    assert np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        np.savez_compressed(stream, ids=frame[args.id_column].astype(str).to_numpy(dtype=str), vectors=vectors)
    write_json(args.output.with_suffix('.json'), {'model':MODEL,'revision':REVISION,'role':args.role,
        'input_sha256':digest(args.input),'rows':len(frame),'text_column':args.text_column,
        'max_length':512,'pooling':'attention-mask mean followed by L2 normalization','training':False})

if __name__ == '__main__':
    main()

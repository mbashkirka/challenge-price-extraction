import argparse
import gc
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup, set_seed


MODEL = 'ai-forever/ruBert-base'
MAX_LENGTH = 384
STRIDE = 96
MAX_ANSWER = 24
VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']
PATH = Path('data/prepared')


def load_data(name):
    return pd.read_csv(PATH / f'{name}.csv', dtype=str, keep_default_na=False)


def make_context(row):
    text = f'Категория: {row.vertical}\n'
    buyers = []
    for i, msg in enumerate(json.loads(row.payload)):
        text += 'Продавец: ' if msg['side'] else 'Покупатель: '
        start = len(text)
        text += msg['text']
        if not msg['side']:
            buyers.append((i, start, len(text)))
        text += '\n'
    return text, buyers


def make_features(df, tokenizer, training=False):
    features, contexts = [], []
    skipped = 0
    for row_id, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc='Tokenizing')):
        text, buyers = make_context(row)
        contexts.append(text)
        safe_text = ''.join('\ufffd' if 0xD800 <= ord(c) <= 0xDFFF else c for c in text)
        tokens = tokenizer(
            'Какую максимальную цену покупатель готов заплатить?', safe_text,
            truncation='only_second', max_length=MAX_LENGTH, stride=STRIDE,
            return_overflowing_tokens=True, return_offsets_mapping=True
        )
        windows = []
        for k, ids in enumerate(tokens['input_ids']):
            offsets = tokens['offset_mapping'][k]
            seq = tokens.sequence_ids(k)
            cls = ids.index(tokenizer.cls_token_id)
            roles = [-1] * len(ids)
            for j, (a, b) in enumerate(offsets):
                if seq[j] == 1 and a < b:
                    for i, start, end in buyers:
                        if start <= a and b <= end:
                            roles[j] = i
                            break
            inputs = {key: tokens[key][k] for key in tokenizer.model_input_names if key in tokens}
            span = (cls, cls)
            if training and row.target != 'NONE':
                for j, (a, _) in enumerate(offsets):
                    if roles[j] < 0 or not text.startswith(row.target, a):
                        continue
                    end = a + len(row.target)
                    for l in range(j, min(j + MAX_ANSWER, len(ids))):
                        if roles[l] != roles[j]:
                            break
                        if offsets[l][1] == end:
                            span = (j, l)
                            break
                    if span != (cls, cls):
                        break
            windows.append((inputs, row_id, offsets, roles, cls, span))
        if training and row.target != 'NONE' and all(f[-1] == (f[-2], f[-2]) for f in windows):
            skipped += 1
            continue
        features.extend(windows)
    if training:
        positives = df['target'].ne('NONE').sum()
        print(f'Train span coverage: {(positives-skipped)/max(1, positives):.4f}; skipped: {skipped}')
    return features, contexts


def make_loader(features, tokenizer, batch_size, shuffle=False):
    def collate(batch):
        inputs = tokenizer.pad([f[0] for f in batch], return_tensors='pt')
        return inputs, batch
    return DataLoader(features, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def best_span(start, end, offsets, roles, cls, text):
    roles = np.asarray(roles)
    n = len(roles)
    starts = np.arange(n)[:, None]
    ends = starts + np.arange(MAX_ANSWER)[None, :]
    safe_ends = np.minimum(ends, n - 1)
    valid = (ends < n) & (roles[:, None] >= 0) & (roles[:, None] == roles[safe_ends])
    scores = start[:n, None] + end[safe_ends]
    scores[~valid] = -np.inf
    while np.isfinite(scores).any():
        i, delta = np.unravel_index(scores.argmax(), scores.shape)
        price = text[offsets[i][0]:offsets[i + delta][1]]
        if price and price == price.strip() and not any(0xD800 <= ord(c) <= 0xDFFF for c in price):
            return price, float(scores[i, delta] - start[cls] - end[cls])
        scores[i, delta] = -np.inf
    return 'NONE', -np.inf


@torch.inference_mode()
def predict_scores(model, loader, contexts, device):
    model.eval()
    best = [('NONE', -np.inf) for _ in contexts]
    for inputs, batch in tqdm(loader, desc='Predicting', leave=False):
        out = model(**inputs.to(device))
        starts = out.start_logits.float().cpu().numpy()
        ends = out.end_logits.float().cpu().numpy()
        for start, end, (_, row, offsets, roles, cls, _) in zip(starts, ends, batch):
            price, score = best_span(start, end, offsets, roles, cls, contexts[row])
            if score > best[row][1]:
                best[row] = price, score
    return pd.DataFrame(best, columns=['price', 'score'])


def apply_threshold(scores, threshold=0):
    return scores['price'].where(scores['score'] > threshold, 'NONE')


def predict(model, loader, contexts, device):
    return apply_threshold(predict_scores(model, loader, contexts, device))


def evaluate(df, predictions):
    scores = []
    for vertical in VERTICALS:
        mask = df['vertical'].eq(vertical)
        gold, pred = df.loc[mask, 'target'], predictions[mask]
        p, t = pred.ne('NONE').sum(), gold.ne('NONE').sum()
        c = (pred.eq(gold) & gold.ne('NONE')).sum()
        f1 = 2*c/(p+t) if p+t else 0
        scores.append(f1)
        print(f'{vertical:10s} P={p:4d} T={t:4d} C={c:4d} F1={f1:.4f}')
    score = float(np.mean(scores))
    print(f'Macro-F1: {score:.4f}')
    return score


def constrained_loss(start_logits, end_logits, start, end, weights, roles, cls):
    start_logits = start_logits.float()
    end_logits = end_logits.float()
    length = start_logits.size(1)
    positions = torch.arange(length, device=start_logits.device)
    ends = positions[:, None] + torch.arange(MAX_ANSWER, device=positions.device)[None, :]
    safe = ends.clamp(max=length - 1)
    valid = (ends < length)[None] & (roles[:, :, None] >= 0) & (roles[:, :, None] == roles[:, safe])
    scores = start_logits[:, :, None] + end_logits[:, safe]
    scores = scores.masked_fill(~valid, -torch.inf)
    row = torch.arange(start_logits.size(0), device=positions.device)
    null = start_logits[row, cls] + end_logits[row, cls]
    log_z = torch.logsumexp(torch.cat((null[:, None], scores.flatten(1)), dim=1), dim=1)
    target = start_logits[row, start] + end_logits[row, end]
    return ((log_z - target) * weights).mean()



def train_model(args, device):
    path = Path(args.checkpoint)
    if path.exists():
        raise SystemExit(f'Checkpoint already exists: {path}. Use --eval, --predict or another --checkpoint.')
    train = load_data('train').reset_index(drop=True)
    set_seed(args.seed)
    print(f'Train: {len(train)}; seed: {args.seed}')
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    features, _ = make_features(train, tokenizer, training=True)
    loader = make_loader(features, tokenizer, args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    bf16 = args.precision != 'fp32' and device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if args.precision == 'bf16' and not bf16:
        raise ValueError('BF16 requires a supported CUDA GPU')
    print(f'Precision: {"BF16 autocast" if bf16 else "FP32"}; steps per epoch: {len(loader)}')
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        bar = tqdm(loader, desc=f'Epoch {epoch}/{args.epochs}')
        for inputs, batch in bar:
            inputs = inputs.to(device)
            start = torch.tensor([f[-1][0] for f in batch], device=device)
            end = torch.tensor([f[-1][1] for f in batch], device=device)
            roles = torch.tensor([f[3] + [-1] * (inputs['input_ids'].size(1) - len(f[3])) for f in batch], device=device)
            cls = torch.tensor([f[4] for f in batch], device=device)
            weights = torch.ones(len(batch), device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
                out = model(**inputs)
                loss = constrained_loss(out.start_logits, out.end_logits, start, end, weights, roles, cls)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            bar.set_postfix(loss=f'{np.mean(losses[-50:]):.4f}')
        print(f'Epoch {epoch} loss: {np.mean(losses):.4f}')
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    settings = dict(mode='full', fold=None, model=args.model, seed=args.seed, epochs=args.epochs,
                    batch_size=args.batch_size, lr=args.lr, precision=args.precision,
                    train_size=len(train), save_epoch=args.epochs, weight_power=0.0,
                    loss='constrained_span', best_epoch=args.epochs, internal_macro_f1=None)
    (path / 'cv_settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print(f'Saved checkpoint: {path}')


def evaluate_checkpoint(args, device, name):
    path = Path(args.checkpoint)
    if not (path / 'config.json').is_file():
        raise SystemExit(f'Checkpoint not found: {path}')
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(path).to(device)
    df = load_data(name).reset_index(drop=True)
    features, contexts = make_features(df, tokenizer)
    predictions = predict(model, make_loader(features, tokenizer, args.batch_size), contexts, device)
    if name == 'val':
        evaluate(df, predictions)
        output = Path('predictions/val/qa_full_val_predictions.csv')
    else:
        output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    assert df['chat_id'].is_unique
    assert len(predictions) == len(df) and predictions.notna().all()
    assert predictions.str.strip().ne('').all()
    pd.DataFrame({'chat_id': df['chat_id'], 'target_price': predictions}).to_csv(output, index=False, encoding='utf-8')
    print(f'Saved {output}: {len(df)} rows')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--checkpoint', default='checkpoints/qa_full')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--precision', choices=['auto', 'bf16', 'fp32'], default='auto')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--output', default='answer.csv')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--eval', action='store_true')
    mode.add_argument('--predict', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('Invalid training hyperparameters')
    required = ['test'] if args.predict else ['val'] if args.eval else ['train', 'val']
    if not all((PATH / f'{name}.csv').is_file() for name in required):
        raise SystemExit('Run python prepare.py first')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    print(f'Device: {device}')
    if args.predict:
        evaluate_checkpoint(args, device, 'test')
    elif args.eval:
        evaluate_checkpoint(args, device, 'val')
    else:
        train_model(args, device)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        evaluate_checkpoint(args, device, 'val')


if __name__ == '__main__':
    main()

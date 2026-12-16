import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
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


def split_train(df):
    groups = df['payload'].map(lambda x: json.dumps(json.loads(x), sort_keys=True))
    labels = df['vertical'] + '_' + df['target'].ne('NONE').astype(str)
    cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    train, dev = next(cv.split(df, labels, groups))
    return df.iloc[train].reset_index(drop=True), df.iloc[dev].reset_index(drop=True)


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


def f1(gold, pred):
    p = pred.ne('NONE').sum()
    t = gold.ne('NONE').sum()
    c = (pred.eq(gold) & gold.ne('NONE')).sum()
    return 2*c/(p+t) if p+t else 0.0


def macro_f1(df, pred):
    return float(np.mean([
        f1(df.loc[df['vertical'].eq(v), 'target'], pred[df['vertical'].eq(v)])
        for v in VERTICALS
    ]))


def choose_thresholds(dev, scores):
    grid = np.arange(-6, 6.01, 0.5)
    results = [(float(t), macro_f1(dev, apply_threshold(scores, t))) for t in grid]
    global_threshold, _ = max(results, key=lambda x: (x[1], -abs(x[0])))
    thresholds = {}
    for v in VERTICALS:
        mask = dev['vertical'].eq(v)
        gold = dev.loc[mask, 'target']
        local = scores.loc[mask]
        base = f1(gold, apply_threshold(local, global_threshold))
        candidates = [global_threshold + d for d in (-1, -0.5, 0, 0.5, 1)]
        best = max(candidates, key=lambda t: (f1(gold, apply_threshold(local, t)), -abs(t-global_threshold)))
        gain = f1(gold, apply_threshold(local, best)) - base
        min_gain = 0.03 if gold.ne('NONE').sum() < 50 else 0.01
        thresholds[v] = float(best if gain >= min_gain else global_threshold)
    return global_threshold, thresholds


def calibrated_predictions(df, scores, thresholds):
    threshold = df['vertical'].map(thresholds)
    if threshold.isna().any():
        raise ValueError('Missing threshold for a vertical')
    return apply_threshold(scores, threshold)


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


def save_predictions(df, predictions, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'chat_id': df['chat_id'], 'target_price': predictions}).to_csv(path, index=False)


def train_model(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    train, dev = split_train(load_data('train'))
    if args.smoke:
        train = train.sample(n=min(128, len(train)), random_state=42).reset_index(drop=True)
        dev = dev.sample(n=min(64, len(dev)), random_state=42).reset_index(drop=True)
    print(f'Internal train: {len(train)}, internal val: {len(dev)}')
    train_features, _ = make_features(train, tokenizer, training=True)
    dev_features, dev_contexts = make_features(dev, tokenizer)
    train_loader = make_loader(train_features, tokenizer, args.batch_size, shuffle=True)
    dev_loader = make_loader(dev_features, tokenizer, args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epochs = 1 if args.smoke else args.epochs
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    best = -1
    for epoch in range(epochs):
        model.train()
        losses = []
        bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for inputs, batch in bar:
            inputs = inputs.to(device)
            start = torch.tensor([f[-1][0] for f in batch], device=device)
            end = torch.tensor([f[-1][1] for f in batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, start_positions=start, end_positions=end).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            bar.set_postfix(loss=f'{np.mean(losses[-50:]):.4f}')
        print(f'Epoch {epoch+1} loss: {np.mean(losses):.4f}')
        score = evaluate(dev, predict(model, dev_loader, dev_contexts, device))
        if score > best:
            best = score
            model.save_pretrained(args.checkpoint)
            tokenizer.save_pretrained(args.checkpoint)
            (Path(args.checkpoint) / 'thresholds.json').unlink(missing_ok=True)
            print(f'Saved checkpoint: {args.checkpoint}')
    if not args.smoke:
        del optimizer, scheduler, model
        evaluate_checkpoint(args, device, 'val', 'predictions/val/qa_val_predictions.csv')


def evaluate_checkpoint(args, device, name, output):
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.checkpoint).to(device)
    df = load_data(name)
    features, contexts = make_features(df, tokenizer)
    scores = predict_scores(model, make_loader(features, tokenizer, args.batch_size), contexts, device)
    if args.calibrated:
        thresholds = json.loads((Path(args.checkpoint) / 'thresholds.json').read_text())
        if args.calibrated == 'global':
            predictions = apply_threshold(scores, thresholds['global'])
        else:
            predictions = calibrated_predictions(df, scores, thresholds['verticals'])
    else:
        predictions = apply_threshold(scores)
    if name == 'val':
        evaluate(df, predictions)
    save_predictions(df, predictions, output)
    print(f'Saved {output}: {len(predictions)} rows')


def calibrate(args, device):
    train, dev = split_train(load_data('train'))
    print(f'Internal train: {len(train)}, internal val: {len(dev)}')
    print('Internal val positives:')
    print(dev[dev['target'].ne('NONE')].groupby('vertical').size().reindex(VERTICALS, fill_value=0))
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.checkpoint).to(device)
    features, contexts = make_features(dev, tokenizer)
    scores = predict_scores(model, make_loader(features, tokenizer, args.batch_size), contexts, device)
    print('Internal val: threshold 0')
    evaluate(dev, apply_threshold(scores))
    global_threshold, thresholds = choose_thresholds(dev, scores)
    print(f'Internal val: global threshold {global_threshold:+.1f}')
    evaluate(dev, apply_threshold(scores, global_threshold))
    print('Internal val: vertical thresholds', thresholds)
    evaluate(dev, calibrated_predictions(dev, scores, thresholds))
    path = Path(args.checkpoint) / 'thresholds.json'
    path.write_text(json.dumps({'global': global_threshold, 'verticals': thresholds}, indent=2))
    print(f'Saved {path}')
    val = load_data('val')
    features, contexts = make_features(val, tokenizer)
    scores = predict_scores(model, make_loader(features, tokenizer, args.batch_size), contexts, device)
    print('Official val: threshold 0')
    evaluate(val, apply_threshold(scores))
    print(f'Official val: global threshold {global_threshold:+.1f}')
    evaluate(val, apply_threshold(scores, global_threshold))
    print('Official val: vertical thresholds')
    predictions = calibrated_predictions(val, scores, thresholds)
    evaluate(val, predictions)
    save_predictions(val, predictions, 'predictions/val/qa_calibrated_val_predictions.csv')
    print(f'Saved qa_calibrated_val_predictions.csv: {len(predictions)} rows')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--checkpoint', default='checkpoints/qa')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--calibrated', nargs='?', const='vertical', choices=['global', 'vertical'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if sum([args.predict, args.smoke, args.calibrate]) > 1:
        parser.error('--predict, --smoke and --calibrate cannot be combined')
    if args.calibrated and not args.predict:
        parser.error('--calibrated requires --predict')
    if args.smoke:
        args.checkpoint = 'checkpoints/qa_smoke'
    if not all((PATH / f'{name}.csv').exists() for name in ['train', 'val', 'test']):
        raise SystemExit('Run python prepare.py first')
    set_seed(42)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    device = torch.device(device)
    print(f'Device: {device}')
    if args.calibrate:
        calibrate(args, device)
    elif args.predict:
        output = 'predictions/test/qa_calibrated_answer.csv' if args.calibrated else 'predictions/test/qa_answer.csv'
        evaluate_checkpoint(args, device, 'test', output)
    else:
        train_model(args, device)


if __name__ == '__main__':
    main()


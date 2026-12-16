import argparse
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from baseline import candidates, number_value
from qa import MODEL, evaluate, load_data, make_context, make_features, save_predictions, split_train


class Ranker(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(hidden * 2 + 5, hidden), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, inputs, starts, ends, extra, mask):
        hidden = self.encoder(**inputs).last_hidden_state
        rows = torch.arange(hidden.size(0), device=hidden.device)[:, None]
        x = torch.cat([hidden[rows, starts], hidden[rows, ends], extra.to(hidden.dtype)], dim=-1)
        return self.head(x).squeeze(-1).float().masked_fill(~mask, -torch.inf)


def make_rank_features(df, tokenizer, training=False):
    windows, contexts = make_features(df, tokenizer)
    all_candidates = []
    for row, text in zip(df.itertuples(index=False), contexts):
        _, buyers = make_context(row)
        spans = []
        for role, start, end in buyers:
            for a, b in candidates(text[start:end]):
                price = text[start+a:start+b]
                if price and price == price.strip() and not any(0xD800 <= ord(c) <= 0xDFFF for c in price):
                    spans.append((role, start+a, start+b, price))
        all_candidates.append(spans)

    result, covered, raw_covered = [], set(), set()
    targets = df['target'].tolist() if 'target' in df else None
    if targets is not None:
        raw_covered = {i for i, spans in enumerate(all_candidates)
                       if targets[i] != 'NONE' and any(s[3] == targets[i] for s in spans)}

    for inputs, row, offsets, roles, cls, _ in windows:
        tokens = {}
        for j, (role, (a, b)) in enumerate(zip(roles, offsets)):
            if role >= 0:
                tokens.setdefault(role, []).append((j, a, b))
        bounds = {role: ([t[1] for t in ts], [t[2] for t in ts]) for role, ts in tokens.items()}
        spans = []
        for role, a, b, price in all_candidates[row]:
            if role not in tokens:
                continue
            ts = tokens[role]
            left, right = bounds[role]
            i, j = bisect_right(right, a), bisect_left(left, b)-1
            if i >= len(ts) or j < i or a < left[i] or b > right[j]:
                continue
            extra = [number_value(price)/20, min(len(price), 64)/32,
                     min(a-left[i], 32)/16, min(right[j]-b, 32)/16, 0.0]
            spans.append((ts[i][0], ts[j][0], extra, price))
        if not spans:
            continue
        spans.append((cls, cls, [0., 0., 0., 0., 1.], 'NONE'))
        labels = [False] * len(spans)
        if targets is not None:
            labels = [s[3] == targets[row] for s in spans]
            if targets[row] != 'NONE' and any(labels):
                covered.add(row)
            if not any(labels):
                labels[-1] = True
        result.append((inputs, row, spans, labels))

    if targets is not None:
        positive = sum(t != 'NONE' for t in targets)
        print(f'Raw candidate recall: {len(raw_covered)/max(1, positive):.4f}')
        print(f'Tokenized candidate recall: {len(covered)/max(1, positive):.4f}')
        if training:
            result = [f for f in result if targets[f[1]] == 'NONE' or f[1] in covered]
            print(f'Positive dialogs skipped: {positive-len(covered)}')
    print(f'Windows with candidates: {len(result)}')
    return result


def make_loader(features, tokenizer, batch_size, shuffle=False):
    def collate(batch):
        inputs = tokenizer.pad([f[0] for f in batch], return_tensors='pt')
        size = max(len(f[2]) for f in batch)
        starts = torch.zeros((len(batch), size), dtype=torch.long)
        ends = torch.zeros_like(starts)
        extra = torch.zeros((len(batch), size, 5))
        mask = torch.zeros((len(batch), size), dtype=torch.bool)
        labels = torch.zeros_like(mask)
        for i, (_, _, spans, gold) in enumerate(batch):
            n = len(spans)
            starts[i, :n] = torch.tensor([s[0] for s in spans])
            ends[i, :n] = torch.tensor([s[1] for s in spans])
            extra[i, :n] = torch.tensor([s[2] for s in spans])
            mask[i, :n] = True
            labels[i, :n] = torch.tensor(gold)
        return inputs, starts, ends, extra, mask, labels, batch
    return DataLoader(features, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def forward(model, batch, device):
    inputs, starts, ends, extra, mask, _, _ = batch
    return model(inputs.to(device), starts.to(device), ends.to(device), extra.to(device), mask.to(device))


def ranking_loss(scores, labels):
    return (scores.logsumexp(dim=1) - scores.masked_fill(~labels, -torch.inf).logsumexp(dim=1)).mean()


@torch.inference_mode()
def predict(model, loader, size, device, amp):
    model.eval()
    best = [('NONE', 0.) for _ in range(size)]
    for batch in tqdm(loader, desc='Predicting', leave=False):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            scores = forward(model, batch, device).cpu().numpy()
        for values, (_, row, spans, _) in zip(scores, batch[-1]):
            n = len(spans)
            i = int(values[:n-1].argmax())
            margin = float(values[i] - values[n-1])
            if margin > best[row][1]:
                best[row] = spans[i][3], margin
    return pd.Series([p for p, _ in best])


def save_model(model, tokenizer, path):
    path.mkdir(parents=True, exist_ok=True)
    model.encoder.config.save_pretrained(path)
    tokenizer.save_pretrained(path)
    torch.save(model.state_dict(), path / 'ranker.pt')


def evaluate_checkpoint(args, device, name):
    path = Path(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = Ranker(AutoModel.from_config(AutoConfig.from_pretrained(path)))
    model.load_state_dict(torch.load(path / 'ranker.pt', map_location='cpu', weights_only=True))
    model.to(device)
    df = load_data(name)
    features = make_rank_features(df, tokenizer)
    loader = make_loader(features, tokenizer, args.batch_size)
    predictions = predict(model, loader, len(df), device, device.type == 'cuda' and not args.fp32)
    if name == 'val':
        evaluate(df, predictions)
    output = 'predictions/val/ranker_val_predictions.csv' if name == 'val' else 'predictions/test/ranker_answer.csv'
    save_predictions(df, predictions, output)
    print(f'Saved {output}: {len(predictions)} rows')


def train_model(args, device):
    train, dev = split_train(load_data('train'))
    if args.smoke:
        train = train.sample(n=min(128, len(train)), random_state=42).reset_index(drop=True)
        dev = dev.sample(n=min(64, len(dev)), random_state=42).reset_index(drop=True)
    print(f'Internal train: {len(train)}, internal val: {len(dev)}')
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = Ranker(AutoModel.from_pretrained(args.model)).to(device)
    train_features = make_rank_features(train, tokenizer, training=True)
    dev_features = make_rank_features(dev, tokenizer)
    train_loader = make_loader(train_features, tokenizer, args.batch_size, shuffle=True)
    dev_loader = make_loader(dev_features, tokenizer, args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epochs = 1 if args.smoke else args.epochs
    steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps*0.1), steps)
    amp = device.type == 'cuda' and not args.fp32
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    print(f'FP16: {amp}; optimizer steps per epoch: {len(train_loader)}')
    best = -1.
    for epoch in range(epochs):
        model.train()
        losses = []
        bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for batch in bar:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                scores = forward(model, batch, device)
                loss = ranking_loss(scores, batch[5].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            losses.append(loss.item())
            bar.set_postfix(loss=f'{np.mean(losses[-50:]):.4f}')
        print(f'Epoch {epoch+1} loss: {np.mean(losses):.4f}')
        score = evaluate(dev, predict(model, dev_loader, len(dev), device, amp))
        if score > best:
            best = score
            save_model(model, tokenizer, Path(args.checkpoint))
            print(f'Saved checkpoint: {args.checkpoint}')
    if not args.smoke:
        del optimizer, scheduler, model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        evaluate_checkpoint(args, device, 'val')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--checkpoint', default='checkpoints/ranker')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--fp32', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--predict', action='store_true')
    modes.add_argument('--eval', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.checkpoint = 'checkpoints/ranker_smoke'
    set_seed(42)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    print(f'Device: {device}')
    if args.predict or args.eval:
        evaluate_checkpoint(args, device, 'test' if args.predict else 'val')
    else:
        train_model(args, device)


if __name__ == '__main__':
    main()


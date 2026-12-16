import argparse
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

import qa


def gold_spans(text, target, offsets, roles, cls):
    if target == 'NONE':
        return ((cls, cls),)
    spans = []
    for i, (a, _) in enumerate(offsets):
        if roles[i] < 0 or not text.startswith(target, a):
            continue
        end = a + len(target)
        for j in range(i, min(i + qa.MAX_ANSWER, len(offsets))):
            if roles[j] != roles[i]:
                break
            if offsets[j][1] == end:
                spans.append((i, j))
    return tuple(dict.fromkeys(spans)) or ((cls, cls),)


def expand_gold(df, features, contexts):
    targets = df['target'].tolist()
    expanded = []
    multi_rows = set()
    multi_windows = 0
    for f in features:
        _, row, offsets, roles, cls, first = f
        spans = gold_spans(contexts[row], targets[row], offsets, roles, cls)
        if first not in spans or ((first == (cls, cls)) != (spans == ((cls, cls),))):
            raise ValueError(f'Gold span mismatch at row {row}')
        if len(spans) > 1:
            multi_rows.add(row)
            multi_windows += 1
        expanded.append((*f[:-1], spans))
    print(f'Multi-gold windows: {multi_windows}/{len(features)}; dialogs: {len(multi_rows)}')
    return expanded


def positive(f):
    return f[-1] != ((f[-2], f[-2]),)


def pack_gold(batch, device):
    width = max(len(f[-1]) for f in batch)
    start = torch.zeros((len(batch), width), dtype=torch.long, device=device)
    end = torch.zeros_like(start)
    mask = torch.zeros_like(start, dtype=torch.bool)
    for i, f in enumerate(batch):
        pairs = torch.tensor(f[-1], dtype=torch.long, device=device)
        start[i, :len(pairs)] = pairs[:, 0]
        end[i, :len(pairs)] = pairs[:, 1]
        mask[i, :len(pairs)] = True
    return start, end, mask


def make_weights(df, features, power):
    verticals = df['vertical'].tolist()
    groups = [(verticals[f[1]], positive(f)) for f in features]
    counts = Counter(groups)
    n = len(groups)
    if not n:
        raise ValueError('No training windows')
    raw = {g: (n / (len(counts) * c)) ** power for g, c in counts.items()}
    mean = sum(counts[g] * w for g, w in raw.items()) / n
    weights = {g: w / mean for g, w in raw.items()}
    print('Training window weights:')
    for v in qa.VERTICALS:
        for is_positive in (False, True):
            g = (v, is_positive)
            if g in counts:
                print(f'{v:10s} {"SPAN" if is_positive else "NONE":4s} n={counts[g]:5d} weight={weights[g]:.4f}')
    return weights


def constrained_loss(start_logits, end_logits, start, end, gold_mask, weights, roles, cls):
    start_logits = start_logits.float()
    end_logits = end_logits.float()
    length = start_logits.size(1)
    positions = torch.arange(length, device=start_logits.device)
    ends = positions[:, None] + torch.arange(qa.MAX_ANSWER, device=positions.device)[None, :]
    safe = ends.clamp(max=length - 1)
    valid = (ends < length)[None] & (roles[:, :, None] >= 0) & (roles[:, :, None] == roles[:, safe])
    scores = start_logits[:, :, None] + end_logits[:, safe]
    scores = scores.masked_fill(~valid, -torch.inf)
    row = torch.arange(start_logits.size(0), device=positions.device)
    null = start_logits[row, cls] + end_logits[row, cls]
    log_z = torch.logsumexp(torch.cat((null[:, None], scores.flatten(1)), dim=1), dim=1)
    gold_scores = start_logits.gather(1, start) + end_logits.gather(1, end)
    log_gold = torch.logsumexp(gold_scores.masked_fill(~gold_mask, -torch.inf), dim=1)
    return ((log_z - log_gold) * weights).mean()


def train_model(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    train, dev = qa.split_train(qa.load_data('train'))
    if args.smoke:
        train = train.sample(n=min(128, len(train)), random_state=42).reset_index(drop=True)
        dev = dev.sample(n=min(64, len(dev)), random_state=42).reset_index(drop=True)
    print(f'Internal train: {len(train)}, internal val: {len(dev)}')
    train_features, train_contexts = qa.make_features(train, tokenizer, training=True)
    train_features = expand_gold(train, train_features, train_contexts)
    dev_features, dev_contexts = qa.make_features(dev, tokenizer)
    weights = make_weights(train, train_features, args.weight_power)
    verticals = train['vertical'].tolist()
    train_loader = qa.make_loader(train_features, tokenizer, args.batch_size, shuffle=True)
    dev_loader = qa.make_loader(dev_features, tokenizer, args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epochs = 1 if args.smoke else args.epochs
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    bf16 = args.precision == 'bf16' or (args.precision == 'auto' and device.type == 'cuda' and torch.cuda.is_bf16_supported())
    if bf16 and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 requires a supported CUDA GPU; use --precision fp32')
    print(f'Precision: {"BF16 autocast" if bf16 else "FP32"}; evaluation: FP32; steps per epoch: {len(train_loader)}')
    best = -1.0
    for epoch in range(epochs):
        model.train()
        losses = []
        bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for inputs, batch in bar:
            inputs = inputs.to(device)
            start, end, gold_mask = pack_gold(batch, device)
            w = torch.tensor([weights[(verticals[f[1]], positive(f))] for f in batch], device=device, dtype=torch.float32)
            roles = torch.tensor([f[3] + [-1] * (inputs["input_ids"].size(1) - len(f[3])) for f in batch], device=device)
            cls = torch.tensor([f[4] for f in batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
                out = model(**inputs)
                loss = constrained_loss(out.start_logits, out.end_logits, start, end, gold_mask, w, roles, cls)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            bar.set_postfix(loss=f'{np.mean(losses[-50:]):.4f}')
        print(f'Epoch {epoch+1} loss: {np.mean(losses):.4f}')
        score = qa.evaluate(dev, qa.predict(model, dev_loader, dev_contexts, device))
        if score > best:
            best = score
            model.save_pretrained(args.checkpoint)
            tokenizer.save_pretrained(args.checkpoint)
            settings = dict(epoch=epoch+1, internal_macro_f1=score, model=args.model, seed=args.seed,
                            loss='multi_span', weight_power=args.weight_power, precision='bf16' if bf16 else 'fp32',
                            batch_size=args.batch_size, lr=args.lr, epochs=epochs,
                            weights={f'{v}_{int(p)}': w for (v, p), w in weights.items()})
            (Path(args.checkpoint) / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
            print(f'Saved checkpoint: {args.checkpoint}')
    if not args.smoke:
        del out, loss, optimizer, scheduler, model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        qa.evaluate_checkpoint(args, device, 'val', f'predictions/val/{args.run_name}_val_predictions.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=qa.MODEL)
    parser.add_argument('--run-name', default='qa_multispan')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight-power', type=float, default=0.0)
    parser.add_argument('--precision', choices=['auto', 'fp32', 'bf16'], default='auto')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--eval', action='store_true')
    mode.add_argument('--predict', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.weight_power <= 1:
        parser.error('--weight-power must be between 0 and 1')
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('Invalid training hyperparameters')
    if not args.run_name or not all(c.isascii() and (c.isalnum() or c in '-_') for c in args.run_name):
        parser.error('Invalid run name')
    if args.run_name in ('qa', 'qa_smoke', 'qa_calibrated'):
        parser.error('Use a new run name to protect the original QA files')
    if args.smoke:
        args.run_name += '_smoke'
    args.checkpoint = str(Path('checkpoints') / args.run_name)
    args.calibrated = None
    if not all((qa.PATH / f'{name}.csv').exists() for name in ('train', 'val', 'test')):
        raise SystemExit('Missing prepared CSV files')
    if args.eval or args.predict:
        if not (Path(args.checkpoint) / 'config.json').is_file():
            raise SystemExit(f'Checkpoint not found: {args.checkpoint}')
    elif Path(args.checkpoint).exists():
        raise SystemExit(f'Checkpoint directory already exists: {args.checkpoint}; use a new --run-name')
    set_seed(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    print(f'Device: {device}; run: {args.run_name}; loss: multi_span; weight power: {args.weight_power}')
    if args.eval:
        qa.evaluate_checkpoint(args, device, 'val', f'predictions/val/{args.run_name}_val_predictions.csv')
    elif args.predict:
        qa.evaluate_checkpoint(args, device, 'test', f'predictions/test/{args.run_name}_answer.csv')
    else:
        train_model(args, device)


if __name__ == '__main__':
    main()


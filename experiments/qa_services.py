import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

import qa
from qa_v3 import constrained_loss


def services(df):
    return df.loc[df.vertical.eq('Services')].reset_index(drop=True)


def service_score(df, pred):
    gold = df.target
    p = int(pred.ne('NONE').sum())
    t = int(gold.ne('NONE').sum())
    c = int((pred.eq(gold) & gold.ne('NONE')).sum())
    score = 2*c/(p+t) if p+t else 0.0
    print(f'Services P={p} T={t} C={c} F1={score:.4f}')
    return score


def train(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.base).to(device)
    train, dev = map(services, qa.split_train(qa.load_data('train')))
    if args.smoke:
        train = train.sample(n=min(128, len(train)), random_state=42).reset_index(drop=True)
        dev = dev.sample(n=min(64, len(dev)), random_state=42).reset_index(drop=True)
    print(f'Services internal train: {len(train)}, val: {len(dev)}')
    features, _ = qa.make_features(train, tokenizer, training=True)
    dev_features, contexts = qa.make_features(dev, tokenizer)
    loader = qa.make_loader(features, tokenizer, args.batch_size, shuffle=True)
    dev_loader = qa.make_loader(dev_features, tokenizer, args.batch_size)
    print('Base checkpoint, internal validation:')
    best = service_score(dev, qa.predict(model, dev_loader, contexts, device))
    model.save_pretrained(args.checkpoint)
    tokenizer.save_pretrained(args.checkpoint)
    def save_settings(epoch, score):
        (args.checkpoint / 'settings.json').write_text(json.dumps(dict(base=str(args.base), epoch=epoch, internal_services_f1=score, lr=args.lr, positive_weight=args.positive_weight, seed=args.seed, batch_size=args.batch_size, epochs=epochs, smoke=args.smoke), indent=2), encoding='utf-8')
    epochs = 1 if args.smoke else args.epochs
    save_settings(0, best)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps*0.1), steps)
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    weights = np.array([args.positive_weight if f[-1] != (f[-2], f[-2]) else 1.0 for f in features])
    norm = float(weights.mean())
    print(f'Precision: {"BF16 autocast" if bf16 else "FP32"}; steps per epoch: {len(loader)}; positive multiplier: {args.positive_weight}')
    for epoch in range(epochs):
        model.train()
        losses = []
        for inputs, batch in tqdm(loader, desc=f'Epoch {epoch+1}/{epochs}'):
            inputs = inputs.to(device)
            start = torch.tensor([f[-1][0] for f in batch], device=device)
            end = torch.tensor([f[-1][1] for f in batch], device=device)
            cls = torch.tensor([f[4] for f in batch], device=device)
            roles = torch.tensor([f[3]+[-1]*(inputs['input_ids'].size(1)-len(f[3])) for f in batch], device=device)
            w = torch.tensor([(args.positive_weight if f[-1] != (f[-2], f[-2]) else 1.0)/norm for f in batch], device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else nullcontext():
                out = model(**inputs)
                loss = constrained_loss(out.start_logits, out.end_logits, start, end, w, roles, cls)
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        print(f'Epoch {epoch+1} loss: {np.mean(losses):.4f}')
        score = service_score(dev, qa.predict(model, dev_loader, contexts, device))
        if score > best:
            best = score
            model.save_pretrained(args.checkpoint)
            save_settings(epoch+1, score)
            print(f'Saved checkpoint: {args.checkpoint}')
    print(f'Best internal Services F1: {best:.4f}')


def infer(checkpoint, df, args, device):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(checkpoint).to(device)
    features, contexts = qa.make_features(df, tokenizer)
    return qa.predict(model, qa.make_loader(features, tokenizer, args.batch_size), contexts, device)


def route(args, device, split):
    df = qa.load_data(split)
    mask = df.vertical.eq('Services')
    base_pred = infer(args.base, df, args, device)
    specialist = infer(args.checkpoint, services(df), args, device)
    pred = base_pred.copy()
    pred.loc[mask] = specialist.to_numpy()
    if split == 'val':
        print('Base QA:')
        qa.evaluate(df, base_pred)
        print('Routed QA:')
        qa.evaluate(df, pred)
    suffix = 'val_predictions' if split == 'val' else 'answer'
    folder = 'val' if split == 'val' else 'test'
    path = f'predictions/{folder}/{args.run_name}_{suffix}.csv'
    qa.save_predictions(df, pred, path)
    print(f'Saved {path}: {len(pred)} rows')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='checkpoints/qa_constrained_unweighted', type=Path)
    p.add_argument('--run-name', default='qa_services')
    p.add_argument('--batch-size', default=16, type=int)
    p.add_argument('--epochs', default=2, type=int)
    p.add_argument('--lr', default=5e-6, type=float)
    p.add_argument('--positive-weight', default=1.0, type=float)
    p.add_argument('--seed', default=42, type=int)
    p.add_argument('--device', choices=['auto','cuda','cpu'], default='auto')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--eval', action='store_true')
    mode.add_argument('--predict', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.positive_weight <= 0:
        p.error('Invalid hyperparameters')
    if not args.run_name or not all(c.isascii() and (c.isalnum() or c in '-_') for c in args.run_name):
        p.error('Invalid run name')
    if args.smoke:
        args.run_name += '_smoke'
    args.checkpoint = Path('checkpoints') / args.run_name
    if not (args.base / 'config.json').is_file():
        p.error(f'Missing base checkpoint: {args.base}')
    if args.eval or args.predict:
        if not (args.checkpoint / 'config.json').is_file():
            p.error(f'Missing specialist checkpoint: {args.checkpoint}')
    elif args.checkpoint.exists():
        p.error(f'Checkpoint already exists: {args.checkpoint}')
    set_seed(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if args.eval or args.predict:
        route(args, device, 'test' if args.predict else 'val')
    else:
        train(args, device)
        if not args.smoke:
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            route(args, device, 'val')


if __name__ == '__main__':
    main()


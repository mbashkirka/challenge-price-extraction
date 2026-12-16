import argparse
import gc
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

import qa
from qa_v3 import constrained_loss


def make_splits(df):
    groups = df['payload'].map(lambda x: json.dumps(json.loads(x), sort_keys=True))
    labels = df['vertical'] + '_' + df['target'].ne('NONE').astype(str)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(df, labels, groups))
    assert np.array_equal(np.sort(np.concatenate([v for _, v in splits])), np.arange(len(df)))
    for t, v in splits:
        assert not set(groups.iloc[t]) & set(groups.iloc[v])
    return splits


def checkpoint(args, fold=None):
    name = args.run_name if fold is None else f'{args.run_name}_fold{fold + 1}'
    return Path('checkpoints') / name


def full_epoch(args):
    if args.save_epoch is not None:
        return args.save_epoch
    source = Path('checkpoints/qa_constrained_unweighted/settings.json')
    if source.is_file():
        settings = json.loads(source.read_text(encoding='utf-8'))
        if settings.get('epochs') == args.epochs:
            epoch = settings.get('epoch')
            if isinstance(epoch, int) and 1 <= epoch <= args.epochs:
                return epoch
    return args.epochs


def release(device):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def fit(args, device, train, dev, fold=None):
    path = checkpoint(args, fold)
    seed = args.seed if fold is None else args.seed + fold
    save_epoch = full_epoch(args) if dev is None else None
    settings = dict(mode=args.mode, fold=fold, model=args.model, seed=seed, epochs=args.epochs,
                    batch_size=args.batch_size, lr=args.lr, precision=args.precision,
                    train_size=len(train), save_epoch=save_epoch, weight_power=0.0,
                    loss='constrained_span')
    done = path / 'cv_settings.json'
    if path.exists():
        if done.is_file() and all(json.loads(done.read_text(encoding='utf-8')).get(k) == v for k, v in settings.items()):
            print(f'Already trained: {path}')
            return
        raise SystemExit(f'Checkpoint already exists or is incomplete: {path}. Rename it or use another --run-name.')
    set_seed(seed)
    print(f'\n{path}; train={len(train)}, internal val={0 if dev is None else len(dev)}; seed={seed}')
    if save_epoch is not None:
        print(f'Fixed full-train epoch: {save_epoch}; planned schedule: {args.epochs} epochs')
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device)
    features, _ = qa.make_features(train, tokenizer, training=True)
    loader = qa.make_loader(features, tokenizer, args.batch_size, shuffle=True)
    if dev is not None:
        dev_features, contexts = qa.make_features(dev, tokenizer)
        dev_loader = qa.make_loader(dev_features, tokenizer, args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    bf16 = args.precision != 'fp32' and device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if args.precision == 'bf16' and not bf16:
        raise ValueError('BF16 requires a supported CUDA GPU')
    print(f'Precision: {"BF16 autocast" if bf16 else "FP32"}; steps per epoch: {len(loader)}')
    best, best_epoch = -1.0, 0
    for epoch in range(1, (save_epoch or args.epochs) + 1):
        model.train()
        losses = []
        bar = tqdm(loader, desc=f'Epoch {epoch}/{save_epoch or args.epochs}')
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
        score = qa.evaluate(dev, qa.predict(model, dev_loader, contexts, device)) if dev is not None else None
        if (score is not None and score > best) or (dev is None and epoch == save_epoch):
            best, best_epoch = score, epoch
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            print(f'Saved checkpoint: {path}')
    settings.update(best_epoch=best_epoch, internal_macro_f1=best)
    done.write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print(f'Finished: {path}; epoch={best_epoch}')


def predict_checkpoint(path, frames, args, device):
    if not (path / 'cv_settings.json').is_file():
        raise SystemExit(f'Missing completed checkpoint: {path}')
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(path).to(device)
    result = []
    for df in frames:
        features, contexts = qa.make_features(df, tokenizer)
        loader = qa.make_loader(features, tokenizer, args.batch_size)
        result.append(qa.predict(model, loader, contexts, device).reset_index(drop=True))
    return result


def vote(predictions):
    return pd.Series([Counter(row).most_common(1)[0][0] for row in zip(*predictions)])


def save(df, predictions, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert len(predictions) == len(df) and predictions.notna().all()
    assert predictions.str.strip().ne('').all() and df['chat_id'].is_unique
    qa.save_predictions(df.reset_index(drop=True), predictions.reset_index(drop=True), path)
    print(f'Saved {path}: {len(df)} rows')


def evaluate_or_predict(args, device, train, splits, name):
    df = qa.load_data(name).reset_index(drop=True)
    if args.mode == 'full':
        pred, = predict_checkpoint(checkpoint(args), [df], args, device)
        release(device)
    else:
        predictions = []
        oof = pd.Series(index=train.index, dtype=object) if name == 'val' else None
        for fold, (_, dev_idx) in enumerate(splits if splits is not None else [(None, None)] * 5):
            frames = [df]
            if oof is not None:
                frames.append(train.iloc[dev_idx].reset_index(drop=True))
            result = predict_checkpoint(checkpoint(args, fold), frames, args, device)
            release(device)
            predictions.append(result[0])
            if oof is not None:
                oof.iloc[dev_idx] = result[1].to_numpy()
                print(f'Fold {fold + 1}, official val:')
                qa.evaluate(df, result[0])
        pred = vote(predictions)
        if oof is not None:
            assert oof.notna().all()
            print('\nOOF (checkpoint selection on each fold):')
            qa.evaluate(train, oof)
            save(train, oof, f'predictions/val/{args.run_name}_oof_predictions.csv')
    if name == 'val':
        print(f'\nOfficial val: {args.run_name}')
        qa.evaluate(df, pred)
    suffix = 'val_predictions' if name == 'val' else 'answer'
    save(df, pred, f'predictions/{name}/{args.run_name}_{suffix}.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['full', 'cv'], required=True)
    parser.add_argument('--model', default=qa.MODEL)
    parser.add_argument('--run-name')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--save-epoch', type=int)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', type=int, choices=range(1, 6))
    parser.add_argument('--precision', choices=['auto', 'bf16', 'fp32'], default='auto')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--eval', action='store_true')
    action.add_argument('--predict', action='store_true')
    args = parser.parse_args()
    args.run_name = args.run_name or f'qa_{args.mode}'
    if not args.run_name or not all(c.isascii() and (c.isalnum() or c in '-_') for c in args.run_name):
        parser.error('Invalid run name')
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('Invalid training hyperparameters')
    if args.fold and (args.mode != 'cv' or args.eval or args.predict):
        parser.error('--fold is only for CV training')
    if args.save_epoch is not None and (args.mode != 'full' or not 1 <= args.save_epoch <= args.epochs):
        parser.error('--save-epoch is only for full training and must be within --epochs')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    print(f'Device: {device}; run: {args.run_name}')
    if args.predict:
        evaluate_or_predict(args, device, None, None, 'test')
        return
    train = qa.load_data('train').reset_index(drop=True)
    splits = make_splits(train) if args.mode == 'cv' else None
    if not args.eval:
        if args.mode == 'full':
            fit(args, device, train, None)
            release(device)
        else:
            folds = [args.fold - 1] if args.fold else range(5)
            for fold in folds:
                train_idx, dev_idx = splits[fold]
                fit(args, device, train.iloc[train_idx].reset_index(drop=True),
                    train.iloc[dev_idx].reset_index(drop=True), fold)
                release(device)
            if args.fold:
                return
    evaluate_or_predict(args, device, train, splits, 'val')


if __name__ == '__main__':
    main()

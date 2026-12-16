import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

import qa
from qa_ensemble import evaluate, vote


BASE = 'qa_constrained_unweighted'
GROUPS = {
    'seed3': [BASE, 'qa_seed73', 'qa_seed123'],
    'diverse5': [BASE, 'qa_constrained', 'qa_hard', 'qa_multispan', 'qa_balanced_100'],
    'all7': [BASE, 'qa_seed73', 'qa_seed123', 'qa_constrained', 'qa_hard', 'qa_multispan', 'qa_balanced_100'],
}


def tokenizer_signature(tokenizer):
    config = json.loads(tokenizer.backend_tokenizer.to_str())
    config.pop('truncation', None)
    config.pop('padding', None)
    return config, tokenizer.model_input_names, tokenizer.padding_side, tokenizer.cls_token_id


@torch.inference_mode()
def collect_logits(model, loader, n, device, name):
    model.eval()
    result = np.zeros((n, 2, qa.MAX_LENGTH), dtype=np.float32)
    cursor = 0
    for inputs, batch in tqdm(loader, desc=name, leave=False):
        output = model(**inputs.to(device))
        values = torch.stack((output.start_logits, output.end_logits), dim=1).float().cpu().numpy()
        size, _, length = values.shape
        result[cursor:cursor + size, :, :length] = values
        cursor += size
    if cursor != n or not np.isfinite(result).all():
        raise ValueError(f'Invalid logits: {name}')
    return result


def decode(logits, features, contexts):
    best = [('NONE', -np.inf) for _ in contexts]
    for (start, end), (_, row, offsets, roles, cls, _) in zip(logits, features, strict=True):
        price, margin = qa.best_span(start, end, offsets, roles, cls, contexts[row])
        if margin > best[row][1]:
            best[row] = price, margin
    scores = pd.DataFrame(best, columns=['price', 'score'])
    return qa.apply_threshold(scores)


def mean_logits(arrays):
    result = np.zeros_like(arrays[0])
    for a in arrays:
        result += a
    result /= len(arrays)
    return result


def run(df, groups, device, batch_size, split, method=None):
    names = list(dict.fromkeys(name for group in groups.values() for name in group))
    paths = {name: Path('checkpoints') / name for name in names}
    tokenizer = AutoTokenizer.from_pretrained(paths[names[0]], use_fast=True)
    signature = tokenizer_signature(tokenizer)
    for name in names[1:]:
        other = AutoTokenizer.from_pretrained(paths[name], use_fast=True)
        if tokenizer_signature(other) != signature:
            raise ValueError(f'Incompatible tokenizer: {name}')
    if tokenizer.padding_side != 'right':
        raise ValueError('Expected right padding')
    features, contexts = qa.make_features(df, tokenizer)
    loader = qa.make_loader(features, tokenizer, batch_size)
    logits, predictions = {}, {}
    for name in names:
        print(f'Checkpoint: {name}')
        model = AutoModelForQuestionAnswering.from_pretrained(paths[name]).to(device)
        logits[name] = collect_logits(model, loader, len(features), device, name)
        predictions[name] = decode(logits[name], features, contexts)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    answers = dict(predictions)
    for group, members in groups.items():
        answers[f'vote_{group}'] = pd.DataFrame({name: predictions[name] for name in members}).apply(vote, axis=1)
        answers[f'logit_{group}'] = decode(mean_logits([logits[name] for name in members]), features, contexts)
    if split != 'test':
        scores = pd.DataFrame({name: evaluate(df, pred) for name, pred in answers.items()}).T
        print(f'\n{split} validation:')
        print(scores.to_string(float_format=lambda x: f'{x:.4f}'))
        if split == 'val':
            for name in names:
                path = Path('predictions/val') / f'{name}_val_predictions.csv'
                if path.exists():
                    previous = pd.read_csv(path, dtype=str, keep_default_na=False)
                    if not previous.chat_id.is_unique or set(previous.chat_id) != set(df.chat_id):
                        raise ValueError(f'Invalid existing predictions: {path}')
                    old = df.chat_id.map(previous.set_index('chat_id').target_price)
                    print(f'Reproduction {name}: {(old == predictions[name]).mean():.4f}')
        for name, pred in answers.items():
            if name in names:
                continue
            path = Path('predictions/val') / f'qa_{name}_{split}_predictions.csv'
            qa.save_predictions(df, pred, path)
            print(f'Saved {path}: {len(df)} rows')
    else:
        path = Path('predictions/test') / f'qa_{method}_answer.csv'
        qa.save_predictions(df, answers[method], path)
        print(f'Saved {path}: {len(df)} rows')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--split', choices=['both', 'internal', 'val'], default='both')
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--method', choices=[f'{kind}_{group}' for group in GROUPS for kind in ('vote', 'logit')])
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Invalid batch size')
    if args.predict and not args.method:
        parser.error('--predict requires --method')
    if args.method and not args.predict:
        parser.error('--method is only for --predict')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if args.predict:
        group = args.method.split('_', 1)[1]
        run(qa.load_data('test'), {group: GROUPS[group]}, device, args.batch_size, 'test', args.method)
        return
    if args.split in ('both', 'internal'):
        _, dev = qa.split_train(qa.load_data('train'))
        run(dev, GROUPS, device, args.batch_size, 'internal')
    if args.split in ('both', 'val'):
        run(qa.load_data('val'), GROUPS, device, args.batch_size, 'val')


if __name__ == '__main__':
    main()


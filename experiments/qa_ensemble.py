import argparse
from collections import Counter
from pathlib import Path

import pandas as pd


VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']
BASE = 'qa_constrained_unweighted'
MODELS = [BASE, 'qa_constrained', 'qa_hard', 'qa_multispan', 'qa_balanced_100']
METHODS = {'single': [BASE], 'vote3': MODELS[:3], 'vote5': MODELS}


def load_data(split):
    df = pd.read_csv(Path('data/prepared') / f'{split}.csv', dtype=str, keep_default_na=False)
    if df.chat_id.eq('').any() or not df.chat_id.is_unique:
        raise ValueError(f'Invalid chat_id in {split}')
    if set(df.vertical) != set(VERTICALS):
        raise ValueError(f'Unexpected verticals in {split}')
    return df


def load_predictions(df, split, models):
    result = pd.DataFrame(index=df.index)
    suffix = '_val_predictions.csv' if split == 'val' else '_answer.csv'
    for name in models:
        path = Path('predictions') / split / (name + suffix)
        pred = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        if list(pred.columns) != ['chat_id', 'target_price']:
            raise ValueError(f'Invalid columns: {path}')
        if not pred.chat_id.is_unique or set(pred.chat_id) != set(df.chat_id):
            raise ValueError(f'chat_id mismatch: {path}')
        if pred.target_price.str.strip().eq('').any():
            raise ValueError(f'Empty prediction: {path}')
        result[name] = df.chat_id.map(pred.set_index('chat_id').target_price)
    return result


def vote(values):
    counts = Counter(values)
    return max(counts, key=counts.get)


def combine(pred, method):
    return pred[METHODS[method]].apply(vote, axis=1)


def evaluate(df, answer):
    scores = {}
    for v in VERTICALS:
        mask = df.vertical.eq(v)
        gold, pred = df.loc[mask, 'target'], answer.loc[mask]
        p, t = pred.ne('NONE').sum(), gold.ne('NONE').sum()
        c = (pred.eq(gold) & gold.ne('NONE')).sum()
        scores[v] = 2 * c / (p + t) if p + t else 0.0
    scores['Macro-F1'] = sum(scores.values()) / len(VERTICALS)
    return scores


def save(df, answer, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'chat_id': df.chat_id, 'target_price': answer}).to_csv(path, index=False)
    print(f'Saved {path}: {len(df)} rows')


def analyze(df, pred):
    answers = {name: pred[name] for name in MODELS}
    answers.update({name: combine(pred, name) for name in ('vote3', 'vote5')})
    scores = pd.DataFrame({name: evaluate(df, ans) for name, ans in answers.items()}).T
    print('Official validation (exploratory):')
    print(scores.round(4).to_string())
    print('\nPairwise exact agreement including NONE:')
    print(pd.DataFrame({a: {b: pred[a].eq(pred[b]).mean() for b in MODELS} for a in MODELS}).round(4).to_string())
    base_ok = pred[BASE].eq(df.target)
    rows = []
    for name, ans in answers.items():
        if name == BASE:
            continue
        ok = ans.eq(df.target)
        for v in VERTICALS:
            mask = df.vertical.eq(v)
            rows.append(dict(model=name, vertical=v, fix=(mask & ~base_ok & ok).sum(),
                             break_base=(mask & base_ok & ~ok).sum()))
    print('\nFixes / breaks against constrained unweighted:')
    print(pd.DataFrame(rows).to_string(index=False))
    covered = pred.eq(df.target, axis=0).any(axis=1)
    oracle = df.target.where(covered, 'NONE')
    print('\nGold-aware oracle (NONE always available):')
    print(pd.Series(evaluate(df, oracle)).round(4).to_string())
    print('\nServices gold-positive coverage:')
    mask = df.vertical.eq('Services') & df.target.ne('NONE')
    print(f'Base: {(mask & base_ok).sum()}/{mask.sum()}; all QA: {(mask & covered).sum()}/{mask.sum()}')
    for method in ('vote3', 'vote5'):
        save(df, answers[method], Path('predictions/val') / f'qa_{method}_val_predictions.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--method', choices=METHODS, default='vote3')
    args = parser.parse_args()
    split = 'test' if args.predict else 'val'
    df = load_data(split)
    pred = load_predictions(df, split, METHODS[args.method] if args.predict else MODELS)
    if args.predict:
        save(df, combine(pred, args.method), Path('predictions/test') / f'qa_{args.method}_answer.csv')
    else:
        analyze(df, pred)


if __name__ == '__main__':
    main()


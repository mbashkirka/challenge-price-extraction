import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']
VAL_FILES = {
    'catboost': 'predictions/val/catboost_val_predictions.csv',
    'qa': 'predictions/val/qa_val_predictions.csv',
    'ranker': 'predictions/val/ranker_val_predictions.csv',
    'sft': 'predictions/val/sft_val_predictions.csv',
}
TEST_FILES = {
    'catboost': 'predictions/test/catboost_answer.csv',
    'qa': 'predictions/test/qa_answer.csv',
    'ranker': 'predictions/test/ranker_answer.csv',
    'sft': 'predictions/test/sft_answer.csv',
}
METHODS = {
    'catboost': ['catboost'],
    'qa': ['qa'],
    'ranker': ['ranker'],
    'sft': ['sft'],
    'vote3': ['qa', 'sft', 'ranker'],
    'vote4': ['qa', 'sft', 'ranker', 'catboost'],
    'weighted': ['qa', 'sft', 'ranker', 'catboost'],
    'routing': ['qa', 'sft'],
}


def load_data(name):
    df = pd.read_csv(Path('data/prepared') / f'{name}.csv', dtype=str, keep_default_na=False)
    if df['chat_id'].duplicated().any() or df['chat_id'].eq('').any():
        raise ValueError(f'Invalid chat_id in {name}')
    return df


def load_predictions(df, files, models):
    result = pd.DataFrame(index=df.index)
    for model in models:
        path = files[model]
        pred = pd.read_csv(path, dtype=str, keep_default_na=False)
        if set(pred.columns) != {'chat_id', 'target_price'}:
            raise ValueError(f'Invalid columns in {path}')
        if pred['chat_id'].duplicated().any() or set(pred['chat_id']) != set(df['chat_id']):
            raise ValueError(f'chat_id mismatch in {path}')
        if pred['target_price'].str.strip().eq('').any():
            raise ValueError(f'Empty prediction in {path}')
        result[model] = df['chat_id'].map(pred.set_index('chat_id')['target_price'])
    return result


def evaluate(df, pred):
    scores = {}
    for vertical in VERTICALS:
        mask = df['vertical'].eq(vertical)
        gold = df.loc[mask, 'target']
        answer = pred.loc[mask]
        p = answer.ne('NONE').sum()
        t = gold.ne('NONE').sum()
        c = (answer.eq(gold) & gold.ne('NONE')).sum()
        scores[vertical] = 2 * c / (p + t) if p + t else 0.0
    scores['Macro-F1'] = np.mean(list(scores.values()))
    return scores


def vote(pred, weights):
    counts = Counter()
    for value, weight in zip(pred, weights):
        counts[value] += weight
    return max(counts, key=counts.get)


def combine(df, pred, method):
    if method in VAL_FILES:
        return pred[method].copy()
    if method == 'routing':
        return pred['qa'].where(df['vertical'].ne('Goods'), pred['sft'])
    models = METHODS[method]
    weights = [2, 2, 1, 1] if method == 'weighted' else [1] * len(models)
    return pred[models].apply(lambda row: vote(row, weights), axis=1)


def analyze(df, pred):
    answers = {method: combine(df, pred, method) for method in METHODS}
    scores = pd.DataFrame({name: evaluate(df, value) for name, value in answers.items()}).T
    print('\nOfficial validation:')
    print(scores.round(4).to_string())

    gold = df['target']
    print('\nPairwise agreement:')
    print(pd.DataFrame({a: {b: pred[a].eq(pred[b]).mean() for b in pred} for a in pred}).round(4).to_string())

    print('\nComparison with QA (all dialogs, exact match including NONE):')
    qa_ok = pred['qa'].eq(gold)
    rows = []
    for name in ['catboost', 'ranker', 'sft']:
        ok = pred[name].eq(gold)
        for vertical in VERTICALS:
            mask = df['vertical'].eq(vertical)
            rows.append({'model': name, 'vertical': vertical,
                         'fix_qa': (mask & ~qa_ok & ok).sum(),
                         'break_qa': (mask & qa_ok & ~ok).sum(),
                         'both_wrong': (mask & ~qa_ok & ~ok).sum()})
    print(pd.DataFrame(rows).to_string(index=False))

    covered = pred.eq(gold, axis=0).any(axis=1)
    oracle = gold.where(covered, 'NONE')
    print('\nOracle (gold-aware upper bound, NONE always available):')
    print(pd.Series(evaluate(df, oracle)).round(4).to_string())

    print('\n3-fold strategy selection on official validation (exploratory):')
    labels = df['vertical'] + '_' + gold.ne('NONE').astype(str)
    groups = df['payload'].map(lambda x: json.dumps(json.loads(x), sort_keys=True))
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    oof = pd.Series(index=df.index, dtype=object)
    for fold, (train_idx, hold_idx) in enumerate(cv.split(df, labels, groups), 1):
        train = df.iloc[train_idx]
        hold = df.iloc[hold_idx]
        best = max(['qa'] + [m for m in METHODS if m != 'qa'],
                   key=lambda m: evaluate(train, answers[m].loc[train.index])['Macro-F1'])
        oof.loc[hold.index] = answers[best].loc[hold.index]
        score = evaluate(hold, oof.loc[hold.index])['Macro-F1']
        base = evaluate(hold, pred.loc[hold.index, 'qa'])['Macro-F1']
        print(f'Fold {fold}: {best}, F1={score:.4f}, QA={base:.4f}')
    print('OOF selected strategy:', pd.Series(evaluate(df, oof)).round(4).to_dict())
    print('Best on full val:', scores['Macro-F1'].idxmax())


def main():
    Path('predictions/test').mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--output', default='predictions/test/ensemble_answer.csv')
    args = parser.parse_args()
    if args.predict:
        if not args.method:
            parser.error('--predict requires --method')
        df = load_data('test')
        pred = load_predictions(df, TEST_FILES, METHODS[args.method])
        answer = combine(df, pred, args.method)
        pd.DataFrame({'chat_id': df['chat_id'], 'target_price': answer}).to_csv(args.output, index=False)
        print(f'Saved {args.output}: {len(df)} rows, method={args.method}')
    else:
        df = load_data('val')
        pred = load_predictions(df, VAL_FILES, VAL_FILES)
        analyze(df, pred)


if __name__ == '__main__':
    main()


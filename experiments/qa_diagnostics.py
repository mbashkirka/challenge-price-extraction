import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

import qa


def counts(gold, pred):
    p = int(pred.ne('NONE').sum())
    t = int(gold.ne('NONE').sum())
    c = int((pred.eq(gold) & gold.ne('NONE')).sum())
    return p, t, c, 2 * c / (p + t) if p + t else 0.0


def errors(gold, pred):
    g, p = gold.ne('NONE'), pred.ne('NONE')
    return pd.Series(np.select(
        [gold.eq(pred), g & ~p, ~g & p, g & p],
        ['correct', 'missed_price', 'false_price', 'wrong_span'],
        default='unknown'), index=gold.index)


def table(df, scores, thresholds):
    mask = df.vertical.eq('Services')
    gold = df.loc[mask, 'target']
    local = scores.loc[mask]
    rows = []
    for threshold in thresholds:
        pred = qa.apply_threshold(local, threshold)
        p, t, c, f1 = counts(gold, pred)
        e = errors(gold, pred).value_counts()
        rows.append(dict(threshold=threshold, P=p, T=t, C=c, F1=f1,
                         missed=int(e.get('missed_price', 0)),
                         false=int(e.get('false_price', 0)),
                         wrong_span=int(e.get('wrong_span', 0))))
    return pd.DataFrame(rows)


def select_threshold(results):
    baseline = float(results.loc[results.threshold.eq(0), 'F1'].iloc[0])
    best = results.assign(distance=results.threshold.abs()).sort_values(
        ['F1', 'distance', 'threshold'], ascending=[False, True, True]).iloc[0]
    return float(best.threshold) if best.F1 - baseline >= 0.02 else 0.0


def report(df, scores, name, threshold, output):
    base = qa.apply_threshold(scores)
    mask = df.vertical.eq('Services')
    gold = df.loc[mask, 'target']
    candidates = scores.loc[mask, 'price']
    pred = base.copy()
    pred.loc[mask] = qa.apply_threshold(scores.loc[mask], threshold)
    print(f'\n{name}: Services baseline errors')
    print(errors(gold, base.loc[mask]).value_counts().to_string())
    positives = gold.ne('NONE')
    reachable = int((positives & candidates.eq(gold)).sum())
    t = int(positives.sum())
    print(f'Correct top-1 candidate before threshold: {reachable}/{t}')
    print(f'Top-1 candidate oracle F1: {2*reachable/(t+reachable) if t+reachable else 0:.4f}')
    print(f'\n{name}: threshold 0')
    qa.evaluate(df, base)
    print(f'\n{name}: Services threshold {threshold:+.2f}; others 0')
    qa.evaluate(df, pred)
    details = df.loc[mask, ['chat_id', 'target', 'payload']].copy()
    details['candidate'] = candidates
    details['margin'] = scores.loc[mask, 'score']
    details['prediction'] = base.loc[mask]
    details['error'] = errors(gold, base.loc[mask])
    details['calibrated'] = pred.loc[mask]
    details['calibrated_error'] = errors(gold, pred.loc[mask])
    details.to_csv(output / f'{name}_services_details.csv', index=False)
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/qa_constrained_unweighted')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    device = torch.device(args.device)
    output = Path('predictions/val')
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.checkpoint).to(device)
    _, dev = qa.split_train(qa.load_data('train'))
    def infer(df):
        features, contexts = qa.make_features(df, tokenizer)
        return qa.predict_scores(model, qa.make_loader(features, tokenizer, args.batch_size), contexts, device)
    scores = infer(dev)
    results = table(dev, scores, np.arange(-3, 3.01, 0.5))
    print('\nInternal Services threshold search:')
    print(results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    threshold = select_threshold(results)
    print(f'Selected Services threshold: {threshold:+.2f} (minimum internal gain 0.02)')
    results.to_csv(output / 'internal_services_thresholds.csv', index=False)
    report(dev, scores, 'internal', threshold, output)
    val = qa.load_data('val')
    scores = infer(val)
    pred = report(val, scores, 'official', threshold, output)
    path = output / 'qa_services_calibrated_val_predictions.csv'
    qa.save_predictions(val, pred, path)
    print(f'Saved {path}')


if __name__ == '__main__':
    main()


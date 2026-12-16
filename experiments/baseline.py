import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


NUMBER = re.compile(r'\d+(?:(?:[.,]\d+)|(?:[ \u00a0\u202f]\d{3}(?!\d)))*')
UNIT = re.compile(r'[ \t\u00a0\u202f]*(?:миллиард\w*|миллион\w*|млрд|млн|лям\w*|лимон\w*|тысяч\w*|тыс\.?|т\.?[ \t]*р\.?|тр|рубл\w*|руб\.?|доллар\w*|евро|[кkтtрpмm]|[₽$€])(?=$|[^а-яёa-z])', re.I)
EXTRA = re.compile(r'[ \t]*(?:нал(?:ичными)?|/\s*месяц|/\s*час)', re.I)
WORD_PRICE = re.compile(r'\b(?:пол\s*цены|полмиллиона|полтинник\w*|сотк\w*|косар\w*|десятк\w*|пятёрк\w*|пятерк\w*|единичк\w*|двестиписят|мил?ль?ион\w*|лям\w*|лимон\w*|тысяч\w*|тыщ\w*|тыс|полтора|пару|один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|\w+надцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|трёхсот|рубл\w*|доллар\w*|млн|т)\b', re.I)
MASK = re.compile(r'<[^>\n]*>')
TOKEN = re.compile(r'[а-яёa-z]+|\d+|[^\w\s]', re.I)
CUES = [r'забер|возьм|купл|покуп', r'отда[дт]|продад|продашь|прода[её]те',
        r'торг|уступ|скид', r'бюджет|максимум|предел|потолок|в кармане',
        r'готов|могу|предлож|соглас|устро', r'дорог|не хват|не потян',
        r'достав|пересыл|почт', r'обмен|доплат', r'руб|₽|тысяч|млн',
        r'кг|\bсм\b|\bмм\b|квадрат|метр|м²|м2', r'год|месяц|недел|час|минут',
        r'магазин|другие|новый стоит|на авито', r'\bне\b|\bнет\b',
        r'\bза\b|\bдо\b', r'\?']
CUES = [re.compile(x, re.I) for x in CUES]


def candidates(text):
    masked = [(m.start(), m.end()) for m in MASK.finditer(text)]
    spans = set()
    for m in NUMBER.finditer(text):
        start, end = m.span()
        spans.add((start, end))
        for _ in range(2):
            suffix = UNIT.match(text, end)
            if not suffix:
                break
            end = suffix.end()
            spans.add((start, end))
            if text[end - 1] == '.':
                spans.add((start, end - 1))
            elif text[end:end + 1] == '.':
                spans.add((start, end + 1))
        extra = EXTRA.match(text, end)
        if extra:
            spans.add((start, extra.end()))
        if text[end:end + 1] == '.':
            spans.add((start, end + 1))
    words = list(WORD_PRICE.finditer(text))
    for i, word in enumerate(words):
        start, end = word.span()
        spans.add((start, end))
        for nxt in words[i + 1:i + 5]:
            if not text[end:nxt.start()].isspace():
                break
            end = nxt.end()
            spans.add((start, end))
    return sorted((a, b) for a, b in spans
                  if not any(a < y and b > x for x, y in masked))


def number_value(price):
    match = NUMBER.search(price)
    if not match:
        return -1.0
    raw = re.sub(r'\s', '', match.group())
    parts = re.split(r'[.,]', raw)
    if len(parts) > 1 and all(len(x) == 3 for x in parts[1:]):
        raw = ''.join(parts)
    else:
        raw = raw.replace(',', '.')
    try:
        value = float(raw)
    except ValueError:
        return -1.0
    suffix = price[match.end():].strip().lower()
    if re.match(r'млрд|миллиард', suffix):
        value *= 1e9
    elif re.match(r'млн|миллион|лям|лимон|м\b', suffix):
        value *= 1e6
    elif re.match(r'тыс|т|к|k|t', suffix):
        value *= 1e3
    return math.log1p(value) if math.isfinite(value) else -1.0


def make_features(df):
    rows = []
    for idx, row in enumerate(df.itertuples(index=False)):
        chat = json.loads(row.payload)
        texts = [m['text'] for m in chat]
        buyer = [(i, text, a, b) for i, (m, text) in enumerate(zip(chat, texts))
                 if not m['side'] for a, b in candidates(text)]
        buyer_text = '\n'.join(text for m, text in zip(chat, texts) if not m['side'])
        values = [number_value(text[a:b]) for i, text, a, b in buyer]
        base = {'vertical': row.vertical, 'messages': len(chat),
                'buyer_messages': sum(not m['side'] for m in chat),
                'buyer_chars': len(buyer_text), 'n_candidates': len(buyer),
                'max_value': max(values, default=-1.0)}
        base.update({f'dialog_{j}': int(bool(c.search(buyer_text))) for j, c in enumerate(CUES)})
        for i, text, a, b in buyer + [(-1, '', 0, 0)]:
            price = text[a:b] if i >= 0 else 'NONE'
            left, right = text[:a].lower(), text[b:].lower()
            lt, rt = TOKEN.findall(left), TOKEN.findall(right)
            prev = texts[i - 1] if i > 0 else ''
            nxt = texts[i + 1] if 0 <= i < len(chat) - 1 else ''
            value = number_value(price)
            feat = dict(base, row=idx, price=price, none=int(i < 0),
                        message=i, position=i / max(1, len(chat) - 1),
                        start=a, remaining=len(text)-b, msg_len=len(text),
                        span_len=b-a, digits=sum(c.isdigit() for c in price) if i >= 0 else 0,
                        value=value, value_gap=base['max_value']-value,
                        before=' '.join(lt[-2:]), after=' '.join(rt[:2]),
                        prev_word=lt[-1] if lt else '', next_word=rt[0] if rt else '',
                        shape=re.sub(r'\d+', 'D', price.lower()),
                        price_lower=price.lower(), occurrences=sum(t.count(price) for t in texts) if i >= 0 else 0)
            for prefix, context in [('msg', text), ('left', left[-40:]), ('right', right[:40]),
                                    ('prev', prev), ('next', nxt)]:
                feat.update({f'{prefix}_{j}': int(bool(c.search(context))) for j, c in enumerate(CUES)})
            if hasattr(row, 'target'):
                feat['label'] = int(price == row.target)
            rows.append(feat)
    return pd.DataFrame(rows)


def evaluate(df, predictions):
    scores = []
    for vertical in ['Goods', 'Transport', 'Realty', 'Services']:
        mask = df['vertical'] == vertical
        gold = df.loc[mask, 'target']
        pred = predictions[mask]
        p, t = pred.ne('NONE').sum(), gold.ne('NONE').sum()
        c = (pred.eq(gold) & gold.ne('NONE')).sum()
        f1 = 2*c/(p+t) if p+t else 0
        scores.append(f1)
        print(f'{vertical:10s} P={p:4d} T={t:4d} C={c:4d} F1={f1:.4f}')
    print(f'Macro-F1: {np.mean(scores):.4f}')


def main():
    Path('predictions/val').mkdir(parents=True, exist_ok=True)
    Path('predictions/test').mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict', action='store_true')
    args = parser.parse_args()
    path = Path('data/prepared')
    if not (path / 'train.csv').exists():
        raise SystemExit('Run python prepare.py first')
    train = pd.read_csv(path / 'train.csv', dtype=str, keep_default_na=False)
    val = pd.read_csv(path / 'val.csv', dtype=str, keep_default_na=False)
    train_features = make_features(train)
    val_features = make_features(val)
    for name, df, features in [('train', train, train_features), ('val', val, val_features)]:
        covered = features.groupby('row')['label'].max()
        positive = df['target'].ne('NONE')
        print(f'{name} candidate recall: {covered[positive].mean():.4f}', flush=True)
    covered = train_features.groupby('row')['label'].transform('max').eq(1)
    train_features = train_features[covered]
    columns = [c for c in train_features if c not in ['row', 'price', 'label']]
    cats = ['vertical', 'before', 'after', 'prev_word', 'next_word', 'shape', 'price_lower']
    model = CatBoostClassifier(iterations=350, depth=6, learning_rate=0.1, random_seed=42,
                               thread_count=6, verbose=100, allow_writing_files=False)
    model.fit(train_features[columns], train_features['label'], cat_features=cats)

    def predict(features):
        scores = model.predict_proba(features[columns])[:, 1]
        best = features.assign(score=scores).groupby('row')['score'].idxmax()
        return features.loc[best, 'price'].reset_index(drop=True)

    predictions = predict(val_features)
    evaluate(val, predictions)
    pd.DataFrame({'chat_id': val['chat_id'], 'target_price': predictions}).to_csv('predictions/val/catboost_val_predictions.csv', index=False)
    if args.predict:
        test = pd.read_csv(path / 'test.csv', dtype=str, keep_default_na=False)
        pd.DataFrame({'chat_id': test['chat_id'], 'target_price': predict(make_features(test))}).to_csv('predictions/test/catboost_answer.csv', index=False)


if __name__ == '__main__':
    main()


import json
from pathlib import Path

import pandas as pd


def main():
    path = Path('data')
    output = path / 'prepared'
    names = ['train', 'val', 'test']
    if all((output / f'{name}.csv').exists() for name in names):
        print('Prepared files already exist')
        return

    data = {name: pd.read_csv(path / f'{name}.csv', dtype=str, keep_default_na=False)
            for name in names}
    train, val, test = (data[name] for name in names)
    original_size = len(train)
    conflicts = train.groupby('chat_id')['target'].nunique()
    train = train[~train['chat_id'].isin(conflicts[conflicts > 1].index)]
    train = train.drop_duplicates('chat_id')

    def keys(df):
        return df['payload'].map(lambda x: json.dumps(json.loads(x), sort_keys=True))

    heldout_keys = set(keys(val)) | set(keys(test))
    heldout_ids = set(val['chat_id']) | set(test['chat_id'])
    train = train[~keys(train).isin(heldout_keys) & ~train['chat_id'].isin(heldout_ids)]
    assert not set(keys(train)) & heldout_keys
    assert not set(train['chat_id']) & heldout_ids
    assert val['chat_id'].is_unique and test['chat_id'].is_unique

    output.mkdir(parents=True, exist_ok=True)
    data['train'] = train
    for name, df in data.items():
        df.to_csv(output / f'{name}.csv', index=False)
        print(name, len(df))
    print('Removed from train:', original_size - len(train))


if __name__ == '__main__':
    main()


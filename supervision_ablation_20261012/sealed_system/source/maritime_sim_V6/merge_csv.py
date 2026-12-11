"""Merge training CSVs with episode renumbering."""
import pandas as pd
import sys

files = [
    'training_data_seed42.csv',
    'training_data_seed123.csv',
    'training_data_seed456.csv',
    'training_data_seed789.csv',
]

dfs = []
ep_offset = 0
for i, f in enumerate(files):
    df = pd.read_csv(f)
    # Shift episode numbers: file0→0-29, file1→30-59, file2→60-89, file3→90-119
    old_max = int(df['episode'].max())
    df['episode'] = df['episode'] + ep_offset
    ep_offset += old_max + 1
    dfs.append(df)
    print(f'{f}: {len(df)} rows, {df["episode"].nunique()} episodes (now {df["episode"].min()}-{df["episode"].max()})')

merged = pd.concat(dfs, ignore_index=True)

merged.to_csv('training_data_merged.csv', index=False)
print(f'\nMerged: {len(merged)} rows, {merged["episode"].nunique()} episodes ({merged["episode"].min()}-{merged["episode"].max()})')
print(f'Columns: {len(merged.columns)}')

# Also prepare the test data (no renumbering needed but clean it)
test = pd.read_csv('test_data_seed999.csv')
# Renumber test episodes too for cleanliness
old_eps = sorted(test['episode'].unique())
ep_map = {old: new for new, old in enumerate(old_eps)}
test['episode'] = test['episode'].map(ep_map)
test.to_csv('test_data_clean.csv', index=False)
print(f'\nTest: {len(test)} rows, {test["episode"].nunique()} episodes')

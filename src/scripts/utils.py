import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

VAL_IDS_PATH = Path(__file__).resolve().parents[2] / 'splits' / 'mnli_val_prompt_ids.json'

def normalize(s: pd.Series):
    return s.str.lower().str.strip().str.replace(r'\s+', ' ', regex=True)

def ld():
    mnli = load_dataset('nyu-mll/multi_nli')

    train_df = mnli['train'].to_pandas()
    matched_df = mnli['validation_matched'].to_pandas()
    unmatched_df = mnli['validation_mismatched'].to_pandas()
    
    train_df.drop(columns=['premise_binary_parse', 'premise_parse', 'hypothesis_binary_parse', 'hypothesis_parse'], inplace=True)
    matched_df.drop(columns=['premise_binary_parse', 'premise_parse', 'hypothesis_binary_parse', 'hypothesis_parse'], inplace=True)
    unmatched_df.drop(columns=['premise_binary_parse', 'premise_parse', 'hypothesis_binary_parse', 'hypothesis_parse'], inplace=True)

    train_df['label_id'] = train_df['label']
    matched_df['label_id'] = matched_df['label']
    unmatched_df['label_id'] = unmatched_df['label']

    train_df['label'] = train_df['label'].replace({
        0:'entailment',
        1:'neutral',
        2:'contradiction'
    })

    matched_df['label'] = matched_df['label'].replace({
        0:'entailment',
        1:'neutral',
        2:'contradiction'
    })

    unmatched_df['label'] = unmatched_df['label'].replace({
        0:'entailment',
        1:'neutral',
        2:'contradiction'
    })
    
    return train_df, matched_df, unmatched_df

def split_train():
    train_df, _, _ = ld()
    
    train_df['nor_premise'] = normalize(train_df['premise'])
    train_df['groupID'] = train_df.groupby('nor_premise')['promptID'].transform('min')
    
    assert (train_df.groupby('promptID')['groupID'].nunique() == 1).all()
    assert (train_df.groupby('nor_premise')['groupID'].nunique() == 1).all()
    
    groups = train_df.groupby('groupID').agg(genre=('genre', 'first'))
    
    train_groups, val_groups = train_test_split(
        groups,
        test_size=10000 / len(train_df),
        stratify=groups['genre'],
        random_state=42
    )
    
    final_train_set = (train_df[train_df['groupID'].isin(train_groups.index)]).reset_index(drop=True)
    final_val_set = (train_df[train_df['groupID'].isin(val_groups.index)]).reset_index(drop=True)
    
    return final_train_set, final_val_set

def load_split():
    """Return the final train and validation sets, using the saved validation promptIDs."""
    train_df, _, _ = ld()
    val_ids = json.loads(VAL_IDS_PATH.read_text())
    
    in_val = train_df['promptID'].isin(val_ids)
    
    return train_df[~in_val].reset_index(drop=True), train_df[in_val].reset_index(drop=True)

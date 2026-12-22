import re
import pandas as pd
import numpy as np
from pathlib import Path

APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
WORD = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+(?:'[a-z]+)?")

def tokenize(text):
    return set(WORD.findall(text.lower().translate(APOSTROPHES)))

def pmi_calculator(text: pd.Series, label: pd.Series) -> pd.DataFrame:
    """Given a series of text and it's corresponding labels it returns the pmi table for the words used

    Args:
        text (pd.Series): text series
        label (pd.Series): label series

    Returns:
        pd.DataFrame: pmi table
    """
    # pandas pairs text and label by index, so a mismatch silently drops rows
    if not text.index.equals(label.index):
        raise ValueError("text and label indexes are not aligned!")
    
    words = text.apply(func=tokenize)
    df = pd.DataFrame({'words': words, 'label': label})
    
    # explode
    df = df.explode('words', ignore_index=True)
    
    # group wrt words
    word_label_count = df.groupby('words').agg(
        neutral_count=('label', lambda col: (col == 'neutral').sum().item()),
        entailment_count=('label', lambda col: (col == 'entailment').sum().item()),
        contradiction_count=('label', lambda col: (col == 'contradiction').sum().item())
    )
    
    # Add total
    word_label_count['total'] = word_label_count[
        ['neutral_count', 'entailment_count', 'contradiction_count']
        ].apply(lambda x:sum(x), axis=1)
    
    # filter
    word_label_count = word_label_count[word_label_count['total'] >= 50]
    
    # p_label calculation
    p_label = label.value_counts()
    p_label = p_label.divide(len(label))
    
    # pmi calculation
    pmi = (
    word_label_count[['neutral_count', 'entailment_count', 'contradiction_count']]
    .add(10)
    .divide(word_label_count['total'].add(30), axis=0)
    ).rename(columns={
           'neutral_count': 'p(neutral | word)',
           'entailment_count': 'p(entailment | word)',
           'contradiction_count': 'p(contradiction | word)'
       })
        
    pmi = (np.log(
        pmi.divide(
            p_label[
                ['neutral',
                 'entailment',
                 'contradiction']
                ].values))).rename(columns={
                    'p(neutral | word)': 'neutral_pmi',
                    'p(entailment | word)': 'entailment_pmi',
                    'p(contradiction | word)': 'contradiction_pmi'
                })
                
    # add the total
    pmi['total'] = word_label_count['total']
    
    return pmi

def pmi_predict(words: pd.Series, pmi_table: pd.DataFrame, correct_bias: bool = False) -> pd.Series:
    """Given the words of each hypothesis and a pmi table it returns the predicted labels

    Args:
        words (pd.Series): set of words per hypothesis
        pmi_table (pd.DataFrame): pmi table from pmi_calculator
        correct_bias (bool): subtract the average word's pmi for each known word

    Returns:
        pd.Series: predicted label per hypothesis
    """
    labels = ['neutral', 'entailment', 'contradiction']
    pmi_cols = [f'{l}_pmi' for l in labels]
    lookup = dict(zip(pmi_table.index, pmi_table[pmi_cols].to_numpy()))

    # average word's pmi per label, each word weighted by how many hypotheses contain it
    avg_word_lbl_pmi = np.zeros(len(labels))
    if correct_bias:
        weight = pmi_table['total'] / pmi_table['total'].sum()
        avg_word_lbl_pmi = pmi_table[pmi_cols].multiply(weight, axis=0).sum().to_numpy()

    predictions = []
    for word_set in words:
        support = np.zeros(len(labels))
        no_of_words = 0
        for word in word_set:
            if word in lookup:
                support += lookup[word]
                no_of_words += 1
        support -= avg_word_lbl_pmi * no_of_words
        # argmax returns the first maximum, so ties go to neutral
        predictions.append(labels[int(support.argmax())])

    return pd.Series(predictions, index=words.index, name='prediction')

def pmi_accuracy_calc(df: pd.DataFrame, pmi_table: pd.DataFrame, correct_bias: bool = False) -> float:
    """Given hypotheses and a pmi table it returns the accuracy of the summed-PMI classifier

    Args:
        df (pd.DataFrame): hypotheses with 'words' and 'label' columns
        pmi_table (pd.DataFrame): pmi table from pmi_calculator
        correct_bias (bool): subtract the average word's pmi for each known word

    Returns:
        float: accuracy in percent
    """
    predictions = pmi_predict(df['words'], pmi_table, correct_bias)
    return round((predictions == df['label']).mean() * 100, 2)

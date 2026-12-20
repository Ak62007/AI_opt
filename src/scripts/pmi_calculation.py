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

def pmi_accuracy_calc(df: pd.DataFrame, pmi_table: pd.DataFrame) -> float:
    """Given hypotheses and a pmi table it returns the accuracy of the summed-PMI classifier

    Args:
        df (pd.DataFrame): hypotheses with 'words' and 'label' columns
        pmi_table (pd.DataFrame): pmi table from pmi_calculator

    Returns:
        float: accuracy in percent
    """
    pmi_accuracy = 0
    for row in df.itertuples():
        label = row.label
        words = list(row.words)

        label_support = {
            'neutral': 0,
            'entailment': 0,
            'contradiction': 0
        }

        for word in words:
            if word in pmi_table.index:
                word_pmi = pmi_table.loc[word]
                label_support['neutral'] += word_pmi['neutral_pmi']
                label_support['entailment'] += word_pmi['entailment_pmi']
                label_support['contradiction'] += word_pmi['contradiction_pmi']
                
        prediction = max(label_support, key=label_support.get)

        if prediction == label:
            pmi_accuracy += 1
            
    pmi_accuracy = round((pmi_accuracy / len(df)) * 100, 2)
    
    return pmi_accuracy

def pmi_predict(words: pd.Series, pmi_table: pd.DataFrame) -> pd.Series:
    """Given the words of each hypothesis and a pmi table it returns the predicted labels

    Args:
        words (pd.Series): set of words per hypothesis
        pmi_table (pd.DataFrame): pmi table from pmi_calculator

    Returns:
        pd.Series: predicted label per hypothesis
    """
    labels = ['neutral', 'entailment', 'contradiction']
    lookup = dict(zip(pmi_table.index, pmi_table[[f'{l}_pmi' for l in labels]].to_numpy()))

    predictions = []
    for word_set in words:
        support = np.zeros(len(labels))
        for word in word_set:
            if word in lookup:
                support += lookup[word]
        # argmax returns the first maximum, so ties go to neutral
        predictions.append(labels[int(support.argmax())])

    return pd.Series(predictions, index=words.index, name='prediction')

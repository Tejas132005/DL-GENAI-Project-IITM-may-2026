import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'train.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'test.csv'))

tfidf = TfidfVectorizer()

train = train.drop_duplicates(subset=['prompt'])

# train modification function
def modified_train_dataset():
    """ 
    Modify the train dataset by concatenating all the columns and applying TF-IDF 
    """

    x = train.drop(columns=['answer'])
    y = train['answer']

    all_cols_data = pd.concat([x['prompt'], x['A'], x['B'], x['C'], x['D'], x['E']], axis=0)
    tfidf.fit(all_cols_data)
    
    prompt_features = tfidf.transform(x['prompt'])
    prompt_df = pd.DataFrame(
        prompt_features.toarray(), 
        columns=[f'prompt_{col}' for col in tfidf.get_feature_names_out()]
    )
    
    a_features = tfidf.transform(x['A'])
    a_df = pd.DataFrame(
        a_features.toarray(), 
        columns=[f'A_{col}' for col in tfidf.get_feature_names_out()]
    )

    b_features = tfidf.transform(x['B'])
    b_df = pd.DataFrame(
        b_features.toarray(), 
        columns=[f'B_{col}' for col in tfidf.get_feature_names_out()]
    )

    c_features = tfidf.transform(x['C'])
    c_df = pd.DataFrame(
        c_features.toarray(), 
        columns=[f'C_{col}' for col in tfidf.get_feature_names_out()]
    )

    d_features = tfidf.transform(x['D'])
    d_df = pd.DataFrame(
        d_features.toarray(), 
        columns=[f'D_{col}' for col in tfidf.get_feature_names_out()]
    )

    e_features = tfidf.transform(x['E'])
    e_df = pd.DataFrame(
        e_features.toarray(), 
        columns=[f'E_{col}' for col in tfidf.get_feature_names_out()]
    )
    

    # Concaenate all the features
    x_transformed = pd.concat([prompt_df, a_df, b_df, c_df, d_df, e_df], axis=1)

    return x_transformed, y
    

x_transformed, y = modified_train_dataset()


# test modification function 
def modified_test_dataset():
    """ 
    Modify the test dataset by concatenating all the columns and applying TF-IDF 
    """
    test_prompt_features = tfidf.transform(test['prompt'])
    test_prompt_df = pd.DataFrame(
        test_prompt_features.toarray(), 
        columns=[f'prompt_{col}' for col in tfidf.get_feature_names_out()]
    )
    
    test_a_features = tfidf.transform(test['A'])
    test_a_df = pd.DataFrame(
        test_a_features.toarray(), 
        columns=[f'A_{col}' for col in tfidf.get_feature_names_out()]
    )

    test_b_features = tfidf.transform(test['B'])
    test_b_df = pd.DataFrame(
        test_b_features.toarray(), 
        columns=[f'B_{col}' for col in tfidf.get_feature_names_out()]
    )

    test_c_features = tfidf.transform(test['C'])
    test_c_df = pd.DataFrame(
        test_c_features.toarray(), 
        columns=[f'C_{col}' for col in tfidf.get_feature_names_out()]
    )

    test_d_features = tfidf.transform(test['D'])
    test_d_df = pd.DataFrame(
        test_d_features.toarray(), 
        columns=[f'D_{col}' for col in tfidf.get_feature_names_out()]
    )

    test_e_features = tfidf.transform(test['E'])
    test_e_df = pd.DataFrame(
        test_e_features.toarray(), 
        columns=[f'E_{col}' for col in tfidf.get_feature_names_out()]
    )
    

    # Concaenate all the features
    test_transformed = pd.concat([test_prompt_df, test_a_df, test_b_df, test_c_df, test_d_df, test_e_df], axis=1)

    return test_transformed
    

test_transformed = modified_test_dataset()


# Label Encoding for XGBoost

x = train.drop(columns=['answer'])
y = train['answer']
le = LabelEncoder()
y_encoded = le.fit_transform(y) 
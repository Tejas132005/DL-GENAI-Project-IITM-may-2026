from sklearn.linear_model import LogisticRegression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

train = pd.read_csv('../datasets/train.csv')
test = pd.read_csv('../datasets/test.csv')

from data_processing import x_transformed, y, test_transformed

# initialize the model
model_lr = LogisticRegression(max_iter=1000, random_state=42)


# Function to train the model
def train_lr(x, y, test, model_lr):
    """ Train the model with given data and return the predictions """
    
    # fit the model
    model_lr.fit(x,y)
    # predict 
    preds = model_lr.predict_proba(test)
    
    return preds

# get the class labels from the models
class_labels = model_lr.classes_

def get_top_n_predictions(prob, labels, n=3):
    # Get the indices that would sort the probabilities in descending order
    top_n_indices = np.argsort(prob, axis=1)[::-1][:n]
    
    # Get the correspoding labels
    top_n_labels = [labels[i] for i in top_n_indices]
    
    return ' '.join(top_n_labels)


# Get top 3 labels
preds = train_lr(x_transformed, y, test_transformed, model_lr)
top_3_pred = [get_top_n_predictions(row, class_labels) for row in preds]


# Create submission file
submission = pd.DataFrame({
    'ID': test['id'], 
    'Prediction':top_3_pred
    })


# save submission file
submission.to_csv('submission_lr.csv', index=False)

print("Submission file of Logistic Regression created successfully!")
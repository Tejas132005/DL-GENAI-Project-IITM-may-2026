import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import os
import wandb

from data_processing import x_transformed, y_encoded, test_transformed, le
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score

# Start Experiment
wandb.init(
    project = 'Dl-GenAI-Project',
    name = "XGBoost Model"
)

# Log hyperpyrameters 
wandb.config({
    'model' : 'xgboost',
    'objective' : 'multi:softprob',
    'eval_metric' : 'mlogloss',
    'random_state' : 42,
    "vectorizer": "TF-IDF"
})


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'train.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'test.csv'))

train = train.drop_duplicates(subset=['prompt'])

# Initialie the model
xgb_model = XGBClassifier(
    objective='multi:softprob',
    use_label_encoder = False,
    eval_metric = 'mlogloss',
    random_state = 42
)


# Function to train the model
def train_xgboost():
    """ Train the model with given data and return the predictions """
    # Fit the model
    xgb_model.fit(x_transformed, y_encoded)

    # Calculate training accuracy and f1 score
    y_pred = xgb_model.predict(x_transformed)
    accuracy = accuracy_score(y_encoded, y_pred)
    f1 = f1_score(y_encoded, y_pred, average='weighted')
    
    wandb.log({
        'accuracy': accuracy,
        'f1_score': f1
    })

    # Predict probabilities
    preds = xgb_model.predict_proba(test_transformed)

    return preds


# Function to get top n predictions
def get_top_n_predictions(prob, lab, n=3): 
    top_n_ind = np.argsort(prob)[::-1][:n]
    top_n_labels = [lab[i] for i in top_n_ind]
    return ' '.join(top_n_labels)


# Get top 3 labels
preds = train_xgboost()
class_labels_xgb = le.classes_
top_3_pred = [get_top_n_predictions(row, class_labels_xgb) for row in preds]


# Create submission file
submission = pd.DataFrame({
        'ID' : test['id'],
        'Prediction' : top_3_pred
    })


# save submission file
print(submission.head())
submission.to_csv('submission_xgb.csv', index=False)

print("Submission file of XGBoost Classfier created successfully!")
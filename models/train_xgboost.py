import wandb 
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
    project = '24F3002608-t22026',
    name = "XGBoost Model" 
) 
print('W&B experiment initialized') 

# Log hyperpyrameters 
wandb.config.update({ 
    'model' : 'xgboost', 
    'objective' : 'multi:softprob', 
    'eval_metric' : 'mlogloss', 
    'random_state' : 42, 
    "vectorizer": "TF-IDF" 
}) 
print('W&B Log hyperpyrameters') 


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'train.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'test.csv'))

train = train.drop_duplicates(subset=['prompt']) 

# Initialie the model
xgb_model = XGBClassifier( 
    objective='multi:softprob', 
    use_label_encoder = False, 
    eval_metric = 'mlogloss', 
    random_state = 42, 
    max_depth = 2,
    reg_lambda = 10,
    n_estimators = 50
)
print('...Model Initialized...')


from sklearn.model_selection import train_test_split

# Function to train the model
def train_xgboost():
    """ Train the model with given data and return the predictions """
    
    # Split into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(x_transformed, y_encoded, test_size=0.2, random_state=42)
    
    # Fit the model
    xgb_model.fit(X_train, y_train)

    # Calculate validation accuracy and f1 score
    y_pred = xgb_model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average='weighted')
    
    wandb.log({
        'accuracy': accuracy,
        'f1_score': f1
    })
    print("Accuracy:", accuracy, "F1 Score:", f1)

    # Predict probabilities on test
    preds = xgb_model.predict_proba(test_transformed)

    return preds
print('Train XGBoost Function created....')

# Function to get top n predictions
def get_top_n_predictions(prob, lab, n=3): 
    top_n_ind = np.argsort(prob)[::-1][:n]
    top_n_labels = [lab[i] for i in top_n_ind]
    return ' '.join(top_n_labels)
print('Function to get top n predictions')

# Get top 3 labels
preds = train_xgboost()
class_labels_xgb = le.classes_
top_3_pred = [get_top_n_predictions(row, class_labels_xgb) for row in preds]
print('Top 3 Labels Generated......')

# Create submission file
submission = pd.DataFrame({
        'ID' : test['id'],
        'Prediction' : top_3_pred
    })
print('Submission DataFrame created....')

# save submission file
print(submission.head())
submission.to_csv('submission_xgb.csv', index=False)
print("Submission file of XGBoost Classfier created successfully!")

wandb.finish() 
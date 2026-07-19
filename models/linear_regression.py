from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import os
import wandb


# Start Experiment
wandb.init(
    project = '24F3002608-t22026',
    name="Logistic Regression Model"
)

# Log hyperparameters
wandb.config.update({
    'model': 'logistic_regression',
    'max_iter': 1000,
    'random_state': 42
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'train.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'test.csv'))

train = train.drop_duplicates(subset=['prompt'])

from data_processing import x_transformed, y, test_transformed

# initialize the model
model_lr = LogisticRegression(max_iter=1000, C=0.01, random_state=42)


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

# Function to train the model
def train_lr(x, y, test, model_lr):
    """ Train the model with given data and return the predictions """
    
    # Split into train and validation sets to prevent training/testing on the same data
    X_train, X_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)
    
    # fit the model on training data
    model_lr.fit(X_train, y_train)
    
    # Calculate metrics on the validation set (preventing 1.0 accuracy from data leakage)
    y_pred = model_lr.predict(X_val)
    
    accuracy = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average='weighted')
    precision = precision_score(y_val, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_val, y_pred, average='weighted', zero_division=0)
    conf_matrix = confusion_matrix(y_val, y_pred)
    
    print("=== DEBUG STATEMENTS ===")
    print("Shape of train dataset (X_train):", X_train.shape)
    print("Shape of test dataset (X_val):", X_val.shape)
    print("Sample values of y_train:\n", y_train.head())
    print("Sample values of y_test:\n", y_val.head())
    print("Sample predictions:\n", y_pred[:5])
    print("Unique predicted values:", np.unique(y_pred))
    print("Confusion Matrix:\n", conf_matrix)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
    print("MAE: N/A (Classification task)")
    print("RMSE: N/A (Classification task)")
    print("R²: N/A (Classification task)")
    print("========================")
    
    wandb.log({
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall
    })

    # predict on true test set
    preds = model_lr.predict_proba(test)
    
    return preds



def get_top_n_predictions(prob, labels, n=3):
    # Get the indices that would sort the probabilities in descending order
    top_n_indices = np.argsort(prob)[::-1][:n]
    
    # Get the correspoding labels
    top_n_labels = [labels[i] for i in top_n_indices]
    
    return ' '.join(top_n_labels)


# Get top 3 labels
preds = train_lr(x_transformed, y, test_transformed, model_lr)

# get the class labels from the models
class_labels = model_lr.classes_ 

top_3_pred = [get_top_n_predictions(row, class_labels) for row in preds]


# Create submission file
submission = pd.DataFrame({
    'ID': test['id'], 
    'Prediction':top_3_pred
    })
print(submission.head())

# save submission file
submission.to_csv('submission_lr.csv', index=False)

print("Submission file of Logistic Regression created successfully!")

wandb.finish() 
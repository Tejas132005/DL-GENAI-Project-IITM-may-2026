from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from data_processing import x_transformed, y_encoded, test_transformed, le
import numpy as np
import pandas as pd
import os
import wandb 

# Start Experiment
wandb.init(
    project = '24F3002608-t22026',
    name="SVM Model"
) 

# Log hyperparameters
wandb.config.update({
    'model': 'LinearSVC',
    'C': 0.001,
    'random_state': 42,
    'max_iter': 2000 
}) 

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'train.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'test.csv'))


# Split into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(x_transformed, y_encoded, test_size=0.2, random_state=42)

# Train the model (LinearSVC is much faster than SVC on high-dimensional data)
svm_model = LinearSVC(C=0.001, random_state=42, max_iter=2000)
svm_model.fit(X_train, y_train)

# Predict on validation set
y_pred = svm_model.predict(X_val)

svm_accuracy = accuracy_score(y_val, y_pred)
svm_f1 = f1_score(y_val, y_pred, average='weighted')

print(f"SVM Validation Accuracy: {svm_accuracy:.4f}, F1: {svm_f1:.4f}")

wandb.log({
    'accuracy': svm_accuracy,
    'f1_score': svm_f1
})


test_decision_scores_svm = svm_model.decision_function(test_transformed)
class_labels_svm = le.classes_ 

def get_top_n_predictions_svm(decision_scores, labels, n=3): 
    top_n_indices = np.argsort(decision_scores)[::-1][:n] 
    # Get the corresponding labels 
    top_n_labels = [labels[i] for i in top_n_indices] 
    return ' '.join(top_n_labels) 

top_3_answers_svm = [get_top_n_predictions_svm(row, class_labels_svm, n=3) for row in test_decision_scores_svm] 

submission = pd.DataFrame({
    'ID':test['id'], 
    'Prediction': top_3_answers_svm
})

print(submission.head())

wandb.finish()
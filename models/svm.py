from sklearn.svm import SVC 
from sklearn.model_selection import StratifiedKFold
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
    'model': 'svm',
    'kernel': 'linear',
    'probability': True,
    'random_state': 42,
    'n_splits': 5
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'train.csv'))
test = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'test.csv'))


n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

svm_accuracies = []
svm_f1_scores = []

print(f"Performing {n_splits}-fold cross-validation for Support Vector Machine...")
for fold, (train_index, val_index) in enumerate(skf.split(x_transformed, y_encoded)):
    x_train_fold, x_val_fold = x_transformed.iloc[train_index], x_transformed.iloc[val_index]
    y_train_fold, y_val_fold = y_encoded[train_index], y_encoded[val_index]

    svm_model = SVC(kernel='linear', random_state=42, probability=True)
    svm_model.fit(x_train_fold, y_train_fold)

    # predict 
    y_pred_fold = svm_model.predict(x_val_fold)

    fold_accuracy = accuracy_score(y_val_fold, y_pred_fold)
    fold_f1 = f1_score(y_val_fold, y_pred_fold, average='weighted')
    svm_accuracies.append(fold_accuracy)
    svm_f1_scores.append(fold_f1)
    print(f"Fold {fold + 1} Accuracy: {fold_accuracy:.4f}, F1: {fold_f1:.4f}")

# Report average accuracy 
mean_svm_accuracy = np.mean(svm_accuracies)
std_svm_accuracy = np.std(svm_accuracies)
mean_svm_f1 = np.mean(svm_f1_scores)

print(f"\nMean SVM Cross-Validation Accuracy: {mean_svm_accuracy:.4f} (+/- {std_svm_accuracy:.4f})") 

wandb.log({
    'accuracy': mean_svm_accuracy,
    'f1_score': mean_svm_f1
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
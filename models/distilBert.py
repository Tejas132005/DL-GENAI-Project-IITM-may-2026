import pandas as pd
import numpy as np
import torch 
from datasets import Dataset
import os
from sklearn.metrics import accuracy_score, f1_score
import wandb
from sklearn.model_selection import train_test_split

# Set environment variable
os.environ["WANDB_PROJECT"] = "Dl-GenAI-Project"

# Start Experiment
wandb.init(
    project = '24F3002608-t22026',
    name="DistilBERT Model"
)

# Log hyperparameters
wandb.config.update({
    'model': 'distilbert-base-uncased',
    'epochs': 4,
    'learning_rate': 3e-5
})

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_df = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'train.csv'))
test_df = pd.read_csv(os.path.join(BASE_DIR, 'datasets', 'test.csv'))
print('Datasets initialized....')


# Build Input texts
def create_input_text(df):
    return (
        'Question: ' + df['prompt'] + 
        "\nChoice A: " + df['A'] + 
        "\nChoice B: " + df['B'] + 
        "\nChoice C: " + df['C'] + 
        "\nChoice D: " + df['D'] + 
        "\nChoice E: " + df["E"]
    )

train_df["text"] = create_input_text(train_df)
test_df["text"] = create_input_text(test_df)

print('Created input text....')


# Label Mapping
label_map = {
    "A" : 0,
    "B" : 1,
    "C" : 2,
    "D" : 3,
    "E" : 4
}

train_df["label"] = train_df["answer"].map(label_map)


# Reverse Mapping
reverse_map = {
    0:"A",
    1:"B",
    2:"C",
    3:"D",
    4:"E"
}

print('Mapping done....')


# Train Validation Split
train_data, val_data = train_test_split(
    train_df,
    test_size=0.2,
    random_state=42,
    stratify=train_df["label"]
)
print('Validation Split done...')

# Connvert to huggingface dataset
train_dataset = Dataset.from_pandas(train_data)
val_dataset = Dataset.from_pandas(val_data)
print('Converted to huggingface dataset')


# Load DistilBert
MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=5
)

print('Loaded DistilBERT model')

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# Tokenization
def tokenize(batch):

    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=320
    )


train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)
print('Tokenization Done')


# Training Arguments 
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=4,
    learning_rate=3e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="wandb"
)
print('Trainig arguments created')


# Metrics 
def compute_metrics(pred):
    logits, labels = pred
    preds = np.argmax(logits, axis=1)
    
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='weighted')
    
    return {
        "accuracy": accuracy,
        "f1_score": f1
    } 
print('Computed Metrics') 

# Trainer 
print('Trainer Called') 
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    # data_collator=data_collator,
    compute_metrics=compute_metrics
)


trainer.train()
print('Trianer trained successful')


# Generate Top-3 Predictions
print('Generated top3 predictions....')
test_dataset = Dataset.from_pandas(test_df)
test_dataset = test_dataset.map(tokenize, batched=True)

predictions = trainer.predict(test_dataset)

probs = torch.softmax(
    torch.tensor(predictions.predictions),
    dim=1
).numpy()


# Top3
top3 = np.argsort(-probs, axis=1)[:, :3]
print('Generated top3 predictions....')

# 
submission_preds = []

for row in top3:
    pred = " ".join(
        reverse_map[i]
        for i in row
    )
    submission_preds.append(pred)

submission = pd.DataFrame({
    "id": test_df["id"],
    "prediction": submission_preds
})

print(submission.head())

submission.to_csv('submission_distilBERT.csv', index=False)
print("Submission file uploaded successfully")

wandb.finish()
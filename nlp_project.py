import os
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    AutoModelForSeq2SeqLM,
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding,
    DataCollatorForSeq2Seq
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ==========================================
# CONFIGURATION
# ==========================================
TASK = 'classification'  
FORCE_TRAIN = False      

CONFIG = {
    'classification': {
        'dataset': 'imdb',
        'model': 'distilbert-base-uncased',
        'train_size': 1000,
        'test_size': 200,
        'num_labels': 2,
    },
    'summarization': {
        'dataset': 'cnn_dailymail',
        'version': '3.0.0',
        'model': 't5-small',
        'train_size': 500,
        'test_size': 100,
        'input_col': 'article',
        'target_col': 'highlights',
    },
    'translation': {
        'dataset': 'kde4',
        'lang_pair': ('en', 'fr'),
        'model': 'Helsinki-NLP/opus-mt-en-fr',
        'train_size': 500,
        'test_size': 100,
        'input_col': 'en',
        'target_col': 'fr',
    }
}

current_config = CONFIG[TASK]
save_path = f"./fine_tuned_{TASK}"

model_exists = os.path.exists(save_path) and not FORCE_TRAIN

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")


idf model_exists:
    print("✅ Loading tokenizer from saved model...")
    tokenizer = AutoTokenizer.from_pretrained(save_path)
else:
    tokenizer = AutoTokenizer.from_pretrained(current_config['model'])


print(f"Loading dataset for task: {TASK}...")

if TASK == 'classification':
    dataset = load_dataset(current_config['dataset'])
elif TASK == 'summarization':
    dataset = load_dataset(current_config['dataset'], current_config['version'])
else:
    dataset = load_dataset(current_config['dataset'], langpair=current_config['lang_pair'])

train_data = dataset["train"].shuffle(seed=42).select(range(current_config['train_size']))
test_data = dataset["test"].shuffle(seed=42).select(range(current_config['test_size'])) if "test" in dataset else dataset["train"].shuffle(seed=42).select(range(current_config['train_size'], current_config['train_size'] + current_config['test_size']))


def preprocess_function(examples):
    if TASK == 'classification':
        return tokenizer(examples["text"], truncation=True, padding="max_length")

    elif TASK == 'summarization':
        inputs = ["summarize: " + doc for doc in examples[current_config['input_col']]]
        model_inputs = tokenizer(inputs, max_length=512, truncation=True)

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(examples[current_config['target_col']], max_length=128, truncation=True)

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    elif TASK == 'translation':
        inputs = [ex[current_config['input_col']] for ex in examples["translation"]]
        targets = [ex[current_config['target_col']] for ex in examples["translation"]]

        model_inputs = tokenizer(inputs, max_length=128, truncation=True)

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(targets, max_length=128, truncation=True)

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

print("Preprocessing data...")
tokenized_train = train_data.map(preprocess_function, batched=True)
tokenized_test = test_data.map(preprocess_function, batched=True)


print("Initializing model...")

if model_exists:
    print("✅ Loading trained model from disk...")

    if TASK == 'classification':
        model = AutoModelForSequenceClassification.from_pretrained(save_path)
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(save_path)
        data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

else:
    print("❌ No trained model found. Training from scratch...")

    if TASK == 'classification':
        model = AutoModelForSequenceClassification.from_pretrained(
            current_config['model'],
            num_labels=current_config['num_labels']
        )
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(current_config['model'])
        data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

model.to(device)


def compute_metrics(eval_pred):
    if TASK == 'classification':
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
        acc = accuracy_score(labels, predictions)
        return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}
    return {}


training_args = TrainingArguments(
    output_dir=f"./results_{TASK}",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir="./logs",
    push_to_hub=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics if TASK == 'classification' else None,
)

if not model_exists:
    print("\n🚀 Training started...")
    trainer.train()

    print("\nEvaluating model...")
    eval_results = trainer.evaluate()
    print(f"Results for {TASK}:", eval_results)

    print(f"Saving model to {save_path}...")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

else:
    print("⚡ Skipping training. Using saved model.")


print("\n" + "="*30)
print(f"INFERENCE MODE: {TASK.upper()}")
print("="*30)

while True:
    user_input = input(f"\nEnter text to {TASK} (or 'exit'): ")
    if user_input.lower() == "exit":
        break

    if TASK == 'classification':
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        pred = outputs.logits.argmax().item()
        print(f"Prediction: {'Positive' if pred == 1 else 'Negative'}")

    elif TASK == 'summarization':
        text = "summarize: " + user_input
        inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=150,
                min_length=40,
                num_beams=4,
                early_stopping=True
            )
        print(tokenizer.decode(summary_ids[0], skip_special_tokens=True))

    elif TASK == 'translation':
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            translated_ids = model.generate(**inputs)
        print(tokenizer.decode(translated_ids[0], skip_special_tokens=True))
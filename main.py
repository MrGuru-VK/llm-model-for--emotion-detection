import os
import random
import warnings
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm

from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

warnings.filterwarnings("ignore")

class Config:

    # Dataset
    DATASET = "/content/emotion_dataset.csv"

    # Model
    MODEL_NAME = "distilbert-base-uncased"

    SAVE_FOLDER = "saved_model"

    MAX_LENGTH = 128

    BATCH_SIZE = 16

    EPOCHS = 5

    LEARNING_RATE = 2e-5

    RANDOM_SEED = 42

    TRAIN_SIZE = 0.80

    VALID_SIZE = 0.10

    TEST_SIZE = 0.10


cfg = Config()

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


set_seed(cfg.RANDOM_SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("="*60)
print("DEVICE :", device)

if torch.cuda.is_available():

    print("GPU :", torch.cuda.get_device_name(0))

print("="*60)

print("\nLoading Dataset...")

df = pd.read_csv(cfg.DATASET)

df = df[["text", "label"]]

df = df.dropna()

df = df.drop_duplicates()

df["text"] = df["text"].astype(str).str.strip()

df["label"] = df["label"].astype(str).str.strip()

df = df[df["text"] != ""]

print("Samples :", len(df))

print("\nEmotion Distribution\n")

print(df["label"].value_counts())


encoder = LabelEncoder()

df["label"] = encoder.fit_transform(df["label"])

NUM_CLASSES = len(encoder.classes_)

print("\nDetected Classes\n")

for i, label in enumerate(encoder.classes_):

    print(i, "->", label)


train_df, temp_df = train_test_split(

    df,

    test_size=(1-cfg.TRAIN_SIZE),

    random_state=cfg.RANDOM_SEED,

    stratify=df["label"]

)

valid_df, test_df = train_test_split(

    temp_df,

    test_size=0.5,

    random_state=cfg.RANDOM_SEED,

    stratify=temp_df["label"]

)

print("\nDataset Split")

print("Train :", len(train_df))

print("Validation :", len(valid_df))

print("Test :", len(test_df))

print("\nLoading Tokenizer...")

tokenizer = DistilBertTokenizerFast.from_pretrained(

    cfg.MODEL_NAME

)

print("Tokenizer Loaded")

class EmotionDataset(Dataset):

    def __init__(self, dataframe):

        self.text = dataframe["text"].tolist()

        self.labels = dataframe["label"].tolist()

    def __len__(self):

        return len(self.text)

    def __getitem__(self, index):

        encoding = tokenizer(

            self.text[index],

            truncation=True,

            padding="max_length",

            max_length=cfg.MAX_LENGTH,

            return_tensors="pt"

        )

        return {

            "input_ids":
            encoding["input_ids"].flatten(),

            "attention_mask":
            encoding["attention_mask"].flatten(),

            "labels":
            torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }

train_dataset = EmotionDataset(train_df)

valid_dataset = EmotionDataset(valid_df)

test_dataset = EmotionDataset(test_df)

print("\nDatasets Created Successfully")

print("\nLoading DistilBERT...\n")

model = DistilBertForSequenceClassification.from_pretrained(

    cfg.MODEL_NAME,

    num_labels=NUM_CLASSES

)

model.to(device)

print("Model Loaded Successfully")

print("\nTraining Started\n")

from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm

#DATALOADERS

train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=cfg.BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=cfg.BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("DataLoaders created")

print("Training batches   :", len(train_loader))
print("Validation batches :", len(valid_loader))
print("Testing batches    :", len(test_loader))

#OPTIMIZER

optimizer = AdamW(
    model.parameters(),
    lr=cfg.LEARNING_RATE,
    weight_decay=0.01
)

#total training steps

total_training_steps = (
    len(train_loader) * cfg.EPOCHS
)

#learninig rate scheduling

scheduler = get_linear_schedule_with_warmup(

    optimizer,

    num_warmup_steps=int(
        0.1 * total_training_steps
    ),

    num_training_steps=total_training_steps
)

#training

def train_epoch(model, loader):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for batch in progress:

        input_ids = batch["input_ids"].to(
            device,
            non_blocking=True
        )

        attention_mask = batch["attention_mask"].to(
            device,
            non_blocking=True
        )

        labels = batch["labels"].to(
            device,
            non_blocking=True
        )

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        logits = outputs.logits

        # Backpropagation
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update weights
        optimizer.step()

        # Update learning rate
        scheduler.step()

        # Statistics
        total_loss += loss.item()

        predictions = torch.argmax(
            logits,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            accuracy=f"{correct / total:.4f}"
        )

    average_loss = total_loss / len(loader)

    accuracy = correct / total

    return average_loss, accuracy



def validate(model, loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        progress = tqdm(
            loader,
            desc="Validation",
            leave=False
        )

        for batch in progress:

            input_ids = batch["input_ids"].to(
                device,
                non_blocking=True
            )

            attention_mask = batch["attention_mask"].to(
                device,
                non_blocking=True
            )

            labels = batch["labels"].to(
                device,
                non_blocking=True
            )

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            logits = outputs.logits

            total_loss += loss.item()

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = total_loss / len(loader)

    accuracy = correct / total

    return average_loss, accuracy


# TRAINING HISTORY

history = {

    "train_loss": [],
    "train_accuracy": [],

    "val_loss": [],
    "val_accuracy": []
}


#BEST MODEL TRACKING

best_val_accuracy = 0.0

os.makedirs(
    cfg.SAVE_FOLDER,
    exist_ok=True
)


#TRAIN

print("\n")
print("=" * 60)
print("STARTING DISTILBERT TRAINING")
print("=" * 60)

for epoch in range(cfg.EPOCHS):

    print(
        f"\nEpoch {epoch + 1}/{cfg.EPOCHS}"
    )

    print("-" * 60)

    #Training

    train_loss, train_accuracy = train_epoch(
        model,
        train_loader
    )

    #Validation

    val_loss, val_accuracy = validate(
        model,
        valid_loader
    )

    # history

    history["train_loss"].append(
        train_loss
    )

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_loss"].append(
        val_loss
    )

    history["val_accuracy"].append(
        val_accuracy
    )


    print(
        f"Train Loss     : {train_loss:.4f}"
    )

    print(
        f"Train Accuracy : {train_accuracy:.4f}"
    )

    print(
        f"Val Loss       : {val_loss:.4f}"
    )

    print(
        f"Val Accuracy   : {val_accuracy:.4f}"
    )

    #save the wanted model

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        model.save_pretrained(
            cfg.SAVE_FOLDER
        )

        tokenizer.save_pretrained(
            cfg.SAVE_FOLDER
        )

        np.save(
            os.path.join(
                cfg.SAVE_FOLDER,
                "label_classes.npy"
            ),
            encoder.classes_
        )

        print(
            "\n✓ Best model saved!"
        )

print("\n")
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy:.4f}"
)



#LOAD BEST MODEL

print("Loading best saved model...")

model = DistilBertForSequenceClassification.from_pretrained(
    cfg.SAVE_FOLDER
)

model.to(device)

model.eval()

print("Best model loaded.")


#TEST MODEL

all_predictions = []
all_labels = []

with torch.no_grad():

    progress = tqdm(
        test_loader,
        desc="Testing"
    )

    for batch in progress:

        input_ids = batch["input_ids"].to(
            device,
            non_blocking=True
        )

        attention_mask = batch["attention_mask"].to(
            device,
            non_blocking=True
        )

        labels = batch["labels"].to(
            device,
            non_blocking=True
        )

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


#CONVERT TO NUMPY

all_predictions = np.array(
    all_predictions
)

all_labels = np.array(
    all_labels
)

#ACCURACY

accuracy = accuracy_score(
    all_labels,
    all_predictions
)


#PRECISION and RECALL and F1

precision, recall, f1, _ = (
    precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )
)

#RESULTS

print("\n")
print("=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(
    f"Accuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1 Score  : {f1 * 100:.2f}%"
)

#CLASSIFICATION REPORT

print("\n")
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=encoder.classes_,
        digits=4,
        zero_division=0
    )
)


#CONFUSION MATRIX

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("\n")
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)

#emotion data table
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(11, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.title("DistilBERT Emotion Classification")

plt.tight_layout()

plt.show()

#test and use evaluation mode
model.eval()


def predict_emotion(sentence):

    # Tokenize input
    encoding = tokenizer(
        sentence,
        truncation=True,
        padding=True,
        max_length=cfg.MAX_LENGTH,
        return_tensors="pt"
    )

    # Move input to GPU
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Prediction
    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    # Convert logits to probabilities
    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )[0]

    # Get highest probability
    predicted_id = torch.argmax(
        probabilities
    ).item()

    predicted_emotion = encoder.classes_[predicted_id]

    confidence = probabilities[predicted_id].item() * 100

    return predicted_emotion, confidence, probabilities

#INTERACTIVE TESTING

while True:

    sentence = input("\nEnter a sentence (type 'exit' to stop): ")

    if sentence.lower() == "exit":
        break

    emotion, confidence, probabilities = predict_emotion(
        sentence
    )

    print("\n" + "=" * 50)

    print("Sentence :", sentence)

    print(
        f"Predicted Emotion : {emotion}"
    )

    print(
        f"Confidence : {confidence:.2f}%"
    )

    print("=" * 50)

    print("\nAll Emotion Probabilities:")

    for label, probability in zip(
        encoder.classes_,
        probabilities.cpu().numpy()
    ):

        print(
            f"{label:12s} : {probability * 100:.2f}%"
        )

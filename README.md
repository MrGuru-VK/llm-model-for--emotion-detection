# llm-model-for--emotion-detection
Dataset Overview

Total Samples: 55,000

Data Splitting:

Train Set (80%): 44,000 samples

Validation Set (10%): 5,500 samples

Test Set (10%): 5,500 samples

Target Labels (11 Classes): angry, anxious, confused, disgusted, excited, fearful, frustrated, happy, neutral, sad, surprised (evenly distributed with 5,000 samples per class before filtering/splits).

Model 1: DistilBERT (distilbert-base-uncased)

Architecture: DistilBERT for Sequence Classification (DistilBertForSequenceClassification)

Configuration:

Max Token Length: 128

Batch Size: 16

Learning Rate: 2e-5

Training Epochs: 5 (Model converged rapidly, achieving near-perfect validation accuracy on Epoch 1)

Test Performance Metrics

Accuracy: 99.98%

Precision: 99.98%

Recall: 99.98%

F1-Score: 99.98%

Classification Report Details

Almost all emotions achieved a perfect 1.0000 F1-score on the test dataset. The only minor variance was in the excited and happy classes due to a single misclassification:

 

excited: Precision: 99.80%, Recall: 100.00%, F1-Score: 99.90%

happy: Precision: 100.00%, Recall: 99.80%, F1-Score: 99.90%

Confusion Matrix Analysis

Out of 5,500 test samples, only 1 sample was misclassified:

 

1 Actual happy sample was misclassified as excited.

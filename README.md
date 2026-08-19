# MoodLens — Emotion Prediction System

MoodLens is an NLP-based emotion classification web application that predicts the emotion expressed in a user's text.

The project uses a **Bidirectional GRU (BiGRU)** neural network trained on the **DAIR-AI Emotion** dataset and exposes the trained model through a **FastAPI** backend with an interactive browser-based frontend.

## Live Demo

**Try the deployed application:** https://moodlens-9n20.onrender.com

MoodLens is deployed on Render and can be tested directly in the browser.

## Demo

Example inputs:

| Input | Expected emotion |
|---|---|
| `I am very happy today` | Joy |
| `I feel so sad` | Sadness |
| `I am scared` | Fear |
| `I am angry` | Anger |
| `I am surprised` | Surprise |
| `I love you` | Love |

The application also displays the model's confidence/probability distribution across all six emotions.

## Features

- Emotion classification from natural-language text
- Six emotion classes:
  - Sadness
  - Joy
  - Love
  - Anger
  - Fear
  - Surprise
- BiGRU-based deep learning model
- Tokenization and sequence padding
- Padding-aware GRU using `mask_zero=True`
- Confidence scores for all emotion classes
- FastAPI REST endpoint for model inference
- Interactive HTML/CSS/JavaScript frontend
- Model and tokenizer stored as reusable artifacts

## Project Architecture

```text
User enters text
       ↓
Frontend (HTML/CSS/JavaScript)
       ↓
FastAPI /predict endpoint
       ↓
Tokenizer
       ↓
Sequence conversion + padding
       ↓
BiGRU model
       ↓
Softmax probabilities
       ↓
Predicted emotion + confidence
       ↓
Frontend displays result
```

## Model

### Dataset

The model was trained using the **DAIR-AI Emotion** dataset.

The six labels used by the project are:

```text
sadness
joy
love
anger
fear
surprise
```

### Preprocessing

The training pipeline includes:

1. Fit a Keras `Tokenizer` on the training text.
2. Convert text into integer sequences.
3. Pad/truncate sequences to a maximum length of 50 tokens.
4. Use sparse integer emotion labels for training.

### BiGRU Architecture

```text
Embedding
    ↓
Bidirectional GRU(128, return_sequences=True)
    ↓
Dropout(0.5)
    ↓
Bidirectional GRU(64)
    ↓
Dropout(0.5)
    ↓
Dense(6, softmax)
```

The embedding layer uses:

```python
mask_zero=True
```

This allows the recurrent layers to ignore post-padding tokens. This was particularly useful for short inputs such as `love`, where a large portion of the padded sequence consists of zeros.

### Training

The training data was split into:

```text
Training:   14,400 samples
Validation:  1,600 samples
Test:       original test split, kept separate from training
```

Class weights were used during training to help account for class imbalance.

### Evaluation

The current model achieved approximately:

```text
Test accuracy: 91.95%
```

This is the accuracy of the current BiGRU model on the dataset's held-out test set.

## Why BiGRU?

A GRU can capture relationships between words across a sequence while using fewer gates than an LSTM.

A **Bidirectional GRU** processes the sequence in both directions:

```text
left → right
right → left
```

This allows the model to use information from both preceding and following context when building its representation of a sentence.

For an emotion-classification task, this can be useful because emotion can depend on the relationship between multiple words rather than one keyword.

## API

The application exposes a prediction endpoint through FastAPI.

Conceptually, the request flow is:

```text
POST /predict
       ↓
Receive text
       ↓
Tokenize
       ↓
Pad sequence
       ↓
Model prediction
       ↓
Return JSON response
```

A response contains:

```json
{
  "text": "I love you",
  "predicted_emotion": "love",
  "confidence": 0.567,
  "all_probablities": {
    "sadness": 0.01,
    "joy": 0.10,
    "love": 0.57,
    "anger": 0.20,
    "fear": 0.04,
    "surprise": 0.08
  }
}
```

> The probability values above are an illustrative example of the response structure, not a fixed prediction.

## Project Structure

```text
MoodLens/
│
├── Artifacts/
│   ├── BiGRU_Model.keras
│   ├── BiGRU_Model_v2.keras
│   └── tokenizer.pkl
│
├── static/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── main.py
├── requirements.txt
├── runtime.txt
├── test1.ipynb
├── .gitignore
└── README.md
```

### Model files

`BiGRU_Model_v2.keras` is the current model used by the FastAPI application.

`BiGRU_Model.keras` is retained as the previous model version/backup.

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/Pragya26-techie/MoodLens.git
cd MoodLens
```

### 2. Create and activate the environment

For the development environment used for this project:

```bash
conda create -p venv python=3.11
```

Activate it:

```bash
conda activate C:\Emotion_Pred\venv
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start FastAPI

Use:

```bash
python -m uvicorn main:app --reload
```

The application will normally be available at:

```text
http://127.0.0.1:8000
```

Open that address in a browser.

## Limitations

The model is trained on a benchmark emotion dataset, so its predictions depend on patterns represented in that dataset.

Some short, ambiguous, sarcastic, or out-of-distribution sentences may be classified incorrectly.

For example, a word such as `love` can appear in multiple emotion classes in the training data. Therefore, the system should not be treated as a simple keyword-to-emotion mapping system.

The current model is intended as an NLP demonstration/project rather than a production-grade psychological assessment tool.

## Future Improvements

Possible improvements include:

- Fine-tuning a transformer model such as DistilBERT
- Adding a larger and more diverse emotion dataset
- Adding a dedicated validation/test evaluation report
- Confusion matrix and per-class precision/recall/F1 analysis
- Testing on a separate user-generated dataset
- Adding model versioning
- Containerizing the application with Docker
- Deploying the FastAPI application to a cloud platform
- Adding automated API tests
- Adding input validation and better error handling

## Key Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- FastAPI
- Uvicorn
- HTML
- CSS
- JavaScript
- Git / GitHub

## Author

**Pragya Bharti**

This project was built as an end-to-end NLP application covering model training, evaluation, API development, and frontend integration.

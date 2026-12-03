# Week 3 – Deep Learning and NLP Assessment

## Project Overview

This project contains four tasks covering Deep Learning, PyTorch, Natural Language Processing (NLP), Hugging Face Transformers, and model deployment using FastAPI.

## Project Structure

```text
Week3_Weekly_Assessment/
│
├── task1.ipynb
├── task2.ipynb
├── task3.ipynb
├── task4.ipynb
├── api.py
├── requirements.txt
├── best_model.pth
├── sentiment_model/
├── distilbert_finetuned/
├── distilbert_results/
│
├── xor_training_loss.png
├── learning_rate_comparison.png
├── pytorch_training_loss.png
├── tfidf_confusion_matrix.png
├── nlp_model_comparison.png
└── README.md
```

*The structure above lists the main project files and outputs. Include only files and folders that are actually present in the final submission.*

## Task 1 – Neural Networks Fundamentals

- Implemented a neural network using NumPy.
- Built an XOR classification model.
- Implemented activation and loss functions.
- Demonstrated manual backpropagation and PyTorch autograd.
- Compared different learning rates.
- Explained Dropout, Batch Normalization, and Early Stopping.

## Task 2 – PyTorch Fundamentals

- Implemented a custom Dataset and DataLoader.
- Trained a Multi-Layer Perceptron (MLP).
- Used Batch Normalization and Dropout.
- Implemented validation and Early Stopping.
- Saved and loaded model weights using `state_dict`.
- Compared the neural network with Logistic Regression.

## Task 3 – Natural Language Processing

- Created and cleaned a labeled text dataset.
- Implemented TF-IDF vectorization.
- Trained a Logistic Regression classifier.
- Evaluated accuracy, macro F1-score, and confusion matrix.
- Explored pretrained word embeddings.
- Compared averaged word embeddings with TF-IDF.

## Task 4 – Hugging Face Transformers and Deployment

- Explored DistilBERT tokenization.
- Used sentiment-analysis and NER pipelines.
- Fine-tuned DistilBERT using the Hugging Face Trainer API.
- Compared DistilBERT with a TF-IDF baseline.
- Evaluated accuracy, macro F1-score, training time, and inference time.
- Developed a FastAPI prediction endpoint.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Notebooks

Open the project folder in VS Code.

Run the notebooks in order:

1. `task1.ipynb`
2. `task2.ipynb`
3. `task3.ipynb`
4. `task4.ipynb`

Run all cells and verify that the required outputs, metrics, and plots are generated.

## Running the FastAPI Application

From the project root:

```bash
uvicorn api:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Test the `/predict` POST endpoint with a text input and verify the returned prediction and confidence.

## Submission Guidelines

- Commit changes to Git regularly using clear and meaningful commit messages.
- Never commit `.env` files, API keys, passwords, or other sensitive credentials.
- Every task must run successfully and be demonstrated. Unfinished tasks are assessed only on the functionality that works.
- Include short comments in the code or document important implementation decisions in this README.
- Include relevant model outputs, evaluation metrics, and screenshots as evidence of successful execution.

## Notes and Limitations

- The text classification dataset uses generated examples for experimentation.
- Model performance on synthetic data does not necessarily represent real-world performance.
- DistilBERT fine-tuning may take additional time on CPU.
- Pretrained models and word embeddings may require an internet connection for their initial download.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Gensim
- FastAPI

# Multi-Label Medical Abstract Classification Using BERT and BioBERT

## Project Overview

This research investigates the effectiveness of biomedical domain-specific pre-training for multi-label medical abstract classification through a leakage-aware comparative evaluation of traditional machine learning, BERT and BioBERT.

## Research Question

Does biomedical domain-specific pre-training improve classification performance and generalisability compared with general-purpose BERT and traditional machine learning?

## Dataset

- Source: [Hugging Face — Medical Abstracts](https://huggingface.co/datasets/TimSchopf/medical_abstracts)
- Original records: 14,438
- Unique documents: 11,227
- Medical categories: 5

## Methodology

- Dataset integrity verification and document-level leakage prevention
- Multi-label reconstruction and iterative stratification
- TF-IDF feature extraction and WordPiece tokenisation
- Logistic Regression, Multinomial Naïve Bayes and most-frequent-label baselines
- BERT and BioBERT fine-tuning
- Paired bootstrap confidence intervals
- Gemini-generated generalisability evaluation and error analysis

## Technologies

Python, PyTorch, Hugging Face Transformers, Scikit-learn, Pandas, NumPy, Matplotlib and Seaborn.

## Reproducibility

1. Open the project notebook in Google Colab and enable a GPU runtime.
2. Place the original train.csv and test.csv files in the working directory (or in its data/ subdirectory).
3. Place the validated 30-example gemini_abstracts.json file in the working directory. The notebook checks its SHA-256 fingerprint before evaluation.
4. Run the notebook sequentially. Its setup cell installs the specified Transformer and iterative-stratification versions; the environment, random seed and model revisions are recorded in the notebook.
A CUDA-enabled GPU is required by the training code. The recorded experiment used a Tesla T4 and seed 42. Independent GPU runs may yield slightly different results.

## Key Findings

BioBERT achieved stronger held-out classification performance, while BERT performed better on the Gemini-generated challenge set, highlighting the importance of evaluation distribution when assessing domain-specific language models.

## Author

**Kapil Singh**  
MSc Data Science | University of Hertfordshire

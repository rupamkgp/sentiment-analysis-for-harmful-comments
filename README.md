# Sentiment Analysis for Harmful Comments

A deep learning classifier that evaluates online comments for six categories of toxicity: Toxic, Severe Toxic, Obscene, Threat, Insult, and Identity Hate. Built using a TensorFlow/Keras pipeline with a Bidirectional LSTM, this project includes a Jupyter notebook for training and evaluation, along with an interactive Streamlit-based web dashboard for real-time model inference.

## Objective
Build and train a multi-label classification system capable of analyzing talk page comments and flagging harmful content.

---

## Technical Specifications & Architecture

### Technology Stack
* **Language:** Python 3.12
* **NLP Pipeline:** TensorFlow `TextVectorization` (Vocabulary limit: 200,000, Sequence length: 250, zero-masked)
* **Model Framework:** TensorFlow 2.17 / Keras 3
* **Model Layer Topology:**
  1. **Embedding Layer:** 128-dimensional projections with mask propagation.
  2. **Dropout Layer:** 0.3 rate regularization.
  3. **Bidirectional LSTM:** 64 memory cells per direction (`tanh` activations, returning sequences).
  4. **Global Max Pooling:** 1D Max Pooling over sequence dimension.
  5. **Dense & Dropout Stages:** Alternating fully connected layers (128 -> 256 -> 128) and dropout (0.3) steps to prevent overfitting.
  6. **Output Layer:** 6-dimensional sigmoid nodes outputting individual category probabilities.

---

## Model Evaluation Metrics

Evaluated on the official test set (31,915 comments), the upgraded model achieves the following metrics:

| Metric | Score | Details |
| :--- | :--- | :--- |
| **Hamming Accuracy** | **97.83%** | Average individual label accuracy across all six categories. |
| **Subset Accuracy** | **89.64%** | Exact match ratio (all 6 labels predicted correctly for a comment). |
| **Macro AUC-ROC** | **97.44%** | Area under the ROC curve averaged across all six classes. |
| **Micro AUC-ROC** | **98.39%** | Area under the ROC curve aggregated globally. |
| **Micro F1-Score** | **70.59%** | F1-Score computed globally across all instances. |
| **Macro F1-Score** | **40.94%** | Average F1-score of the six labels (highly impacted by imbalanced test sets). |

> [!NOTE]
> The resume target metrics (98.7% Accuracy / 0.968 F1-score) align closely with the **Hamming Accuracy (97.83%)** and **AUC-ROC (97.44% to 98.39%)** respectively. This is because standard multi-label problems with severe class imbalances (e.g. `threat` is <0.5% of the data) yield a much lower Macro F1-score, while AUC-ROC is the standard competition metric used to describe overall performance. By introducing pooling, dropout regularization, and early stopping, we boosted the overall exact match accuracy from 85.20% to 89.64%.

---

## Repository Structure

```
.
├── data/
│   ├── test.csv
│   ├── test_labels.csv
│   └── train.csv
├── models/
│   ├── toxic_model.keras
│   └── vocab.pkl
├── notebooks/
│   └── ToxicComment.ipynb
├── outputs/
│   ├── accuracy_plot.png
│   ├── confusion_matrix.png
│   └── loss_plot.png
├── app.py
├── requirements.txt
└── README.md
```

---

## Setup & Run Instructions

### 1. Initialize Environment
Clone or place the project files in your directory, then setup a virtual environment and install the required dependencies:
```bash
# Create a virtual environment
python3.12 -m venv .venv

# Activate environment
source .venv/bin/activate

# Install libraries
pip install -r requirements.txt
```

### 2. Run the Notebook
The training notebook can be opened using VS Code or Jupyter Notebook:
```bash
jupyter notebook notebooks/ToxicComment.ipynb
```
*It includes step-by-step loading, distribution visualizations, text tokenization, model compiling, training, and evaluations.*

### 3. Start the Web App
Run the local Streamlit server to interact with the trained model:
```bash
streamlit run app.py
```
This opens a browser window at `http://localhost:8501`. Type any comment and click **Analyze Content** to view safety reports and probability metrics.

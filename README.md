# 🗣️ Word-Level Spoken Language Identification (LID): English vs. Hindi

## 📌 Project Overview
This repository contains a high-performance **Word-Level Spoken Language Identification (LID)** system designed to classify isolated spoken words as either **English** or **Hindi**. 

Identifying language at the word level—especially in bilingual, code-switched contexts—is a highly complex acoustic challenge due to the extreme brevity of the audio and the lack of long-term phonetic context. To solve this, this project bypasses traditional transcription and instead leverages **OpenAI's Whisper-large-v3** purely as a state-of-the-art acoustic feature extractor, passing dense embeddings into an optimized **Support Vector Machine (SVM)**.

## 🚀 Key Features & Engineering
* **Dynamic Audio Slicing:** A custom PyTorch and `librosa` processing pipeline that uses CSV timestamps to dynamically slice raw `.wav` files into isolated word segments in memory.
* **Mathematical Data Filtering:** Automatically calculates frame lengths and rejects micro-stutters (< 400 frames) or corrupted files during the data-loading phase, ensuring the model only learns from high-quality acoustic data.
* **Advanced Feature Pooling:** Extracts raw acoustic representations directly from Whisper's encoder hidden states. The pipeline calculates the **Mean, Standard Deviation, and Max-pooled embeddings** across the time dimension to create a rich, 3840-dimensional acoustic fingerprint for each word.
* **High-Efficiency Classification:** Scales the extracted features via `StandardScaler` and classifies them using an RBF-kernel SVM, bridging the gap between deep transformer representations and lightning-fast classical machine learning.

---

## 📊 Model Performance
The model was trained on ~30,000 samples and evaluated on a complex, unseen test dataset of over **8,500** adult and children speech samples.

* **Test Accuracy:** **86.92%**
* **Macro F1-Score:** **87%**

**Classification Report:**
| Language | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| **English** | 0.85 | 0.82 | 0.84 | 3,488 |
| **Hindi** | 0.88 | 0.90 | 0.89 | 5,051 |

**Advantage:** By using pre-extracted frozen embeddings, the SVM classification inference takes milliseconds, making it highly viable for rapid, real-world deployment compared to end-to-end deep learning inference.

---

## 🧠 The Math: Dimensionality Reduction via Pooling
Whisper's `last_hidden_state` outputs a 2D tensor representing features over time. Because an SVM requires a 1D vector, this pipeline collapses the time dimension using three statistical summaries:
1. **Mean Pooling:** Captures the global acoustic tone and continuous vibe of the word.
2. **Std Pooling (Variance):** Measures the dynamic pitch shifts and syllable complexity.
3. **Max Pooling:** Isolates the sharpest, most distinct phonetic events.



**Install dependencies**
Ensure you have Python 3.8+ installed.
pip install torch pandas numpy scikit-learn transformers datasets librosa tqdm


🧠 **Technical Architecture**
**Input**: Raw audio waveform (16kHz).

**Isolation**: Pandas and Librosa isolate the specific start_time and end_time of the target word.

**Extraction**: The segment is passed through openai/whisper-large-v3 (encoder only).

**Pooling**: The last_hidden_state tensor is collapsed using Mean, Std, and Max pooling to capture global acoustic traits, variance, and dominant phonetic features.

**Prediction**: The concatenated embedding is scaled and classified by the trained SVM.
# MisInfoX-MVP
# 🛡️ Multimodal Information Integrity Engine

> **Hackathon Track:** AI for Social Good / Information Security
> **Team:** Innox

## 🚨 The Problem
Fake news is no longer just text. "Cheap fakes" (real images out of context) and AI-generated disinformation have made traditional detection methods obsolete. We moved beyond simple binary classification to build a system that **verifies context**.

## 💡 Our Solution
An agentic, multimodal verification engine that analyzes **Text**, **Images**, and **Context** simultaneously.
- **Multimodal Analysis:** Uses **OpenAI CLIP** to verify if an image supports the headline.
- **Explainable AI (XAI):** Uses **LIME** to highlight *why* a story is suspicious (e.g., emotional triggers vs. factual claims).
- **Agentic Workflow:** Extracts claims and cross-references them with the **Google Fact Check API**.

## 🛠️ Tech Stack
- **AI/ML:** PyTorch, Hugging Face Transformers (RoBERTa), OpenAI CLIP.
- **Explainability:** LIME (Local Interpretable Model-agnostic Explanations).
- **Backend:** Python (Flask/FastAPI).
- **Frontend:** React + Vite (Chrome Extension).
- **Data:** Synthetic datasets generated via GPT-4 for real-time relevance.

## 🚀 How to Run

### Backend
```bash
cd backend
pip install -r requirements.txt
python app.py

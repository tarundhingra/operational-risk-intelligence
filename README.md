# Operational Risk Intelligence Assistant

A lightweight Retrieval-Augmented Generation (RAG) application built with **Google Gemini**, **NumPy**, **Pydantic**, **Streamlit**, and **DeepEval**. It answers operational risk and compliance questions strictly from uploaded policy documents, cites exact sources, abstains when evidence is missing, and evaluates RAG quality using DeepEval's `GeminiModel` judge.

## Project Structure

```text
operational-risk-assistant/
├── app.py                     # Streamlit UI + NumPy RAG pipeline
├── evaluation.py              # DeepEval 10-case RAG evaluation suite
├── requirements.txt           # Python dependencies
├── .env.example               # API key template
├── README.md                  # Setup & execution guide
└── policies/                  # Sample operational risk policies
    ├── operational_risk_policy.txt
    └── third_party_vendor_risk_policy.txt

## Deploy on Streamlit Community Cloud

1. Push this folder's contents to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the entry point.
3. Add your Gemini key under **App settings → Secrets**:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```

Never commit `.env` or `secrets.toml`. For local use, copy `.env.example` to `.env` and add your own key.

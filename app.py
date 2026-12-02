import os
import glob
from typing import List
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

# Ensure GOOGLE_API_KEY is available for DeepEval if only GEMINI_API_KEY is set
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

# Constants
GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
SIMILARITY_THRESHOLD = 0.45  # Abstain if best match is below this cosine similarity


# --- Pydantic Schema for Structured Output ---
class PolicyCitation(BaseModel):
    source_document: str = Field(description="Exact filename of the source policy document.")
    relevant_snippet: str = Field(description="Direct quote or concise excerpt supporting the answer.")


class RiskAssistantResponse(BaseModel):
    answer: str = Field(
        description=(
            "Clear, accurate answer grounded strictly in the provided policy context. "
            "If sufficient information is not present, explicitly state that the uploaded "
            "policy documents do not contain enough information to answer the question."
        )
    )
    is_supported: bool = Field(
        description="True if the policy context contains sufficient facts to answer; False if abstaining."
    )
    citations: List[PolicyCitation] = Field(
        default_factory=list,
        description="List of source documents and snippets used. Empty if abstaining."
    )


# --- Helper Functions ---
def get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment.")
    return genai.Client(api_key=api_key)


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Extracts plain text from PDF or TXT bytes."""
    if filename.lower().endswith(".pdf"):
        import io
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    return file_bytes.decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> List[str]:
    """Splits text into overlapping character chunks respecting word boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        if end < len(cleaned):
            # Avoid cutting words in half
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start:
                end = space_idx
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def embed_texts(client: genai.Client, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """Generates normalized NumPy embedding vectors using Gemini Embeddings."""
    if not texts:
        return np.array([])

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    vectors = np.array([emb.values for emb in result.embeddings], dtype=np.float32)
    # L2 normalize so dot product equals cosine similarity
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    return vectors / norms


class InMemoryVectorStore:
    """Simple NumPy-backed in-memory vector store."""

    def __init__(self):
        self.chunks: List[str] = []
        self.sources: List[str] = []
        self.embeddings: np.ndarray | None = None

    def add_document(self, client: genai.Client, filename: str, text: str) -> int:
        doc_chunks = chunk_text(text)
        if not doc_chunks:
            return 0

        new_embeddings = embed_texts(client, doc_chunks, task_type="RETRIEVAL_DOCUMENT")
        self.chunks.extend(doc_chunks)
        self.sources.extend([filename] * len(doc_chunks))

        if self.embeddings is None or self.embeddings.size == 0:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

        return len(doc_chunks)

    def retrieve(self, client: genai.Client, query: str, top_k: int = 3) -> List[dict]:
        """Returns the top-k most similar chunks using NumPy cosine similarity."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        query_vec = embed_texts(client, [query], task_type="RETRIEVAL_QUERY")[0]
        similarities = np.dot(self.embeddings, query_vec)
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "source": self.sources[idx],
                "text": self.chunks[idx],
                "score": float(similarities[idx]),
            })
        return results


def answer_risk_question(
    client: genai.Client,
    vector_store: InMemoryVectorStore,
    question: str,
    top_k: int = 3,
) -> tuple[RiskAssistantResponse, List[dict]]:
    """Retrieves top-k context and generates a strictly grounded Pydantic response."""
    retrieved = vector_store.retrieve(client, question, top_k=top_k)

    # Abstain early if no chunks exist or similarity is too low
    if not retrieved or retrieved[0]["score"] < SIMILARITY_THRESHOLD:
        return (
            RiskAssistantResponse(
                answer=(
                    "I cannot answer this question because the uploaded operational risk "
                    "and compliance policy documents do not contain sufficient supporting information."
                ),
                is_supported=False,
                citations=[],
            ),
            retrieved,
        )

    formatted_context = "\n\n".join(
        [
            f"[Document: {item['source']} | Relevance Score: {item['score']:.2f}]\n{item['text']}"
            for item in retrieved
        ]
    )

    system_instruction = (
        "You are an Operational Risk & Compliance Policy Assistant. "
        "Answer the user's question using ONLY the provided policy excerpts. "
        "Do not use outside knowledge, assumptions, or extrapolations. "
        "If the excerpts do not contain enough information to fully and accurately answer "
        "the question, set `is_supported` to False, leave `citations` empty, and state clearly "
        "that the policy documents do not provide sufficient information."
    )

    prompt = f"POLICY CONTEXT:\n{formatted_context}\n\nUSER QUESTION:\n{question}"

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            # thinking_config=types.ThinkingConfig(thinking_level="LOW"),
            response_mime_type="application/json",
            response_schema=RiskAssistantResponse,
        ),
    )

    structured_output = RiskAssistantResponse.model_validate_json(response.text)
    if not structured_output.is_supported:
        structured_output.citations = []

    return structured_output, retrieved


def load_sample_policies(client: genai.Client) -> InMemoryVectorStore:
    """Loads sample policies from the local ./policies directory."""
    store = InMemoryVectorStore()
    for path in sorted(glob.glob("policies/*.*")):
        if path.lower().endswith((".txt", ".pdf")):
            with open(path, "rb") as f:
                raw = f.read()
            text = extract_text_from_file(raw, os.path.basename(path))
            store.add_document(client, os.path.basename(path), text)
    return store


# --- Streamlit Application UI ---
def main():
    st.set_page_config(page_title="Operational Risk Intelligence Assistant", page_icon="🛡️", layout="wide")
    st.title("🛡️ Operational Risk Intelligence Assistant")
    st.caption("Grounded RAG Policy Assistant with Gemini Embeddings, NumPy Vector Search & DeepEval")

    try:
        client = get_genai_client()
    except ValueError as exc:
        st.error(f"Configuration Error: {exc} Please add your key to a `.env` file.")
        st.stop()

    # Initialize session state vector store with sample policies if available
    if "vector_store" not in st.session_state:
        with st.spinner("Loading default sample risk policies..."):
            st.session_state.vector_store = load_sample_policies(client)
            st.session_state.indexed_files = sorted(
                list(set(st.session_state.vector_store.sources))
            )

    tab1, tab2 = st.tabs(["💬 Ask Risk Assistant", "📊 Evaluation Dashboard"])

    # ================= TAB 1: ASK RISK ASSISTANT =================
    with tab1:
        col_left, col_right = st.columns([1, 2], gap="large")

        with col_left:
            st.subheader("1. Policy Knowledge Base")
            uploaded_files = st.file_uploader(
                "Upload Policy Documents (PDF or TXT)",
                type=["pdf", "txt"],
                accept_multiple_files=True,
            )

            if uploaded_files and st.button("Index Uploaded Documents", type="primary"):
                with st.spinner("Extracting text & generating Gemini embeddings..."):
                    added_chunks = 0
                    for up_file in uploaded_files:
                        if up_file.name not in st.session_state.indexed_files:
                            text = extract_text_from_file(up_file.read(), up_file.name)
                            count = st.session_state.vector_store.add_document(
                                client, up_file.name, text
                            )
                            if count > 0:
                                st.session_state.indexed_files.append(up_file.name)
                                added_chunks += count
                    st.success(f"Indexed {added_chunks} new policy chunks.")

            if st.button("Reset to Sample Policies"):
                with st.spinner("Reloading sample policies..."):
                    st.session_state.vector_store = load_sample_policies(client)
                    st.session_state.indexed_files = sorted(
                        list(set(st.session_state.vector_store.sources))
                    )
                st.info("Knowledge base reset to sample policies.")

            st.markdown("**Currently Indexed Documents:**")
            if st.session_state.indexed_files:
                for fname in st.session_state.indexed_files:
                    st.markdown(f"- `{fname}`")
                st.caption(f"Total indexed chunks: {len(st.session_state.vector_store.chunks)}")
            else:
                st.warning("No documents indexed yet. Upload PDF or TXT files above.")

        with col_right:
            st.subheader("2. Query Risk & Compliance Policies")
            sample_questions = [
                "What is the escalation timeline and financial threshold for a Tier 1 Critical Incident?",
                "What are the RTO and RPO requirements for critical business functions?",
                "How many days notice must a Critical vendor give before subcontracting data?",
                "What is our corporate travel reimbursement limit for international flights?",
            ]
            selected_sample = st.selectbox("Try a sample question (or type your own below):", [""] + sample_questions)
            user_question = st.text_input(
                "Enter your operational risk or compliance question:",
                value=selected_sample,
                placeholder="e.g., When must vendors return or destroy data after contract termination?",
            )

            if st.button("Ask Assistant", type="primary", disabled=not user_question.strip()):
                if len(st.session_state.vector_store.chunks) == 0:
                    st.warning("Please upload and index at least one policy document first.")
                else:
                    with st.spinner("Searching policies and generating grounded answer..."):
                        result, retrieved_chunks = answer_risk_question(
                            client, st.session_state.vector_store, user_question.strip(), top_k=3
                        )

                    st.markdown("### Generated Answer")
                    if result.is_supported:
                        st.success(result.answer)
                    else:
                        st.warning(result.answer)

                    st.markdown("### Source Citations")
                    if result.citations:
                        for idx, cite in enumerate(result.citations, start=1):
                            with st.expander(f"Citation {idx}: {cite.source_document}", expanded=True):
                                st.write(f"> \"{cite.relevant_snippet}\"")
                    else:
                        st.info("No supporting citations — assistant abstained due to insufficient policy coverage.")

                    with st.expander("View Top-3 Retrieved Chunks (Raw Vector Search)"):
                        for i, chunk in enumerate(retrieved_chunks, start=1):
                            st.markdown(f"**Rank {i} — `{chunk['source']}` (Similarity: `{chunk['score']:.3f}`)**")
                            st.caption(chunk["text"])

    # ================= TAB 2: EVALUATION DASHBOARD =================
    with tab2:
        st.subheader("DeepEval RAG Evaluation Suite (Gemini Judge)")
        st.markdown(
            "Evaluates the RAG pipeline across **10 test cases** using DeepEval's `GeminiModel` "
            "on four metrics: **Answer Relevancy**, **Faithfulness**, **Contextual Precision**, and **Contextual Recall**."
        )

        if st.button("Run DeepEval Evaluation (10 Test Cases)", type="primary"):
            from evaluation import run_deepeval_suite

            with st.spinner("Running live RAG queries and evaluating with DeepEval GeminiModel (this takes ~30–60s)..."):
                eval_summary = run_deepeval_suite()
                st.session_state.eval_summary = eval_summary

        if "eval_summary" in st.session_state:
            summary = st.session_state.eval_summary

            st.markdown("### Average Metric Scores")
            m_cols = st.columns(4)
            for idx, (metric_name, avg_score) in enumerate(summary["average_scores"].items()):
                m_cols[idx].metric(label=metric_name, value=f"{avg_score:.2f}")

            st.markdown("### Individual Test Case Results")
            df = pd.DataFrame(summary["rows"])
            st.dataframe(df, use_container_width=True)

            st.markdown("### Failed Test Cases & Failure Reasons")
            failed_rows = [r for r in summary["rows"] if not r["Overall Pass"]]
            if not failed_rows:
                st.success("All 10 test cases passed every DeepEval metric threshold!")
            else:
                st.error(f"{len(failed_rows)} test case(s) failed one or more metrics:")
                for item in failed_rows:
                    with st.expander(f"Test Case {item['Test ID']}: {item['Question']}", expanded=True):
                        st.markdown(f"**Actual Output:** {item['Actual Output']}")
                        st.markdown(f"**Expected Output:** {item['Expected Output']}")
                        st.markdown("**Failure Reasons:**")
                        st.write(item["Reasons"])


if __name__ == "__main__":
    main()
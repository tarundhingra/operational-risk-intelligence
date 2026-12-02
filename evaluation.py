import os
from typing import Dict, Any, List
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase

from app import get_genai_client, load_sample_policies, answer_risk_question

load_dotenv()

if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

EVAL_MODEL_ID = "gemini-3.5-flash-lite"

# 5 Ground-Truth Evaluation Scenarios covering both operational risk and vendor risk policies
EVALUATION_DATASET = [
    {
        "input": "Within how many hours of discovery must operational risk incidents be logged in the Enterprise Risk Portal?",
        "expected_output": "All operational risk incidents must be logged in the Enterprise Risk Portal within 24 hours of discovery.",
        "context": [
            "All operational risk incidents must be logged in the Enterprise Risk Portal within 24 hours of discovery."
        ],
    },
    {
        "input": "What defines a Tier 1 Critical Incident and who must be notified within 2 hours?",
        "expected_output": "A Tier 1 Critical Incident involves financial loss exceeding $250,000, regulatory breach, or customer data exposure, and must be escalated to the Chief Risk Officer (CRO) and Legal Counsel within 2 hours of detection.",
        "context": [
            "Tier 1 (Critical Incident): Any event causing financial loss exceeding $250,000, regulatory breach, or customer data exposure. Must be escalated to the Chief Risk Officer (CRO) and Legal Counsel within 2 hours of detection."
        ],
    },
    {
        "input": "What are the RTO and RPO requirements for critical business functions?",
        "expected_output": "Critical business functions must maintain a Recovery Time Objective (RTO) of no more than 4 hours and a Recovery Point Objective (RPO) of no more than 1 hour.",
        "context": [
            "Critical business functions must maintain a Recovery Time Objective (RTO) of no more than 4 hours and a Recovery Point Objective (RPO) of no more than 1 hour."
        ],
    },
    {
        "input": "What certifications and audits are required for Critical Vendors?",
        "expected_output": "Critical Vendors require annual SOC 2 Type II or ISO 27001 certification and an annual on-site or virtual security audit.",
        "context": [
            "Critical Vendors: Vendors with access to Restricted/Confidential customer data or whose failure halts core operations. Require annual SOC 2 Type II or ISO 27001 certification and an annual on-site or virtual security audit."
        ],
    },
    {
        "input": "Within how many days of contract termination must vendors destroy or return company data, and who must sign the Certificate of Destruction?",
        "expected_output": "Vendors must securely destroy or return all company data within 14 calendar days of contract expiration or termination and provide a Certificate of Destruction signed by their Chief Information Security Officer (CISO).",
        "context": [
            "Upon contract expiration or termination, vendors must securely destroy or return all company data within 14 calendar days and provide a signed Certificate of Destruction signed by their Chief Information Security Officer (CISO)."
        ],
    },
]


def build_gemini_judge() -> GeminiModel:
    """Configures Gemini 3.5 Flash-Lite as the evaluation judge using DeepEval's GeminiModel."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    return GeminiModel(
        model=EVAL_MODEL_ID,
        api_key=api_key,
        temperature=0,
    )


def run_deepeval_suite() -> Dict[str, Any]:
    """Executes the RAG pipeline on 5 test cases and evaluates them with DeepEval."""
    client = get_genai_client()
    vector_store = load_sample_policies(client)
    judge_model = build_gemini_judge()

    # Initialize the four required DeepEval RAG metrics
    answer_relevancy = AnswerRelevancyMetric(threshold=0.7, model=judge_model, include_reason=True)
    faithfulness = FaithfulnessMetric(threshold=0.7, model=judge_model, include_reason=True)
    contextual_precision = ContextualPrecisionMetric(threshold=0.7, model=judge_model, include_reason=True)
    contextual_recall = ContextualRecallMetric(threshold=0.7, model=judge_model, include_reason=True)

    metrics = [
        answer_relevancy,
        faithfulness,
        contextual_precision,
        contextual_recall,
    ]

    # Generate live RAG outputs and build LLMTestCase objects
    test_cases: List[LLMTestCase] = []
    for item in EVALUATION_DATASET:
        rag_response, retrieved_chunks = answer_risk_question(
            client, vector_store, item["input"], top_k=3
        )
        retrieval_context = [chunk["text"] for chunk in retrieved_chunks]

        test_cases.append(
            LLMTestCase(
                input=item["input"],
                actual_output=rag_response.answer,
                expected_output=item["expected_output"],
                retrieval_context=retrieval_context,
                context=item["context"],
            )
        )

    # Execute DeepEval's official evaluate() function
    eval_result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=True, max_concurrent=2),
        display_config=DisplayConfig(print_results=True, show_indicator=True),
    )

    # Parse actual DeepEval scores, pass/fail flags, and reasons
    rows = []
    metric_totals: Dict[str, List[float]] = {
        "Answer Relevancy": [],
        "Faithfulness": [],
        "Contextual Precision": [],
        "Contextual Recall": [],
    }

    for idx, test_res in enumerate(eval_result.test_results, start=1):
        scores_by_name = {}
        reasons = []

        for m_data in test_res.metrics_data:
            clean_name = m_data.name.replace(" Metric", "").strip()
            score_val = float(m_data.score) if m_data.score is not None else 0.0
            scores_by_name[clean_name] = score_val

            if clean_name in metric_totals:
                metric_totals[clean_name].append(score_val)

            status = "PASS" if m_data.success else "FAIL"
            reason_text = m_data.reason or "No reason provided."
            reasons.append(f"[{status}] {clean_name} ({score_val:.2f}): {reason_text}")

        rows.append({
            "Test ID": f"TC-{idx:02d}",
            "Question": test_res.input,
            "Actual Output": test_res.actual_output,
            "Expected Output": test_res.expected_output,
            "Answer Relevancy": round(scores_by_name.get("Answer Relevancy", 0.0), 3),
            "Faithfulness": round(scores_by_name.get("Faithfulness", 0.0), 3),
            "Contextual Precision": round(scores_by_name.get("Contextual Precision", 0.0), 3),
            "Contextual Recall": round(scores_by_name.get("Contextual Recall", 0.0), 3),
            "Overall Pass": bool(test_res.success),
            "Reasons": "\n\n".join(reasons),
        })

    average_scores = {
        name: (sum(vals) / len(vals) if vals else 0.0)
        for name, vals in metric_totals.items()
    }

    return {
        "average_scores": average_scores,
        "rows": rows,
    }


if __name__ == "__main__":
    summary = run_deepeval_suite()

    print("\n=== Average DeepEval Scores (5 Test Cases) ===")
    for metric_name, avg_score in summary["average_scores"].items():
        print(f"{metric_name}: {avg_score:.3f}")

    print("\n=== Individual Test Case Results ===")
    for row in summary["rows"]:
        status_label = "PASS" if row["Overall Pass"] else "FAIL"
        print(
            f"{row['Test ID']} [{status_label}] | "
            f"Rel: {row['Answer Relevancy']:.2f}, "
            f"Faith: {row['Faithfulness']:.2f}, "
            f"Prec: {row['Contextual Precision']:.2f}, "
            f"Rec: {row['Contextual Recall']:.2f}"
        )
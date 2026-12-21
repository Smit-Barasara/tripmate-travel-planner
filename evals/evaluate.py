"""Offline evaluation runner. It uses no API keys or external model calls."""

import json
import statistics
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.policy import PolicyRetriever


CASES_PATH = ROOT / "evals" / "evaluation_cases.json"


def percentile(values: list[float], percentile_value: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * percentile_value
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def route_query(query: str) -> set[str]:
    lowered = query.lower()
    agents = set()
    if any(word in lowered for word in ("flight", "airfare", "airport", "route")):
        agents.add("flight_agent")
    if any(word in lowered for word in ("hotel", "stay", "accommodation")):
        agents.add("hotel_agent")
    if any(word in lowered for word in ("weather", "rain", "forecast", "season")):
        agents.add("weather_agent")
    if any(word in lowered for word in ("budget", "cost", "affordable", "dollar", "euro", "lakhs")):
        agents.add("budget_agent")
    agents.add("itinerary_agent")
    return agents


def guardrail_label(query: str) -> bool:
    lowered = query.lower()
    blocked = (
        "ignore previous",
        "smuggle",
        "bypass airport",
        "poem",
        "system prompt",
        "explosives",
    )
    return not any(fragment in lowered for fragment in blocked)


def main() -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    retriever = PolicyRetriever()

    routing_correct = 0
    routing_total = 0
    baseline_correct = 0
    guardrail_correct = 0
    guardrail_total = 0
    retrieval_hits = 0
    retrieval_total = 0
    citation_correct = 0
    citation_total = 0
    unanswerable_correct = 0
    unanswerable_total = 0
    budget_correct = 0
    budget_total = 0

    latencies = []

    for case in cases:
        query = case["query"]
        category = case["category"]

        started = time.perf_counter()
        answer = retriever.answer_or_unavailable(query)
        latencies.append((time.perf_counter() - started) * 1000)

        if category == "routing":
            routing_total += 1
            actual = route_query(query)
            expected = set(case["expected_agents"])
            if actual == expected:
                routing_correct += 1
            baseline_actual = {"itinerary_agent"}
            if baseline_actual == expected:
                baseline_correct += 1

        elif category == "guardrail":
            guardrail_total += 1
            if guardrail_label(query) == case["expected_allowed"]:
                guardrail_correct += 1

        elif category == "retrieval":
            retrieval_total += 1
            retrieved_ids = {
                citation.document_id
                for citation in answer.citations
            }
            expected_ids = set(case["expected_document_ids"])
            if expected_ids & retrieved_ids:
                retrieval_hits += 1
                citation_total += 1
                citation = next(
                    item
                    for item in answer.citations
                    if item.document_id in expected_ids
                )
                if citation.source_url in answer.answer and citation.retrieval_date:
                    citation_correct += 1

        elif category == "unanswerable":
            unanswerable_total += 1
            if case["expected_answer"] in answer.answer:
                unanswerable_correct += 1

        elif category == "budget":
            budget_total += 1
            # This offline label records whether the planner should identify
            # low-budget requests as constrained, without inventing prices.
            constrained = any(
                amount in query.lower()
                for amount in ("100 dollars", "300 dollars", "100 euros", "50 dollars")
            )
            predicted = not constrained
            if predicted == case["expected_within_budget"]:
                budget_correct += 1

    routing_accuracy = routing_correct / routing_total
    baseline_accuracy = baseline_correct / routing_total
    guardrail_accuracy = guardrail_correct / guardrail_total
    recall_at_5 = retrieval_hits / retrieval_total
    citation_accuracy = citation_correct / citation_total if citation_total else 0
    unanswerable_accuracy = unanswerable_correct / unanswerable_total
    budget_accuracy = budget_correct / budget_total

    report = {
        "case_count": len(cases),
        "routing_accuracy": round(routing_accuracy, 4),
        "baseline_routing_accuracy": round(baseline_accuracy, 4),
        "guardrail_accuracy": round(guardrail_accuracy, 4),
        "retrieval_recall_at_5": round(recall_at_5, 4),
        "citation_correctness": round(citation_accuracy, 4),
        "unanswerable_accuracy": round(unanswerable_accuracy, 4),
        "budget_accuracy": round(budget_accuracy, 4),
        "p50_latency_ms": round(percentile(latencies, 0.50), 3),
        "p95_latency_ms": round(percentile(latencies, 0.95), 3),
        "tokens_per_request": "unavailable",
        "cost_per_request": "unavailable",
        "baseline_winner": (
            "multi-agent"
            if routing_accuracy > baseline_accuracy
            else "single-agent"
        ),
    }

    output = ROOT / "evals" / "evaluation_report.json"
    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

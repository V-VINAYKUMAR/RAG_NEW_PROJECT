"""
Evaluation pipeline.

Metrics implemented
-------------------
1. answer_rate        — fraction of questions the system answers (vs. "cannot answer")
2. citation_rate      — fraction of answers that include at least one [Source: ...] citation
3. avg_top1_similarity— average cosine similarity of the best-retrieved chunk per question
   (proxy for retrieval quality: higher = retriever found relevant content)
4. rouge_l (optional) — ROUGE-L F1 vs. reference answers, when a reference column exists

Usage:
    python main.py eval --questions questions.csv --output results.json
    CSV must have columns: id, question  (and optionally: reference_answer)
"""

import json
import re
import time
from pathlib import Path

import pandas as pd

from retriever import retrieve, is_answerable
from generator import generate_answer, CANNOT_ANSWER
from config import TOP_K, UNANSWERABLE_DISTANCE


def _rouge_l(hyp: str, ref: str) -> float:
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return scorer.score(ref, hyp)["rougeL"].fmeasure
    except Exception:
        return 0.0


def _has_citation(text: str) -> bool:
    return bool(re.search(r"\[Source:", text, re.IGNORECASE))


def evaluate(questions_file: str, output_file: str = "results.json", k: int = TOP_K) -> None:
    df = pd.read_csv(questions_file)

    # Normalise column names (case-insensitive)
    df.columns = [c.strip().lower() for c in df.columns]

    if "question" not in df.columns:
        raise ValueError("CSV must have a 'question' column.")

    id_col = "id" if "id" in df.columns else None
    ref_col = "reference_answer" if "reference_answer" in df.columns else (
              "answer" if "answer" in df.columns else None)

    records = []
    answered = 0
    cited = 0
    sim_sum = 0.0
    rouge_scores = []

    print(f"\nEvaluating {len(df)} questions …\n")

    for i, row in df.iterrows():
        qid = str(row[id_col]) if id_col else str(i)
        question = str(row["question"]).strip()

        # Retrieve
        chunks = retrieve(question, k=k)
        retrievable = is_answerable(chunks, threshold=UNANSWERABLE_DISTANCE)
        top_sim = chunks[0].similarity if chunks else 0.0
        sim_sum += top_sim

        # Generate
        if retrievable:
            ans_obj = generate_answer(question, chunks)
        else:
            from generator import Answer
            ans_obj = Answer(
                question=question,
                answer=CANNOT_ANSWER,
                sources=[],
                is_answerable=False,
                chunks_used=chunks,
            )

        if ans_obj.is_answerable:
            answered += 1
        if _has_citation(ans_obj.answer):
            cited += 1

        rouge = 0.0
        if ref_col and pd.notna(row.get(ref_col, float("nan"))):
            rouge = _rouge_l(ans_obj.answer, str(row[ref_col]))
            rouge_scores.append(rouge)

        record = {
            "id": qid,
            "question": question,
            "answer": ans_obj.answer,
            "sources": ans_obj.sources,
            "is_answerable": ans_obj.is_answerable,
            "top1_similarity": round(top_sim, 4),
        }
        if ref_col:
            record["rouge_l"] = round(rouge, 4)

        records.append(record)
        status = "✓" if ans_obj.is_answerable else "—"
        print(f"  [{status}] Q{qid}: sim={top_sim:.3f}  rouge_l={rouge:.3f}")

        time.sleep(0.5)   # stay within free-tier rate limit

    n = len(df)
    metrics = {
        "n_questions": n,
        "answer_rate": round(answered / n, 4),
        "citation_rate": round(cited / n, 4),
        "avg_top1_similarity": round(sim_sum / n, 4),
    }
    if rouge_scores:
        metrics["avg_rouge_l"] = round(sum(rouge_scores) / len(rouge_scores), 4)

    output = {"metrics": metrics, "results": records}
    Path(output_file).write_text(json.dumps(output, indent=2))

    print("\n── Evaluation Summary ──────────────────")
    for k_m, v in metrics.items():
        print(f"  {k_m:<26} {v}")
    print(f"\nFull results saved to: {output_file}")

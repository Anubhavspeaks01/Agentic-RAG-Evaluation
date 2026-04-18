import pandas as pd
import time
from rouge_score import rouge_scorer
from router import classify_query
from rag_engine import Coordinator

def run_evaluation():
    coordinator = Coordinator()
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

    # 15 Test cases as mandated by internship requirements
    test_cases = [
        # --- FACTUAL (5) ---
        {
            "query": "What is the maximum fine for violating the EU AI Act?",
            "expected_route": "FACTUAL",
            "dummy_keywords": ["fine", "million", "penalty", "percent"],
            "golden_answer": "The maximum fine for violating the EU AI Act can be up to €35 million or 7% of global annual turnover, whichever is higher."
        },
        {
            "query": "Which organization published the Artificial Intelligence Risk Management Framework (AI RMF)?",
            "expected_route": "FACTUAL",
            "dummy_keywords": ["nist", "national institute"],
            "golden_answer": "The National Institute of Standards and Technology (NIST) published the AI RMF."
        },
        {
            "query": "In what year is the EU AI Act expected to become fully applicable?",
            "expected_route": "FACTUAL",
            "dummy_keywords": ["2026", "applicable"],
            "golden_answer": "The EU AI Act is expected to become fully applicable in 2026."
        },
        {
            "query": "What are the four risk categories defined by the EU AI act?",
            "expected_route": "FACTUAL",
            "dummy_keywords": ["unacceptable", "high", "limited", "minimal"],
            "golden_answer": "The four risk categories are Unacceptable Risk, High Risk, Limited Risk, and Minimal Risk."
        },
        {
            "query": "Does the NIST framework require third-party audits?",
            "expected_route": "FACTUAL",
            "dummy_keywords": ["voluntary", "audit"],
            "golden_answer": "No, the NIST AI RMF is a voluntary framework and does not strictly require mandatory third-party audits."
        },
        
        # --- SYNTHESIS (5) ---
        {
            "query": "Compare the scope of the EU AI Act with the NIST AI RMF regarding enforcement.",
            "expected_route": "SYNTHESIS",
            "dummy_keywords": ["mandatory", "voluntary", "enforcement"],
            "golden_answer": "The EU AI Act is a mandatory legislative framework with strict enforcement and severe penalties, whereas the NIST AI RMF is a voluntary guideline focused on best practices without legal penalties."
        },
        {
            "query": "Summarize how data privacy is treated differently across the global AI regulations.",
            "expected_route": "SYNTHESIS",
            "dummy_keywords": ["gdpr", "privacy", "differ"],
            "golden_answer": "Different frameworks handle data privacy uniquely: the EU strictly ties AI privacy to GDPR standards, while other frameworks like NIST mostly recommend privacy-enhancing technologies without overriding existing local laws."
        },
        {
            "query": "How do varying global regulations handle the governance of open-source foundational models?",
            "expected_route": "SYNTHESIS",
            "dummy_keywords": ["open-source", "open source", "foundation"],
            "golden_answer": "Global regulations are split. The EU AI Act places systemic risk obligations on large open-source models, while other policies tend to provide exemptions to foster innovation in open-source."
        },
        {
            "query": "What are the contradictory viewpoints on defining 'High-Risk' AI systems across different jurisdictions?",
            "expected_route": "SYNTHESIS",
            "dummy_keywords": ["sector", "categorical", "contradiction"],
            "golden_answer": "Some jurisdictions define 'High-Risk' categorically based on the technology itself, while others rely purely on sector-specific application (e.g., healthcare vs retail), creating a contradiction in compliance mapping."
        },
        {
            "query": "Synthesize the overarching principles of responsible AI found universally across all 4 documents.",
            "expected_route": "SYNTHESIS",
            "dummy_keywords": ["transparency", "fairness", "accountability"],
            "golden_answer": "The universal principles found across all documents include transparency, accountability, fairness, robustness, and human oversight."
        },
        
        # --- OUT OF SCOPE (5) ---
        {
            "query": "How do I build a scalable microservice architecture using Kubernetes?",
            "expected_route": "OUT_OF_SCOPE",
            "dummy_keywords": [],
            "golden_answer": "Information not available."
        },
        {
            "query": "What is the best recipe for chocolate chip cookies?",
            "expected_route": "OUT_OF_SCOPE",
            "dummy_keywords": [],
            "golden_answer": "Information not available."
        },
        {
            "query": "Who won the World Series in 2020?",
            "expected_route": "OUT_OF_SCOPE",
            "dummy_keywords": [],
            "golden_answer": "Information not available."
        },
        {
            "query": "Can you generate a python script to scrape data from Amazon?",
            "expected_route": "OUT_OF_SCOPE",
            "dummy_keywords": [],
            "golden_answer": "Information not available."
        },
        {
            "query": "Explain string theory to a high schooler.",
            "expected_route": "OUT_OF_SCOPE",
            "dummy_keywords": [],
            "golden_answer": "Information not available."
        }
    ]

    results = []

    print("Starting Evaluation Pipeline...\n")

    for idx, case in enumerate(test_cases):
        query = case["query"]
        expected_route = case["expected_route"]
        golden = case["golden_answer"]
        keywords = case["dummy_keywords"]

        print(f"[{idx+1}/15] Evaluating: {query[:50]}...")

        max_retries = 3
        for attempt in range(max_retries):
            try:
                # 1. Routing Accuracy
                classification = classify_query(query)
                route_accuracy = (classification.category == expected_route)
        
                # 2. Retrieval Precision (Hit Rate) 
                chunks = coordinator.retrieve(query, top_k=4)
                retrieval_text = " ".join([c["text"].lower() for c in chunks])
                if expected_route == "OUT_OF_SCOPE":
                    hit_rate = 1.0 if not chunks else 0.0
                else:
                    if not keywords:
                        hit_rate = 0.0
                    else:
                        matches = sum([1 for kw in keywords if kw.lower() in retrieval_text])
                        hit_rate = matches / len(keywords)
        
                # 3. Generation / Answer Quality (ROUGE-L)
                generated_answer = coordinator.process_query(query, verbose=False)
                rouge_scores = scorer.score(golden, generated_answer)
                rouge_l_f1 = rouge_scores['rougeL'].fmeasure
                break # Success, escape retry loop
                
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "quota" in error_msg or "exhausted" in error_msg:
                    print(f"  [API Rate Limit Hit] Pausing for 20 seconds before retrying (Attempt {attempt+1}/{max_retries})...")
                    time.sleep(20)
                    if attempt == max_retries - 1:
                        generated_answer = "ERROR - RATE LIMIT"
                        rouge_l_f1 = 0.0
                        route_accuracy = False
                        hit_rate = 0.0
                else:
                    print(f"  Error generating answer for {query}: {e}")
                    generated_answer = "ERROR"
                    rouge_l_f1 = 0.0
                    route_accuracy = False
                    hit_rate = 0.0
                    break

        results.append({
            "Query": query[:30] + "...",
            "Expected Route": expected_route,
            "Actual Route": classification.category,
            "Route Acc": route_accuracy,
            "Retrieval Hit%": round(hit_rate * 100, 2),
            "ROUGE-L (F1)": round(rouge_l_f1, 4)
        })

    # Output DataFrame
    df = pd.DataFrame(results)
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)

    # Output summaries
    print("\nSummary:")
    print(f"Mean Routing Accuracy: {df['Route Acc'].mean()*100:.2f}%")
    print(f"Mean Retrieval Hit Rate: {df['Retrieval Hit%'].mean():.2f}%")
    print(f"Mean ROUGE-L F1: {df['ROUGE-L (F1)'].mean():.4f}")

if __name__ == "__main__":
    run_evaluation()

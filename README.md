#Video Link Drive : https://drive.google.com/file/d/1uQTksJph0JMuHMovg1A8syYwJvNoOnvW/view?usp=sharing

# Agentic RAG System for AI Regulation

This project implements an Agentic RAG system that evaluates queries across AI regulation documents. It leverages a rigorous functional approach, explicitly rejecting opaque `LangChain` agents in favor of a traceable, inspectable `Coordinator` pipeline.

## Setup Instructions

1. **Install Dependencies:**
   Ensure you have a Python virtual environment set up, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Provide Documents:**
   Place your 4 AI Regulation documents (PDF or TXT) into the `input_docs/` directory.

3. **Set your API Key:**
   ```bash
   export GEMINI_API_KEY="your-api-key"
   ```

4. **Run the Ingestion Pipeline:**
   ```bash
   python ingest.py
   ```
   *This uses FAISS to index the documents locally into `faiss_index/`.*

5. **Run the Evaluation Framework:**
   ```bash
   python evaluator.py
   ```
   *This will evaluate 15 test cases using the custom router and output a Pandas DataFrame with metrics including ROUGE-L.*

## Architecture & Justifications

### The Chunking Strategy
The ingestion pipeline utilizes a `RecursiveCharacterTextSplitter` with a `chunk_size` of 800 and a `chunk_overlap` of 100.

**Justification:** Regulatory texts often suffer from "imperfect formatting," such as erratic line breaks, nested lists, or misaligned OCR from PDFs. A chunk size of 800 characters guarantees that localized clauses (such as a specific penalty constraint) are kept together without diluting the semantic meaning with too much noise. The 100-character overlap prevents "mid-idea segmentation" that occurs across page breaks or paragraph transitions, preserving critical contextual pronouns referencing previous sentences.

### The Routing "Box" (Explicit Router)
The project strictly prohibits delegating abstract execution choices to an LLM (e.g., "You are an agent, what tool should you use?"). Instead, `router.py` implements a tightly bounded Routing Box using Pydantic structured output models mapping to OpenAI's native JSON schema parsing.

**Explanation:** The LLM operates under a restrictive System Prompt containing strict definitions for three explicitly defined categories: `FACTUAL`, `SYNTHESIS`, or `OUT_OF_SCOPE`. By forcing the model to generate a `reasoning` string *before* selecting the `category` enum, we enforce a Chain-of-Thought (CoT) process. This makes the logic completely **inspectable**. If a query misroutes, developers can read the `reasoning` string to debug the classification edge case, significantly improving system observability. We utilize the native `google-genai` SDK structured JSON outputs to perfectly cast this logic without relying on third-party abstractions.

## 3 Specific Failure Modes

Through architectural analysis, three potential failure modes have been identified in this Agentic RAG system:

1. **Semantic Overlap Between Synthesis and Factual Categories:**
   A query such as "What are the core differences in auditing requirements for high-risk systems?" might trigger a `FACTUAL` route if the router believes a single document explicitly answers it, or a `SYNTHESIS` route if it requires deducing the answer across multiple documents. If mistakenly routed to FACTUAL, the `Coordinator` only executes a narrow single-shot retrieval, leading to an incomplete answer that misses critical opposing regulations.

2. **Chunk Header Loss During Ingestion:**
   Due to the pure character-based splitting approach, isolated text chunks generated deep inside a sprawling 100-page regulatory document might lose their hierarchical context. For example, a chunk might just say "This system requires manual human oversight," but the parent section header ("Article 4: High-Risk AI Systems") was left behind in a previous chunk. This causes the RAG Engine to misattribute a fact to the wrong risk category.

3. **Multi-Hop Synthesis Contradiction Drift:**
   During the `SYNTHESIS` route, the engine retrieves chunks based on generated sub-queries to catch contradictions ("Source A says X while Source B says Y"). If different regulations use non-overlapping nomenclature (e.g., EU's "General Purpose AI" vs NIST's "Generative Foundation Model"), the vector semantic search might fail to retrieve the conflicting regulatory requirement entirely. As a result, the contradiction is never fed in the LLM context, causing the engine to fail to identify the discrepancy.

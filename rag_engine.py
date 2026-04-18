import os
import json
import faiss
import numpy as np
from google import genai
from google.genai import types
from router import classify_query
from dotenv import load_dotenv

load_dotenv()

client = genai.Client()
INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "gemini-embedding-001"

class Coordinator:
    """
    The main Coordinator agent handling the retrieval and generation path
    based on the structural routing logic. No LangChain agents here!
    """
    def __init__(self):
        self.index = None
        self.metadata = None
        self._load_index()

    def _load_index(self):
        index_file = os.path.join(INDEX_PATH, "vectorstore.index")
        meta_file = os.path.join(INDEX_PATH, "metadata.json")
        if os.path.exists(index_file) and os.path.exists(meta_file):
            self.index = faiss.read_index(index_file)
            with open(meta_file, "r") as f:
                self.metadata = json.load(f)
        else:
            print("Warning: FAISS index or metadata not found. Please run ingest.py first.")

    def _get_embeddings(self, text):
        response = client.models.embed_content(contents=text, model=EMBEDDING_MODEL)
        return np.array([response.embeddings[0].values], dtype=np.float32)

    def retrieve(self, query, top_k=4):
        if not self.index or not self.metadata:
            return []
        
        try:
            emb = self._get_embeddings(query)
            distances, indices = self.index.search(emb, top_k)
            
            results = []
            for idx in indices[0]:
                if idx != -1 and idx < len(self.metadata):
                    results.append(self.metadata[idx])
            return results
        except Exception as e:
            print(f"Retrieval error: {e}")
            return []

    def process_query(self, query, verbose=True):
        """
        The main pipeline.
        1. Classifies explicitly.
        2. Routes to the appropriate reasoning logic.
        """
        classification = classify_query(query)
        category = classification.category
        
        if verbose:
            print(f"\n[ROUTER -> {category}] Reasoning: {classification.reasoning}")

        if category == "OUT_OF_SCOPE":
            return self._handle_out_of_scope()
        elif category == "FACTUAL":
            return self._handle_factual(query)
        elif category == "SYNTHESIS":
            return self._handle_synthesis(query)
        else:
            return "Information not available."

    def _handle_out_of_scope(self):
        # Bypasses retrieval immediately
        return "Information not available."

    def _handle_factual(self, query):
        # Single-shot retrieval
        chunks = self.retrieve(query, top_k=3)
        context = "\n\n".join([f"Source: {c['source']}\n{c['text']}" for c in chunks])
        
        prompt = f"""
You are a factual AI policy assistant. Answer the following question accurately based ONLY on the provided context. 
If the context does not contain the answer, say exactly: "Information not available."

Context:
{context}

Question: {query}
"""
        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=f"System: {prompt}\nUser: {query}",
            config=types.GenerateContentConfig(temperature=0.0)
        )
        return response.text

    def _handle_synthesis(self, query):
        # Multi-query synthesis approach
        sub_queries = self._generate_subqueries(query)
        all_chunks = []
        seen_ids = set()
        
        queries_to_run = [query] + sub_queries
        for q in queries_to_run:
            chunks = self.retrieve(q, top_k=3)
            for c in chunks:
                if c["id"] not in seen_ids:
                    seen_ids.add(c["id"])
                    all_chunks.append(c)

        context = "\n\n".join([f"Source: {c['source']} (Chunk ID: {c['id']})\n{c['text']}" for c in all_chunks])
        
        prompt = f"""
You are an advanced AI policy analyst. Provide a comprehensive, synthesized answer to the query using ONLY the context provided.
IMPORTANT PRE-INSTRUCTION: 
If the retrieved chunks contain conflicting dates, contrasting regulatory requirements, or conflicting information, you MUST explicitly state and highlight the discrepancy. Use a format like: "Source A says X, while Source B says Y."

Context chunks:
{context}

Question: {query}
"""
        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=f"System: {prompt}\nUser: {query}",
            config=types.GenerateContentConfig(temperature=0.2)
        )
        return response.text

    def _generate_subqueries(self, query):
        prompt = f"Given the complex question: '{query}', generate two simpler, complementary sub-questions that would help gather comprehensive information from a knowledge base to answer it. Output exactly two questions separated by a newline, with no bullet points."
        try:
            response = client.models.generate_content(
                model="gemini-1.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0)
            )
            text = response.text.strip()
            # Clean up the output to get a clean list
            lines = [line.strip("- 1234567890.*") for line in text.split('\n') if line.strip()]
            return lines[:2]
        except Exception:
            return []

if __name__ == "__main__":
    coordinator = Coordinator()
    
    test_queries = [
        "What does the EU AI Act say about high-risk models compared to the NIST RMF?", # Synthesis
        "Does the text mention the penalty for GDPR?", # Factual
        "Give me a recipe for cookies." # Out of Scope
    ]
    
    for q in test_queries:
        print(f"Prompt: {q}")
        reply = coordinator.process_query(q)
        print(f"Answer: {reply}\n{'-'*60}")

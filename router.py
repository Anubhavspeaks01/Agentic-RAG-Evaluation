from pydantic import BaseModel, Field
from enum import Enum
from google import genai
from google.genai import types
import json
from dotenv import load_dotenv

load_dotenv()

client = genai.Client()

class Category(str, Enum):
    FACTUAL = "FACTUAL"
    SYNTHESIS = "SYNTHESIS"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"

class QueryClassification(BaseModel):
    reasoning: str = Field(description="Step-by-step reasoning for why the query belongs in the selected category.")
    category: Category = Field(
        description="The classification category of the query."
    )

def classify_query(query: str) -> QueryClassification:
    """
    Classifies a query logically instead of relying on opaque LLM choice.
    Returns a structured Pydantic object ensuring inspectable routing.
    """
    system_prompt = """
You are an intelligent query routing assistant designed to classify user queries about AI Regulation.
Your task is to analyze the query and classify it into exactly one of the following categories:

1. FACTUAL: The query asks for a single, specific piece of information, definition, or a clear fact that is likely found in a highly localized text region. 
   Examples: "When was the EU AI Act passed?" or "What is the definition of high-risk AI in the framework?"

2. SYNTHESIS: The query asks for comparisons, contrasts, policy trends, summaries across multiple topics, or requests answering overarching questions that span multiple different sub-topics or documents. 
   Examples: "How do the EU AI Act and NIST AI RMF differ on data privacy?" or "Summarize the common principles for foundation models across regulations."

3. OUT_OF_SCOPE: The query is unrelated to AI regulation, policy, or the overarching context of our knowledge base. 
   Examples: "How do I bake a cake?" or "Give me python code to build an LLM."

You must output a JSON object containing a "reasoning" string detailing your deductive logic based on the definitions above, and then select the exact "category".
"""

    # Using the native GenAI SDK for Gemini Structured Outputs
    completion = client.models.generate_content(
        model="gemini-1.5-flash",
        contents=query,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=QueryClassification,
            temperature=0.0,
        )
    )
    
    return completion.parsed

if __name__ == "__main__":
    # Quick functional test for inspectability
    test_queries = [
        "What is the maximum fine for violating the EU AI Act?", 
        "Compare the risk classification frameworks between the EU AI Act and the NIST RMF.", 
        "Where can I buy a cheap laptop?",
        "How do regulations across different countries handle general purpose AI models?"
    ]
    
    print("Testing Explicit Router Logic:\n")
    for q in test_queries:
        res = classify_query(q)
        print(f"Query: {q}")
        print(f"Reasoning: {res.reasoning}")
        print(f"Category: {res.category}\n" + "-"*50)

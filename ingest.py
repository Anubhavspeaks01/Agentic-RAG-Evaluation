import os
import glob
import json
import faiss
import numpy as np
from google import genai
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# Assume GEMINI_API_KEY is available in the environment
client = genai.Client()

INPUT_DIR = "input_docs"
INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "gemini-embedding-001"

def extract_text(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    text = ""
    if ext == ".txt":
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
    elif ext == ".pdf":
        try:
            with open(filepath, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
    return text

def chunk_texts(docs):
    """
    Applies the RecursiveCharacterTextSplitter to handling imperfect formatting,
    with overlap to prevent mid-idea splits.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    
    chunks_with_metadata = []
    chunk_id = 0
    for doc in docs:
        chunks = splitter.split_text(doc["content"])
        for chunk in chunks:
            if chunk.strip():
                chunks_with_metadata.append({
                    "id": chunk_id,
                    "source": doc["source"],
                    "text": chunk.strip()
                })
                chunk_id += 1
    return chunks_with_metadata

def main():
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        print(f"Created '{INPUT_DIR}'. Please put your 4 AI regulation documents in there and re-run.")
        return
        
    filepaths = glob.glob(os.path.join(INPUT_DIR, "*"))
    files = [f for f in filepaths if os.path.isfile(f) and not f.startswith('.')]
    
    if not files:
        print(f"No documents found in '{INPUT_DIR}'")
        return
        
    print(f"Found {len(files)} files. Extracting text...")
    
    docs = []
    for fp in files:
        content = extract_text(fp)
        if content:
            docs.append({"source": os.path.basename(fp), "content": content})
            
    print("Splitting text into chunks (Chunk Size=800, Overlap=100)...")
    chunks = chunk_texts(docs)
    
    if not chunks:
        print("No text chunks generated.")
        return
        
    print(f"Generated {len(chunks)} chunks. Initiating Embedding generation via Gemini...")
    
    texts_to_embed = [c["text"] for c in chunks]
    
    # Process embeddings in batches to respect API limits if necessary
    batch_size = 100
    embeddings = []
    try:
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i+batch_size]
            response = client.models.embed_content(model=EMBEDDING_MODEL, contents=batch)
            embeddings.extend([item.values for item in response.embeddings])
    except Exception as e:
        print(f"Error during embedding generation: {e}")
        return
        
    print("Building FAISS Vector Index...")
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    
    embeddings_matrix = np.array(embeddings, dtype=np.float32)
    index.add(embeddings_matrix)
    
    if not os.path.exists(INDEX_PATH):
        os.makedirs(INDEX_PATH)
        
    faiss.write_index(index, os.path.join(INDEX_PATH, "vectorstore.index"))
    
    with open(os.path.join(INDEX_PATH, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=4)
        
    print("Ingestion complete!")

if __name__ == "__main__":
    main()

import fitz  # PyMuPDF
import chromadb
import pandas as pd
# You will need to install langchain-community, sentence-transformers, and torch
# pip install langchain-community sentence-transformers torch pandas
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
import base64
import requests
import asyncio
import aiohttp
from dotenv import load_dotenv
from uuid import uuid4

# --- Configuration ---
# Load environment variables from a .env file
load_dotenv()
API_KEY = os.getenv("BEARER_TOKEN")
if not API_KEY:
    raise ValueError("BEARER_TOKEN not found in .env file. Please add it.")

# API endpoints for OLA Krutrim
LLM_URL = 'https://cloud.olakrutrim.com/v1/chat/completions'

# Headers for API requests
HEADERS = {
    'Content-Type': 'application/json',
    'Authorization': f'{API_KEY}'
}

# Data and DB Configuration
DATA_DIR = "data/"
CHROMA_PERSIST_DIR = "chroma_db_multimodal"
CHROMA_COLLECTION_NAME = "multimodal_rag"

# --- Helper Functions ---

def pdf_to_images(pdf_path):
    """Converts each page of a PDF into a list of PyMuPDF Pixmap objects."""
    try:
        doc = fitz.open(pdf_path)
        images = [page.get_pixmap() for page in doc]
        doc.close()
        print(f"Successfully converted {len(images)} pages from '{os.path.basename(pdf_path)}' to images.")
        return images
    except Exception as e:
        print(f"Error opening or processing PDF '{pdf_path}': {e}")
        return []

def image_to_base64(pixmap):
    """Converts a PyMuPDF Pixmap object to a base64 encoded string."""
    img_bytes = pixmap.tobytes("png")
    return base64.b64encode(img_bytes).decode('utf-8')

async def get_image_description(session, base64_image, page_num, filename):
    """Asynchronously gets a description for a single image from a PDF page."""
    payload = {
        "model": "Gemma-3-27B-IT", "messages": [{"role": "user", "content": [
            {"type": "text", "text": """Extract all readable text from the provided image. If no text is present or the text is illegible, 
             describe the image. Pay special attention to flowcharts and tables, providing a detailed description 
             of their content, structure, and relationships. Maintain the original formatting like paragraphs 
             and lists in the output. Do not include any conversational text."""},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
        ]}]}
    try:
        async with session.post(LLM_URL, headers=HEADERS, json=payload, timeout=300) as response:
            if response.status == 200:
                result = await response.json()
                description = result.get('choices', [{}])[0].get('message', {}).get('content', '')
                print(f"Successfully processed page {page_num} of {filename}.")
                return {"page_num": page_num, "description": description.strip(), "image_base64": base64_image, "file_name": filename}
            else:
                print(f"Error describing page {page_num} of {filename}: HTTP {response.status} - {await response.text()}")
                return None
    except Exception as e:
        print(f"An exception occurred while processing page {page_num} of {filename}: {e}")
        return None

async def process_pdf_file(pdf_path):
    """Processes a single PDF file into a list of page chunks."""
    images = pdf_to_images(pdf_path)
    if not images:
        return []
    
    filename = os.path.basename(pdf_path)
    async with aiohttp.ClientSession() as session:
        tasks = [get_image_description(session, image_to_base64(pix), i + 1, filename) for i, pix in enumerate(images)]
        results = await asyncio.gather(*tasks)
    return [res for res in results if res]

def process_csv_file(csv_path):
    """Processes a single CSV file into one chunk."""
    try:
        df = pd.read_csv(csv_path)
        csv_content = df.to_string()
        filename = os.path.basename(csv_path)
        print(f"Successfully processed CSV file: {filename}")
        return {"description": csv_content, "file_name": filename}
    except Exception as e:
        print(f"Error reading or processing CSV '{csv_path}': {e}")
        return None

def setup_chroma_db(chunks, embedder):
    """Sets up ChromaDB and adds all processed chunks."""
    print("\nSetting up ChromaDB with HuggingFace embeddings...")
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)

    documents = [chunk['description'] for chunk in chunks]
    metadatas = []
    for chunk in chunks:
        meta = {"file_name": chunk["file_name"]}
        if "page_num" in chunk:
            meta["page_num"] = chunk["page_num"]
        if "image_base64" in chunk:
            meta["image_base64"] = chunk["image_base64"]
        metadatas.append(meta)
    
    ids = [str(uuid4()) for _ in chunks]

    print(f"Generating embeddings for {len(documents)} documents. This may take a while...")
    embeddings = embedder.embed_documents(documents)
    print("Embedding generation complete.")

    collection.add(embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids)
    print(f"Successfully added {len(documents)} documents to Chroma collection '{CHROMA_COLLECTION_NAME}'.")
    return collection

async def rewrite_query(user_query):
    """Rewrites the user's query to be more semantically meaningful."""
    print("Rewriting user query...")
    prompt = f"""A user has provided the following query for a document search. The documents are related to healthcare.
    Your task is to rewrite the query to be more semantically meaningful and expand any abbreviations. 
    For example, if the user asks about 'managing high sugar', rewrite it to 'management of hyperglycemia or high blood sugar levels' 
    or if the user writes 'IFA' in the input, expand it as 'Iron and Folic acid (IFA)' i.e keep the abbreviation as well in brackets.
    Original Query: "{user_query}"
    Rewrite the query to be more specific and clear for a vector database search. Return ONLY the rewritten query."""
    payload = {"model": "Gemma-3-27B-IT", "messages": [{"role": "user", "content": prompt}]}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(LLM_URL, headers=HEADERS, json=payload, timeout=60) as response:
                if response.status == 200:
                    result = await response.json()
                    rewritten = result.get('choices', [{}])[0].get('message', {}).get('content', '').strip()
                    print(f"Rewritten query: {rewritten}")
                    return rewritten
                else:
                    print(f"Error rewriting query: HTTP {response.status} - {await response.text()}")
                    return user_query
    except Exception as e:
        print(f"An exception occurred during query rewriting: {e}")
        return user_query

async def get_answer_from_context(session, payload, source_name):
    """Helper function to get an answer from the LLM for a single context (image or text)."""
    try:
        async with session.post(LLM_URL, headers=HEADERS, json=payload, timeout=300) as response:
            if response.status == 200:
                result = await response.json()
                content = result.get('choices', [{}])[0].get('message', {}).get('content', '')
                return f"Insight from {source_name}:\n{content.strip()}"
            else:
                error_text = await response.text()
                return f"Insight from {source_name}: Could not get a specific answer (HTTP {response.status} - {error_text})."
    except Exception as e:
        return f"Insight from {source_name}: An error occurred ({e})."

async def answer_query_with_rag(query, collection, embedder, k=5):
    """Performs RAG to answer a user query, handling both PDF and CSV sources."""
    print(f"\nPerforming RAG for query: '{query}'")
    query_embedding = embedder.embed_query(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=k, include=["metadatas", "documents"])

    retrieved_metadatas = results['metadatas'][0]
    retrieved_documents = results['documents'][0]
    if not retrieved_metadatas:
        return "I could not find any relevant information in the document to answer your question."

    print(f"Retrieved {len(retrieved_metadatas)} relevant chunk(s). This next step may take a few minutes...")

    async with aiohttp.ClientSession() as session:
        tasks = []
        for i, meta in enumerate(retrieved_metadatas):
            filename = meta['file_name']
            
            # Check if it's a PDF page chunk
            if 'page_num' in meta:
                page_num = meta['page_num']
                source_name = f"{filename}_page_{page_num}"
                base64_image = meta['image_base64']
                prompt = f"""Based on the content of this image (from {source_name}), assess its relevancy to the following question: '{query}'
                If the question is answerable from the given context, formulate a proper and detailed answer.
                If the context is irrelevant, state that it does not provide sufficient information."""
                payload = {"model": "Gemma-3-27B-IT", "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                ]}]}
            # Else, it's a CSV chunk
            else:
                source_name = filename
                csv_content = retrieved_documents[i]
                prompt = f"""Based on the content of this CSV file ({source_name}), assess its relevancy to the following question: '{query}'
                The following is the content of the CSV file:\n\n{csv_content}\n\n
                If the question is answerable from the given context, formulate a proper and detailed answer.
                If the context is irrelevant, state that it does not provide sufficient information."""
                payload = {"model": "Gemma-3-27B-IT", "messages": [{"role": "user", "content": prompt}]}
            
            tasks.append(get_answer_from_context(session, payload, source_name))

        contextual_answers = await asyncio.gather(*tasks)

    combined_context = "\n\n---\n\n".join(contextual_answers)
    final_prompt = f"""You are a helpful assistant. You have been provided with context from several sources (PDF pages and CSV files). 
    Synthesize this information to provide a comprehensive answer to the user's original query. 
    At the end of your final answer, you MUST provide the sources you used in the format: (Source: <source_name_1>, <source_name_2>, ...).
    \n\nUser Query: {query}
    \n\nContext from Document Pages:\n{combined_context}
    \n\nFinal Answer:"""

    print("Generating final answer...")
    final_payload = {"model": "Gemma-3-27B-IT", "messages": [{"role": "user", "content": final_prompt}]}
    response = requests.post(LLM_URL, headers=HEADERS, json=final_payload)
    if response.status_code == 200:
        return response.json()['choices'][0]['message']['content']
    else:
        return "Sorry, I was unable to synthesize a final answer."

# --- Main Execution ---

async def main():
    """Main function to run the entire multimodal RAG workflow."""
    print("Initializing HuggingFace embedding model...")
    embedder = HuggingFaceEmbeddings(
        model_name='pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb',
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': False}
    )
    print("Embedding model loaded.")

    if not os.path.exists(CHROMA_PERSIST_DIR):
        print(f"No existing database found at '{CHROMA_PERSIST_DIR}'. Starting ingestion process.")
        
        if not os.path.exists(DATA_DIR):
            print(f"Error: Data directory '{DATA_DIR}' not found. Please create it and add your files.")
            return

        all_chunks = []
        pdf_files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.lower().endswith('.pdf')]
        csv_files = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.lower().endswith('.csv')]

        # Process PDFs
        for pdf_path in pdf_files:
            pdf_chunks = await process_pdf_file(pdf_path)
            all_chunks.extend(pdf_chunks)
        
        # Process CSVs
        for csv_path in csv_files:
            csv_chunk = process_csv_file(csv_path)
            if csv_chunk:
                all_chunks.append(csv_chunk)

        if not all_chunks:
            print("No valid documents to process. Exiting.")
            return
            
        collection = setup_chroma_db(all_chunks, embedder)
    else:
        print(f"Found existing database at '{CHROMA_PERSIST_DIR}'. Loading collection.")
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        collection = client.get_collection(name=CHROMA_COLLECTION_NAME)
        print("Collection loaded successfully.")

    while True:
        try:
            user_query = input("\nEnter your query (or type 'exit' to quit): ")
            if user_query.lower() == 'exit':
                break
            
            rewritten_query = await rewrite_query(user_query)
            final_answer = await answer_query_with_rag(rewritten_query, collection, embedder, k=5)
            print("\n--- Final Answer ---")
            print(final_answer)
            print("--------------------\n")
        except KeyboardInterrupt:
            print("\nProcess interrupted by user. Exiting...")
            break

if __name__ == "__main__":
    asyncio.run(main())

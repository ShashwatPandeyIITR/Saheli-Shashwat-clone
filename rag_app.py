import requests
import logging 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv
log = logging.getLogger("SAHELI")


model_name = 'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb'
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': False}
hf_embedder = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

load_dotenv()

API_URL = "https://cloud.olakrutrim.com/v1/chat/completions"
MODEL_ID = "Llama-4-Maverick-17B-128E-Instruct"
BEARER_TOKEN = os.getenv("BEARER_TOKEN")

persist_directory = "./chroma_db"

# To load the existing vector store without re-embedding everything:
loaded_vector_store = Chroma(
    persist_directory=persist_directory,
    embedding_function=hf_embedder,
    collection_name="example_collection"
)

query = input("Please enter your query: ")
retrieved_context = loaded_vector_store.similarity_search(query, k=3)


full_prompt = f"""
Answer the query based on the retrieved context: 
Query: {query}
Context: {retrieved_context}
"""

payload = {
"model": MODEL_ID,
"messages": [
    {
        "role": "user",
        "content": full_prompt,   # plain text only
    }
],
"temperature": 0.2
}

headers = {
    "Authorization": f"Bearer {BEARER_TOKEN}",   # <-- Bearer prefix required
"Content-Type": "application/json",
}

log.info("payload is ", payload)

#print ("payload is ", payload)
try:
    
    r = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    r.raise_for_status()                      # will raise for 4xx / 5xx
except requests.HTTPError as e:
    log.error("Krutrim API returned an error", exc_info=e)

log.info("fetching reply from the API")
assistant_reply = r.json()["choices"][0]["message"]["content"].strip()
log.info("reply fetched from the API")
print(assistant_reply)


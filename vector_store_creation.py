# pip install langchain-huggingface
# pip install pdfplumber
# pip install -qU langchain-text-splitters
# pip install langchain-community
# pip install -qU "langchain-chroma>=0.1.2"
# pip install sentence-transformers


#
# pip install langchain-huggingface pdfplumber langchain-text-splitters langchain-community "langchain-chroma>=0.1.2" sentence-transformers
# You will also need unstructured and its dependencies for the Excel loader:
# pip install "unstructured[xlsx]"

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PDFPlumberLoader, UnstructuredExcelLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata # Import the filter function

# --- 1. DEFINE PATHS ---
# TODO: Fill in the path to your data folder
data_path = "./data" # e.g., "./data"

# Construct full paths to the files
pdf_path = os.path.join(data_path, "JobAid.pdf")
excel_path = os.path.join(data_path, "STP_V2_anemia.xlsx")
persist_directory = "./chroma_db"


# --- 2. CONFIGURE EMBEDDING MODEL ---
model_name = 'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb'
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': False}
hf_embedder = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)
print("Embedding model loaded.")


# --- 3. LOAD ALL DOCUMENTS ---
# Load the PDF file
print(f"Loading PDF from: {pdf_path}")
pdf_loader = PDFPlumberLoader(pdf_path)
pdf_docs = pdf_loader.load()
print(f"Loaded {len(pdf_docs)} document(s) from the PDF.")

# Load the Excel file (both sheets will be loaded automatically)
print(f"Loading Excel from: {excel_path}")
# We use UnstructuredExcelLoader which can read both sheets.
excel_loader = UnstructuredExcelLoader(excel_path, mode="elements")
excel_docs = excel_loader.load()
print(f"Loaded {len(excel_docs)} document(s) from the Excel file.")

# Combine documents from all sources
all_docs = pdf_docs + excel_docs
print(f"Total documents to process: {len(all_docs)}")


# --- 4. FILTER METADATA ---
# This is the new step to fix the error. It removes complex metadata types.
print("Filtering complex metadata from documents...")
filtered_docs = filter_complex_metadata(all_docs)


# --- 5. SPLIT DOCUMENTS INTO CHUNKS ---
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1024,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

chunks = text_splitter.split_documents(filtered_docs) # Use the filtered documents
print(f"Total chunks created: {len(chunks)}")


# --- 6. CREATE AND PERSIST THE VECTOR STORE ---
print("Creating and persisting Chroma vector store...")
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=hf_embedder,
    persist_directory=persist_directory,
    collection_name="example_collection" # This collection name is important for loading later
)

print("Chroma vector store created and data persisted locally.")


# --- 7. TEST THE VECTOR STORE WITH A SIMILARITY SEARCH ---
print("\n--- Performing a similarity search to test the vector store ---")
query = "What is the goal of anemia mukt bharat?"
print(f"Query: '{query}'")

results = vector_store.similarity_search(query, k=3)

print("\nTop 3 relevant chunks found:")
for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(f"Content (first 150 chars):\n{doc.page_content[:150]}...")
    print(f"Metadata: {doc.metadata}")

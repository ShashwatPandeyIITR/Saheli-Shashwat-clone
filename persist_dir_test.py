
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PDFPlumberLoader
from langchain.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

persist_directory = "./chroma_db"

model_name = 'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb'
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': False}
hf_embedder = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

# To load the existing vector store without re-embedding everything:
loaded_vector_store = Chroma(
    persist_directory=persist_directory,
    embedding_function=hf_embedder,
    collection_name="example_collection"
)

query = input("Please enter your query: ")
retrieved_context = loaded_vector_store.similarity_search(query, k=3)

for i, doc in enumerate(retrieved_context):
    print(f"\n--- Result {i+1} ---")
    print(f"Content:\n{doc.page_content}\n---")
    print(f"Metadata: {doc.metadata}")
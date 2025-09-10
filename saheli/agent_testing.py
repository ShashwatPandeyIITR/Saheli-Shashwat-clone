import pandas as pd
from typing import List
import os
from dotenv import load_dotenv
from collections import defaultdict

# --- Your Setup (Copied from your code) ---
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PDFPlumberLoader, UnstructuredExcelLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# --- FIX: Import the metadata filter ---
from langchain_community.vectorstores.utils import filter_complex_metadata

# --- 1. SETUP: LLM and Embeddings ---
print("Setting up LLM and Embeddings...")
LLM_API_URL = "https://cloud.olakrutrim.com/v1"
MODEL_ID = "DeepSeek-R1"
BEARER_TOKEN = os.getenv("BEARER_TOKEN")

llm = ChatOpenAI(
    model=MODEL_ID,
    openai_api_base=LLM_API_URL,
    openai_api_key=BEARER_TOKEN,
    temperature=0
)

model_name = 'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb'
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': False}
embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)
print("Setup complete.")

# --- 2. Function to Create Retrievers ---
def create_retriever(docs: List, collection_name: str, embedding_function):
    """Creates a Chroma vector store and retriever for a given list of documents."""
    
    # --- FIX APPLIED HERE ---
    # ChromaDB only accepts simple data types (str, int, float, bool) for metadata.
    # This function removes any metadata fields with complex types like lists or dicts.
    filtered_docs = filter_complex_metadata(docs)
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=200)
    # Use the filtered docs for splitting
    splits = text_splitter.split_documents(filtered_docs)
    
    # Ensure collection name is valid for Chroma
    safe_collection_name = "".join(c for c in collection_name if c.isalnum() or c in ['_', '-']).strip()
    if not safe_collection_name:
        safe_collection_name = "default_collection"
        
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embedding_function, 
        collection_name=safe_collection_name
    )
    return vectorstore.as_retriever()

# --- 3. LOAD DATA AND CREATE TOOLS ---
print("\nLoading data and creating retriever tools...")
tools = []

# --- PDF Tool ---
print("Loading PDF: ./data/toolkit.pdf")
pdf_loader = PDFPlumberLoader("./data/toolkit.pdf")
pdf_docs = pdf_loader.load()
pdf_retriever = create_retriever(pdf_docs, "toolkit_pdf", embeddings)
tools.append(
    create_retriever_tool(
        pdf_retriever,
        "anemia_toolkit_pdf",
        "Useful for answering general questions from the Anemia Toolkit PDF document.",
    )
)
print("PDF tool 'anemia_toolkit_pdf' created.")

# --- Excel Tools (One per sheet) ---
print("Loading Excel: ./data/STP_V2_anemia.xlsx")
# Use "elements" mode to get rich metadata, including page_name
xls_loader = UnstructuredExcelLoader("./data/STP_V2_anemia.xlsx", mode="elements")
excel_docs = xls_loader.load()

# ** Group documents by sheet name (`page_name`) **
docs_by_sheet = defaultdict(list)
for doc in excel_docs:
    sheet_name = doc.metadata.get("page_name")
    if sheet_name:
        docs_by_sheet[sheet_name].append(doc)

# Create a retriever and a tool for each sheet
for sheet_name, sheet_docs in docs_by_sheet.items():
    print(f"Creating tool for Excel sheet: '{sheet_name}'")
    sheet_retriever = create_retriever(sheet_docs, f"excel_{sheet_name}", embeddings)
    
    # Create a descriptive tool name and description
    tool_name = f"anemia_data_{sheet_name.replace('_', '')}"
    tool_description = f"Useful for answering questions related to the '{sheet_name}' sheet in the Excel file. This sheet contains data on {sheet_name.replace('_', ' ')}."
    
    tools.append(
        create_retriever_tool(
            sheet_retriever,
            tool_name,
            tool_description
        )
    )
    print(f"Excel tool '{tool_name}' created.")

print("\nAll tools created successfully:")
for tool in tools:
    print(f"- {tool.name}: {tool.description}")

# --- 4. CREATE AND RUN THE AGENT ---
AGENT_SYSTEM_PROMPT = """
You are a helpful assistant specializing in anemia treatment protocols.
Respond to the user's request by finding the most relevant information using the available tools.
Be clear and concise in your answers.
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", AGENT_SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ]
)

agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

print("\nAgent created. Ready to answer questions.")

# --- 5. TEST THE ROUTING LOGIC ---
print("\n--- Testing the Router ---")

# Question for the PDF
while True:
    try:
        query = input("Enter your query (or type 'exit' to quit): ")
        if query.lower() == 'exit':
            break
        response = agent_executor.invoke({"input": query})
        print("\nFinal Answer:", response["output"])
    except Exception as e:
        print(f"\nAn error occurred: {e}")


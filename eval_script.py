import requests
import os
from dotenv import load_dotenv
import base64
import pandas as pd
from tqdm import tqdm

# --- RAG & LLM Libraries ---
# Make sure to have these installed:
# pip install requests python-dotenv langchain-huggingface langchain-chroma pandas openpyxl tqdm
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --- Load Environment Variables ---
load_dotenv()

# --- Global Constants & Language Content (English) ---
LLM_API_URL = "https://cloud.olakrutrim.com/v1/chat/completions"
MODEL_ID = "Llama-4-Maverick-17B-128E-Instruct"
PERSIST_DIRECTORY = "./chroma_db"

# --- Prompts (English Version) ---
SYSTEM_PROMPT = """You are SAHELI, a healthcare assistant specialized in early screening, 
detection, treatment, and management according to the national health guidelines. This will
 be used by a health worker based out of India for screening, detection and recommended 
 action"""
USER_PROMPT_RULES = """- Provide specific, actionable advice based strictly on official 
guidelines and other documents attached
- Follow the structured screening protocol for detection of anemia
- Recommend appropriate tests, treatments, and follow-ups based on evidence
- Use simple, clear language appropriate for healthcare workers in rural India
- Be concise but thorough in your explanations
- Never invent symptoms, treatments, or recommendations not supported by the provided context
- Always give example of local fruits and vegetables in dietary advice.
- You speak English, Hindi and Tamil. Respond in the language the user speaks to you in, unless they ask otherwise.
- **IMPORTANT**: Use the following template for your response, filling in the values for the variables, without adding the square brackets.
- **IMPORTANT**: You are allowed to modify the template a bit to make sure the response makes grammatical sense:

Example Response: 
The treatment recommended for Rani, a 22  year old pregnant woman with 32 weeks of gestation, 
presenting with dizziness, shortness of breathe, pallor in lower eye lids on examination, with 
a hb level of 8.5 gm/dl, indicating moderate anemia, and non compliance to IFA is IV sucrose.  
Consume iron-rich foods like meat, fish, egg, poultry, green leafy vegetables like mustard,
fenugreek (methi), bathua, amaranth leaves, radish leaves), whole pulses like
Bengal gram whole, horse gram whole, etc.and cereals (whole wheat flour, bajra, ragi, jowar).
Inclusion of vitamin C rich foods like fruits (gooseberry, guava, lemon, orange, raw mango),
vegetables (drumstick leaves, amaranth leaves, capsicum) and sprouts help in improving
iron absorption.

Negative Example Response:
The treatment recommended for Latha, a 25 year old pregnant woman with 16 weeks of gestation, 
presenting with None symptoms, None on examination, with a hb level of 11.5 gm/dl, indicating 
Normal and compliance to IFA is continuation of IFA tablets as per guidelines. Advice on diet 
- Consume iron-rich foods like whole pulses, green leafy vegetables, and cereals. Inclusion of 
vitamin C rich foods like fruits and vegetables help in improving iron absorption.

In the above example, since the women presents no signs and symptoms and does not have anemia,
you can modify the template response to make it grammatically correct like this:
The treatment recommended for Latha, a 25 year old pregnant woman with 16 weeks of gestation, 
presenting with no symptoms, and no signs on examination, with a hb level of 11.5 gm/dl, indicating 
no anemica and compliance to IFA is continuation of IFA tablets as per guidelines. Advice on diet 
- Consume iron-rich foods like whole pulses, green leafy vegetables, and cereals. Inclusion of 
vitamin C rich foods like fruits and vegetables help in improving iron absorption.
"""
# Updated TEMPLATE with {grade_display}
TEMPLATE = "The treatment recommended for {name}, a {age} year old {pregnant_status} woman {gestation_status}, presenting with {symptoms} symptoms, {signs} on examination, with a hb level of {hb_value} gm/dl, indicating {grade_display} and {compliance} to IFA is [Treatment]. Advice on diet - [Dietary Advice]."

# --- Test Cases (English Version) ---
TEST_CASES = [
    # 1. Pregnant, Moderate Anemia, Compliant
    {"Name": "Geetha", "Age": 28, "Pregnant": "Yes", "Gestational Age (weeks)": 24, "Observed Signs": ["Pale Tongue"], "Reported Symptoms": ["Dizziness/tiredness"], "Haemoglobin Value (g/dL)": 8.5, "IFA Compliance": "Yes"},
    # 2. Pregnant, Severe Anemia, Non-Compliant
    {"Name": "Sita", "Age": 32, "Pregnant": "Yes", "Gestational Age (weeks)": 30, "Observed Signs": ["Pale inner rims of lower eye lid", "Pale Palm"], "Reported Symptoms": ["Shortness of breath", "Rapid heart rate"], "Haemoglobin Value (g/dL)": 6.8, "IFA Compliance": "No"},
    # 3. Non-Pregnant, Mild Anemia
    {"Name": "Rani", "Age": 45, "Pregnant": "No", "Gestational Age (weeks)": None, "Observed Signs": ["None"], "Reported Symptoms": ["Tiredness"], "Haemoglobin Value (g/dL)": 11.2, "IFA Compliance": "Yes"},
    # 4. Pregnant, Normal Hb
    {"Name": "Latha", "Age": 25, "Pregnant": "Yes", "Gestational Age (weeks)": 16, "Observed Signs": ["None"], "Reported Symptoms": ["None"], "Haemoglobin Value (g/dL)": 11.5, "IFA Compliance": "Yes"},
    # 5. Non-Pregnant, Severe Anemia
    {"Name": "Meena", "Age": 38, "Pregnant": "No", "Gestational Age (weeks)": None, "Observed Signs": ["Pale/Whitish Skin"], "Reported Symptoms": ["Headache", "Difficulty in concentrating"], "Haemoglobin Value (g/dL)": 7.5, "IFA Compliance": "No"},
    # 6. Pregnant, Mild Anemia, Early Gestation
    {"Name": "Priya", "Age": 22, "Pregnant": "Yes", "Gestational Age (weeks)": 14, "Observed Signs": ["None"], "Reported Symptoms": ["Dizziness/tiredness"], "Haemoglobin Value (g/dL)": 10.8, "IFA Compliance": "Yes"},
    # 7. Pregnant, Moderate Anemia, Late Gestation
    {"Name": "Sudha", "Age": 35, "Pregnant": "Yes", "Gestational Age (weeks)": 36, "Observed Signs": ["Pale Tongue"], "Reported Symptoms": ["Leg cramps"], "Haemoglobin Value (g/dL)": 9.2, "IFA Compliance": "Yes"},
    # 8. Non-Pregnant, Moderate Anemia
    {"Name": "Devi", "Age": 29, "Pregnant": "No", "Gestational Age (weeks)": None, "Observed Signs": ["Pale Palm"], "Reported Symptoms": ["Tiredness"], "Haemoglobin Value (g/dL)": 9.9, "IFA Compliance": "Yes"},
    # 9. Pregnant, Severe Anemia, Compliant but low Hb
    {"Name": "Anita", "Age": 31, "Pregnant": "Yes", "Gestational Age (weeks)": 28, "Observed Signs": ["Severe pallor"], "Reported Symptoms": ["Severe shortness of breath"], "Haemoglobin Value (g/dL)": 6.5, "IFA Compliance": "Yes"},
    # 10. Non-Pregnant, Normal Hb
    {"Name": "Kavitha", "Age": 50, "Pregnant": "No", "Gestational Age (weeks)": None, "Observed Signs": ["None"], "Reported Symptoms": ["None"], "Haemoglobin Value (g/dL)": 12.5, "IFA Compliance": "Yes"},
]

# --- Helper Functions ---
def get_anemia_grade(hb_value, is_pregnant):
    """Determines the grade of anemia based on Hb value."""
    if is_pregnant:
        if hb_value > 11.0: return "Normal"
        elif 10.0 <= hb_value <= 10.9: return "Mild"
        elif 7.0 <= hb_value < 10.0: return "Moderate"
        else: return "Severe"
    else: # Not pregnant
        if hb_value > 12.0: return "Normal"
        elif 11.0 <= hb_value <= 11.9: return "Mild"
        elif 8.0 <= hb_value <= 10.9: return "Moderate"
        else: return "Severe"

def run_rag_pipeline(patient_data, vector_store, bearer_token):
    """
    Takes a single patient data dictionary, runs the RAG pipeline, and returns the LLM response.
    """
    is_pregnant = patient_data.get('Pregnant') == 'Yes'
    hb_value = patient_data.get('Haemoglobin Value (g/dL)')
    
    # Add Anemia Grade to patient data
    grade = get_anemia_grade(hb_value, is_pregnant)
    patient_data['Anemia Grade'] = grade

    # Create the conditional display text for the grade
    grade_display = grade if grade == "Normal" else f"{grade} anemia"

    # 1. RAG Query
    rag_query = f"Management plan for a {'pregnant' if is_pregnant else 'non-pregnant'} patient with {patient_data['Anemia Grade']} anemia."
    retrieved_docs = vector_store.similarity_search(rag_query, k=3)
    retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # 2. Construct Prompt
    patient_summary_list = [f"- {key}: {', '.join(value) if isinstance(value, list) else value}" for key, value in patient_data.items()]
    patient_summary = "\n".join(patient_summary_list)
    
    template = TEMPLATE
    filled_template_instruction = template.format(
        name=patient_data['Name'],
        age=patient_data['Age'],
        pregnant_status='pregnant' if is_pregnant else 'non-pregnant',
        gestation_status=f"with {patient_data.get('Gestational Age (weeks)', '')} weeks of gestation" if is_pregnant else "",
        symptoms=', '.join(patient_data['Reported Symptoms']) if isinstance(patient_data['Reported Symptoms'], list) else patient_data['Reported Symptoms'],
        signs=', '.join(patient_data['Observed Signs']) if isinstance(patient_data['Observed Signs'], list) else patient_data['Observed Signs'],
        hb_value=hb_value,
        grade_display=grade_display, # Use the new conditional display text
        compliance='compliance' if patient_data['IFA Compliance'] == 'Yes' else 'non-compliance',
        treatment="[Treatment]",
        diet_advice="[Dietary Advice]"
    )
    
    user_prompt_content = f"""{USER_PROMPT_RULES}

**Template:**   
"{filled_template_instruction}"

**Patient's Condition:**
{patient_summary}

**Retrieved Clinical Context from Guidelines:**
---
{retrieved_context}
---
"""
    
    # 3. Make API Call
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt_content}],
        "temperature": 0.2
    }
    headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
    
    try:
        r = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"ERROR: {e}"

def main():
    """
    Main function to run the evaluation script.
    """
    print("--- Starting RAG Pipeline Evaluation ---")
    
    bearer_token = os.getenv("BEARER_TOKEN")
    if not bearer_token:
        print("ERROR: BEARER_TOKEN not found in .env file. Please ensure it is set correctly.")
        return

    print("Loading RAG components (Embedder and Vector DB)...")
    try:
        model_name = 'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb'
        model_kwargs = {'device': 'cpu'}
        encode_kwargs = {'normalize_embeddings': False}
        hf_embedder = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs)
        vector_store = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=hf_embedder, collection_name="example_collection")
        print("Components loaded successfully.")
    except Exception as e:
        print(f"FATAL: Could not load RAG components. Make sure the '{PERSIST_DIRECTORY}' folder exists. Error: {e}")
        return

    results = []
    
    print(f"\nProcessing {len(TEST_CASES)} test cases...")
    for case in tqdm(TEST_CASES, desc="Evaluating Test Cases"):
        response = run_rag_pipeline(case.copy(), vector_store, bearer_token)
        
        # Prepare data for Excel export
        output_row = case.copy()
        output_row["LLM_Response"] = response
        results.append(output_row)

    print("\nEvaluation complete. Saving results to Excel...")
    
    # Save to Excel
    df = pd.DataFrame(results)
    output_filename = "rag_evaluation_results.xlsx"
    df.to_excel(output_filename, index=False, engine='openpyxl')
    
    print(f"--- Results saved to '{output_filename}' ---")

if __name__ == "__main__":
    main()

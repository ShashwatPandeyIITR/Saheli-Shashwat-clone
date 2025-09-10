import streamlit as st
import requests
import os
from dotenv import load_dotenv

# --- RAG & LLM Libraries ---
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --- Page Configuration ---
st.set_page_config(
    page_title="SAHELI AI Decision Support",
    page_icon="🩺",
    layout="centered"
)

# --- Load Environment Variables ---
load_dotenv()

# --- Global Constants ---
SIGNS_TO_LOOK_FOR = [
    "Pale inner rims of lower eye lid", "Pale Tongue", "Pale/Whitish Skin",
    "Pale/Whitish Palm", "Pale and/or Brittle nails"
]
SYMPTOMS_TO_ASK_FOR = [
    "Dizziness/ tiredness", "Rapid heart rate", "Shortness of breath",
    "Headache", "Difficulty in concentrating", "Leg cramps"
]
API_URL = "https://cloud.olakrutrim.com/v1/chat/completions"
MODEL_ID = "Llama-4-Maverick-17B-128E-Instruct"
PERSIST_DIRECTORY = "./chroma_db"

# --- Caching for RAG Components ---
@st.cache_resource
def load_rag_components():
    """
    Loads and caches the embedding model and the vector store to avoid reloading on each run.
    """
    try:
        model_name = 'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb'
        model_kwargs = {'device': 'cpu'}
        encode_kwargs = {'normalize_embeddings': False}
        hf_embedder = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
        
        vector_store = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=hf_embedder,
            collection_name="example_collection"
        )
        return hf_embedder, vector_store
    except Exception as e:
        st.error(f"Error loading RAG components. Make sure the '{PERSIST_DIRECTORY}' exists. Error: {e}")
        return None, None

# --- Treatment Logic Functions (Rule-Based) ---
def get_pregnant_treatment_action(hb_value, gestation_age):
    if hb_value > 11: return "Normal. Prophylaxis (preventive): One tablet of IFA after the first trimester."
    elif 10 <= hb_value <= 10.9: return "Mild Anemia. Action: Two Tablets of IFA."
    elif 7 <= hb_value < 10:
        return "Moderate Anemia. Refer to Health Facility for further evaluation and possible IV Iron."
    elif hb_value < 7:
        return "Severe Anemia. Immediate Hospitalization required."
    return "Could not determine action. Please consult a doctor."

def get_non_pregnant_treatment_action(hb_value):
    if hb_value > 12: return "Normal. Suggest diet rich in iron and weekly IFA."
    elif 8 <= hb_value <= 11.9: return "Mild to Moderate Anemia. Action: Two IFA daily for three months."
    elif hb_value < 8: return "Severe Anemia. Refer to Health Facility for IV Iron sucrose/ Blood transfusion."
    return "Could not determine action. Please consult a doctor."

# --- UI Functions ---
def show_signs_and_symptoms_form():
    with st.form("signs_symptoms_form"):
        st.subheader("Step 1 & 2: Initial Observation", divider='gray')
        with st.expander("**Step 1: Physical Signs**", expanded=True):
            st.markdown("\n".join(f"- {s}" for s in SIGNS_TO_LOOK_FOR))
        physical_signs = st.radio("Are signs present?", ("Yes", "No"), index=None, horizontal=True, key="phys_signs")

        with st.expander("**Step 2: Symptoms**", expanded=True):
            st.markdown("\n".join(f"- {s}" for s in SYMPTOMS_TO_ASK_FOR))
        symptoms = st.radio("Are symptoms reported?", ("Yes", "No"), index=None, horizontal=True, key="symptoms")

        submitted = st.form_submit_button("Evaluate Signs & Symptoms")
        if submitted:
            if not physical_signs or not symptoms:
                st.error("Please answer both questions.")
                return
            st.session_state.patient_data['Physical Signs Present'] = physical_signs
            st.session_state.patient_data['Symptoms Reported'] = symptoms
            if physical_signs == 'No' and symptoms == 'No':
                st.session_state.step = 'final_evaluation_no_test'
            else:
                st.session_state.step = 'hb_testing'
            st.rerun()

def show_hb_testing_form(is_pregnant, bearer_token):
    with st.form("hb_testing_form"):
        st.subheader("Step 3: Haemoglobin (Hb) Testing", divider='gray')
        st.warning("Please perform Hb testing now using a digital hemoglobinometer.", icon="🔬")
        hb_value = st.number_input("Enter Hemoglobin (Hb) value (g/dL):", min_value=2.0, max_value=20.0, value=None, step=0.1, placeholder="Enter value...")

        gestational_age = None
        if is_pregnant:
            st.subheader("Step 4: Gestational Age", divider='gray')
            gestational_age = st.number_input("Gestational Age (weeks):", min_value=1, max_value=45, value=12, step=1)

        submitted = st.form_submit_button("Get AI-Powered Advice")
        if submitted:
            if hb_value is None:
                st.error("Please enter the Haemoglobin value.")
                return
            if not bearer_token:
                st.error("Please enter the Bearer Token in the sidebar to get advice.")
                return

            st.session_state.patient_data['Haemoglobin Value (g/dL)'] = hb_value
            if is_pregnant:
                st.session_state.patient_data['Gestational Age (weeks)'] = gestational_age
                action = get_pregnant_treatment_action(hb_value, gestational_age)
            else:
                action = get_non_pregnant_treatment_action(hb_value)
            st.session_state.patient_data['Initial Action'] = action
            
            # --- RAG WORKFLOW TRIGGER ---
            with st.spinner("Retrieving context and generating personalized advice..."):
                _, vector_store = load_rag_components()
                if vector_store is None: return

                # 1. Create a query for the vector store
                rag_query = f"Dietary advice and management for a {'pregnant' if is_pregnant else 'non-pregnant'} patient with a hemoglobin level of {hb_value} g/dL."
                if is_pregnant:
                    rag_query += f" at {gestational_age} weeks of gestation."

                # 2. Retrieve context
                retrieved_docs = vector_store.similarity_search(rag_query, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])

                # 3. Construct the full prompt for the LLM
                patient_summary = "\n".join([f"- {key}: {value}" for key, value in st.session_state.patient_data.items()])
                
                full_prompt = f"""
You are an expert medical assistant, SAHELI, providing clear and actionable advice to a Frontline Health Worker in India.

**Patient's Condition:**
{patient_summary}

**Retrieved Clinical Context from Guidelines:**
---
{retrieved_context}
---

Based on the patient's condition and the provided clinical context, generate a final, comprehensive plan. Your response must be in two parts:
1.  **Final Action to be Taken:** A clear, concise final action plan for the health worker. This should confirm or enhance the "Initial Action".
2.  **Dietary Advice for the Patient:** Simple, practical dietary advice that the health worker can give to the patient. List specific, locally available iron-rich foods.

Provide the response in simple language.
"""
                # 4. Make the API call
                payload = {
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": full_prompt}],
                    "temperature": 0.3
                }
                headers = {
                    "Authorization": f"Bearer {bearer_token}",
                    "Content-Type": "application/json",
                }
                try:
                    r = requests.post(API_URL, headers=headers, json=payload, timeout=60)
                    r.raise_for_status()
                    assistant_reply = r.json()["choices"][0]["message"]["content"].strip()
                    st.session_state.patient_data['LLM_Advice'] = assistant_reply
                    st.session_state.step = 'final_evaluation_with_test'
                except requests.HTTPError as e:
                    st.error(f"API Error: {e}. Please check your Bearer Token and network.")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")
            st.rerun()

def show_final_evaluation():
    st.subheader("📋 Final Assessment and Action Plan", divider='blue')
    if st.session_state.step == 'final_evaluation_no_test':
        st.success("Patient shows no signs or symptoms of Anemia. No Hemoglobin testing is required at this time.", icon="✅")
    else:
        # Display the AI-generated advice
        llm_advice = st.session_state.patient_data.get('LLM_Advice')
        if llm_advice:
            st.markdown("### Personalized Advice and Action Plan")
            st.markdown(llm_advice)
            with st.expander("See Full Patient Data Collected"):
                 st.json(st.session_state.patient_data)
        else:
            st.warning("Could not generate AI-powered advice. Showing initial assessment.")
            for key, value in st.session_state.patient_data.items():
                st.write(f"- **{key}:** {value}")

    if st.button("Start New Assessment"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# --- App Header ---
st.title("SAHELI 🩺: AI-Powered Decision Support")
st.markdown("A RAG-enabled tool for Frontline Health Workers to manage Anemia.")
st.divider()

# # --- Sidebar for API Key ---
# st.sidebar.header("Configuration")
# bearer_token = st.sidebar.text_input("Enter Krutrim API Bearer Token", type="password", help="Your API token is required to generate AI advice.")

bearer_token = os.getenv("BEARER_TOKEN")
# --- Main App Workflow (State Machine) ---
if 'step' not in st.session_state:
    st.session_state.step = 'select_pregnancy'
    st.session_state.patient_data = {}

if st.session_state.step == 'select_pregnancy':
    is_pregnant_radio = st.radio("**Is the patient pregnant?**", ("Yes", "No"), index=None, horizontal=True)
    if is_pregnant_radio:
        st.session_state.patient_data['Pregnant'] = is_pregnant_radio
        st.session_state.step = 'signs_symptoms'
        st.rerun()

elif st.session_state.step == 'signs_symptoms':
    status = st.session_state.patient_data.get('Pregnant', '')
    st.header(f"Assessment for {status} Patient", divider='rainbow')
    show_signs_and_symptoms_form()

elif st.session_state.step == 'hb_testing':
    status = st.session_state.patient_data.get('Pregnant', '')
    st.header(f"Assessment for {status} Patient", divider='rainbow')
    show_hb_testing_form(is_pregnant=(status == 'Yes'), bearer_token=bearer_token)

elif 'final_evaluation' in st.session_state.step:
    status = st.session_state.patient_data.get('Pregnant', '')
    st.header(f"Assessment for {status} Patient", divider='rainbow')
    show_final_evaluation()

# --- Footer ---
st.markdown("---")
st.write("Powered by SAHELI LLM Solution")

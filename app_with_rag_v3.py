# The following version of the app implements TTS so that each response generated can be converted to audio
# The response generated is in english but since the TTS model lacks the capability to translate, another
# call is made to the LLM to first convert the response from english to tamil and then create the audio.

import streamlit as st
import requests
import os
from dotenv import load_dotenv
import base64

# --- RAG & LLM Libraries ---
# Make sure to have these installed:
# pip install streamlit requests python-dotenv langchain-huggingface langchain-chroma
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
LLM_API_URL = "https://cloud.olakrutrim.com/v1/chat/completions"
TTS_API_URL = "https://cloud.olakrutrim.com/v1/audio/generations/krutrim-tts"
MODEL_ID = "Llama-4-Maverick-17B-128E-Instruct"
PERSIST_DIRECTORY = "./chroma_db"
KRISHNAGIRI_VEGETABLES = "Murungai Keerai (drumstick leaves), Agathi Keerai, other local greens (keerai), dates, legumes, beans, and lentils"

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
        st.error(f"Error loading RAG components. Make sure the '{PERSIST_DIRECTORY}' folder exists. Error: {e}")
        return None, None

# --- TTS Function with Translation Step ---
def generate_and_play_audio(english_text, bearer_token):
    """
    First translates English text to Tamil using an LLM call, then generates audio.
    """
    headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
    
    try:
        # Step 1: Translate English to Tamil
        with st.spinner("Translating to Tamil..."):
            translation_prompt = f"Translate the following English text to Tamil, using Tamil script. Provide only the translated text and nothing else:\n\n{english_text}"
            translation_payload = {"model": MODEL_ID, "messages": [{"role": "user", "content": translation_prompt}], "temperature": 0.1}
            
            trans_response = requests.post(LLM_API_URL, headers=headers, json=translation_payload, timeout=60)
            trans_response.raise_for_status()
            tamil_text = trans_response.json()["choices"][0]["message"]["content"].strip()

        # Step 2: Generate Audio from Tamil text
        with st.spinner("Generating audio..."):
            tts_payload = {
                "modelName": "tts",
                "input_text": tamil_text,
                "input_language": "ta",
                "input_speaker": "female"
            }
            audio_response = requests.post(TTS_API_URL, json=tts_payload, headers=headers)
            audio_response.raise_for_status()
            audio_output = audio_response.json().get("output")
            
            if audio_output:
                audio_data = base64.b64decode(audio_output)
                st.session_state.audio_player = audio_data
            else:
                st.error("Audio output not found in the API response.")

    except Exception as e:
        st.error(f"Failed to generate audio: {e}")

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
                st.error("Bearer Token not found. Please check your .env file.")
                return

            st.session_state.patient_data['Haemoglobin Value (g/dL)'] = hb_value
            if is_pregnant:
                st.session_state.patient_data['Gestational Age (weeks)'] = gestational_age
            
            with st.spinner("Retrieving context and generating initial advice..."):
                _, vector_store = load_rag_components()
                if vector_store is None: return

                rag_query = f"Management plan for a {'pregnant' if is_pregnant else 'non-pregnant'} patient with hemoglobin {hb_value} g/dL."
                if is_pregnant:
                    rag_query += f" at {gestational_age} weeks gestation."
                
                retrieved_docs = vector_store.similarity_search(rag_query, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
                patient_summary = "\n".join([f"- {key}: {value}" for key, value in st.session_state.patient_data.items()])
                
                initial_prompt = f"""
You are an expert medical assistant, SAHELI. A Frontline Health Worker has provided patient data.
Based on the patient's condition and the retrieved clinical context, provide a clear, concise, and to-the-point 
"Final Action to be Taken".
**IMPORTANT: Your entire response must be in English.** Do not add any explanation or extra text.

**Patient's Condition:**
{patient_summary}

**Retrieved Clinical Context from Guidelines:**
---
{retrieved_context}
---
"""
                
                payload = {"model": MODEL_ID, "messages": [{"role": "user", "content": initial_prompt}], "temperature": 0.2}
                headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
                
                try:
                    r = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
                    r.raise_for_status()
                    assistant_reply = r.json()["choices"][0]["message"]["content"].strip()
                    st.session_state.messages = [{"role": "assistant", "content": assistant_reply}]
                    st.session_state.step = 'chat_interface'
                except requests.HTTPError as e:
                    st.error(f"API Error: {e}. Please check your Bearer Token and network.")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")
            st.rerun()

def show_chat_interface(bearer_token):
    st.subheader("💬 AI Assistant Chat", divider='blue')
    
    if st.button("Start New Assessment"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    # Display chat messages from history consistently
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(message["content"])
                with col2:
                    if st.button(f"Listen 🔊", key=f"tts_{i}"):
                        generate_and_play_audio(message["content"], bearer_token)
            else:
                st.markdown(message["content"])

    # Display audio player if audio data is available
    if st.session_state.get("audio_player"):
        st.audio(st.session_state.audio_player, format='audio/wav')
        st.session_state.audio_player = None # Clear after playing

    # Accept user input
    if prompt := st.chat_input("Ask a follow-up question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.spinner("Thinking..."):
            patient_summary = "\n".join([f"- {key}: {value}" for key, value in st.session_state.patient_data.items()])
            chat_history_for_prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages[-10:]])

            follow_up_prompt = f"""
You are SAHELI, an expert medical assistant in a continuous chat with a Frontline Health Worker about a specific patient.
**IMPORTANT: Your entire response must be in English.**

**Original Patient's Condition:**
{patient_summary}

**Recent Conversation History:**
{chat_history_for_prompt}

Answer the latest user question. If the question is about diet, provide practical advice using locally available, 
iron-rich foods from the Krishnagiri, Tamil Nadu region, such as: {KRISHNAGIRI_VEGETABLES}.
Keep your answer concise and helpful.
"""
            payload = {"model": MODEL_ID, "messages": [{"role": "user", "content": follow_up_prompt}], "temperature": 0.3}
            headers = {"Authorization": bearer_token, "Content-Type": "application/json"}

            try:
                r = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
                r.raise_for_status()
                response = r.json()["choices"][0]["message"]["content"].strip()
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()
            except Exception as e:
                st.error(f"Failed to get response: {e}")

# --- App Header ---
st.title("SAHELI 🩺: AI-Powered Decision Support")
st.markdown("A RAG-enabled tool for Frontline Health Workers to manage Anemia.")
st.divider()

# --- Main App Workflow (State Machine) ---
bearer_token = os.getenv("BEARER_TOKEN")

if 'step' not in st.session_state:
    st.session_state.step = 'select_pregnancy'
    st.session_state.patient_data = {}
    st.session_state.messages = []
    st.session_state.audio_player = None

if not bearer_token:
    st.error("BEARER_TOKEN not found in .env file. Please ensure it is set correctly.")
else:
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

    elif st.session_state.step == 'chat_interface':
        status = st.session_state.patient_data.get('Pregnant', '')
        st.header(f"Assessment for {status} Patient", divider='rainbow')
        show_chat_interface(bearer_token=bearer_token)

    elif st.session_state.step == 'final_evaluation_no_test':
        st.success("Patient shows no signs or symptoms of Anemia. No Hemoglobin testing is required at this time.", icon="✅")
        if st.button("Start New Assessment"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

# --- Footer ---
st.markdown("---")
st.write("Powered by SAHELI LLM Solution")

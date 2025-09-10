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
    "Pale inner rims of lower eye lid", "Pale Tongue", "Pale or Whitish Skin",
    "Pale or Whitish Palm", "Pale or Brittle nails"
]
SYMPTOMS_TO_ASK_FOR = [
    "Dizziness", "Rapid heart rate", "Shortness of breath",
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

# --- Helper Functions ---
def get_anemia_grade(hb_value, is_pregnant):
    """Determines the grade of anemia based on Hb value."""
    if is_pregnant:
        if hb_value > 11: return "Normal"
        elif 10 <= hb_value <= 10.9: return "Mild"
        elif 7 <= hb_value < 10: return "Moderate"
        else: return "Severe"
    else: # Not pregnant
        if hb_value > 12: return "Normal"
        elif 11 <= hb_value <= 11.9: return "Mild"
        elif 8 <= hb_value <= 10.9: return "Moderate"
        else: return "Severe"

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
            tts_payload = {"modelName": "tts", "input_text": tamil_text, "input_language": "ta", "input_speaker": "female"}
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
def show_initial_info_form():
    """Collects name, pregnancy status, and age."""
    with st.form("initial_info_form"):
        st.text_input("Patient's Name:", key="name")
        st.radio("**Is the patient pregnant?**", ("Yes", "No"), key="is_pregnant", index=None, horizontal=True)
        st.number_input("Patient's Age:", min_value=1, max_value=100, key="age", step=1, value=25)
        
        submitted = st.form_submit_button("Continue")
        if submitted:
            if not st.session_state.name or st.session_state.is_pregnant is None:
                st.error("Please fill in all fields.")
                return
            
            st.session_state.patient_data['Name'] = st.session_state.name
            st.session_state.patient_data['Pregnant'] = st.session_state.is_pregnant
            st.session_state.patient_data['Age'] = st.session_state.age
            st.session_state.step = 'signs_symptoms'
            st.rerun()

def show_signs_and_symptoms_form():
    with st.form("signs_symptoms_form"):
        st.subheader("Step 1 & 2: Initial Observation", divider='gray')
        
        st.markdown("**Step 1: Select all observed Physical Signs**")
        selected_signs = [sign for sign in SIGNS_TO_LOOK_FOR if st.checkbox(sign, key=f"sign_{sign}")]
        
        st.markdown("**Step 2: Select all reported Symptoms**")
        selected_symptoms = [symptom for symptom in SYMPTOMS_TO_ASK_FOR if st.checkbox(symptom, key=f"symptom_{symptom}")]

        submitted = st.form_submit_button("Evaluate Signs & Symptoms")
        if submitted:
            st.session_state.patient_data['Observed Signs'] = selected_signs if selected_signs else "None"
            st.session_state.patient_data['Reported Symptoms'] = selected_symptoms if selected_symptoms else "None"
            
            if not selected_signs and not selected_symptoms:
                st.session_state.step = 'final_evaluation_no_test'
            else:
                st.session_state.step = 'hb_testing'
            st.rerun()

def show_hb_testing_form(is_pregnant, bearer_token):
    with st.form("hb_testing_form"):
        st.subheader("Step 3 & 4: Testing and Compliance", divider='gray')
        hb_value = st.number_input("Enter Hemoglobin (Hb) value (g/dL):", min_value=2.0, max_value=20.0, value=None, step=0.1, placeholder="Enter value...")
        st.radio("Is the patient compliant with IFA tablets?", ("Yes", "No"), key="ifa_compliance", horizontal=True, index=None)

        gestational_age = None
        if is_pregnant:
            gestational_age = st.number_input("Gestational Age (weeks):", min_value=1, max_value=45, value=12, step=1)

        submitted = st.form_submit_button("Get AI-Powered Advice")
        if submitted:
            if hb_value is None or st.session_state.ifa_compliance is None:
                st.error("Please fill in all fields.")
                return
            if not bearer_token:
                st.error("Bearer Token not found. Please check your .env file.")
                return

            # Update patient data
            st.session_state.patient_data['Haemoglobin Value (g/dL)'] = hb_value
            st.session_state.patient_data['IFA Compliance'] = st.session_state.ifa_compliance
            st.session_state.patient_data['Anemia Grade'] = get_anemia_grade(hb_value, is_pregnant=(st.session_state.patient_data['Pregnant'] == 'Yes'))
            if is_pregnant:
                st.session_state.patient_data['Gestational Age (weeks)'] = gestational_age
            
            with st.spinner("Retrieving context and generating initial advice..."):
                _, vector_store = load_rag_components()
                if vector_store is None: return

                rag_query = f"Management plan for a {'pregnant' if is_pregnant else 'non-pregnant'} patient with {st.session_state.patient_data['Anemia Grade']} anemia."
                retrieved_docs = vector_store.similarity_search(rag_query, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
                
                # Format patient summary for the prompt
                patient_summary_list = []
                for key, value in st.session_state.patient_data.items():
                    if isinstance(value, list) and value:
                        patient_summary_list.append(f"- {key}: {', '.join(value)}")
                    else:
                        patient_summary_list.append(f"- {key}: {value}")
                patient_summary = "\n".join(patient_summary_list)

                # --- New Prompting Strategy ---
                system_prompt = """You are SAHELI, a healthcare assistant specialized in early screening, detection, 
                treatment, and management according to the national health guidelines. This will be used by a health 
                worker based out of India for screening, detection and recommended action. Based on the patient's 
                condition and the retrieved clinical context, provide a clear, concise, and to-the-point Final Action to be Taken, 
                followed by necessary information that is fetched from the guidelines pertaining to treatment and management."""
                
                user_prompt_content = f"""
- Provide specific, actionable advice based strictly on official guidelines and other documents attached
- Follow the structured screening protocol for detection of anemia
- Recommend appropriate tests, treatments, and follow-ups based on evidence
- Use simple, clear language appropriate for healthcare workers in rural India
- Be concise but thorough in your explanations
- Never invent symptoms, treatments, or recommendations not supported by the provided context
- You speak English and Tamil. 
- **IMPORTANT**: Use the following template for your response, fill in the values for the variables, without adding the square brackets:
  "The treatment recommended for [Patient Name], a [Age] year old {'pregnant' if is_pregnant else ''} woman 
  {'with ' + str(gestational_age) + ' weeks of gestation' if is_pregnant else ''}, presenting with 
  {st.session_state.patient_data['Reported Symptoms']} symptoms, {st.session_state.patient_data['Observed Signs']} 
  on examination, with a hb level of {hb_value} gm/dl, indicating {st.session_state.patient_data['Anemia Grade']} 
  anemia and {'compliance' if st.session_state.ifa_compliance == 'Yes' else 'non-compliance'} to IFA is [Treatment].
    Advice on diet - [Dietary Advice]."

**Patient's Condition:**
{patient_summary}

**Retrieved Clinical Context from Guidelines:**
---
{retrieved_context}
---

Example: 

The treatment recommended for Rani, a 22  year old pregnant woman with 32 weeks of gestation, 
presenting with dizziness, shortness of breathe, pallor in lower eye lids on examination, with 
a hb level of 8.5 gm/dl, indicating moderate anemia, and non compliance to IFA is IV sucrose.  
Consume iron-rich foods like meat, fish, egg, poultry, green leafy vegetables like mustard,
fenugreek (methi), bathua, amaranth leaves, radish leaves), whole pulses like
Bengal gram whole, horse gram whole, etc.and cereals (whole wheat flour, bajra, ragi, jowar).
Inclusion of vitamin C rich foods like fruits (gooseberry, guava, lemon, orange, raw mango),
vegetables (drumstick leaves, amaranth leaves, capsicum) and sprouts help in improving
iron absorption.

"""
                
                payload = {
                    "model": MODEL_ID,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt_content}
                    ],
                    "temperature": 0.2
                }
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
    
    with st.expander("View Patient Summary", expanded=True):
        for key, value in st.session_state.patient_data.items():
            if isinstance(value, list) and value:
                 st.markdown(f"**{key}:** {', '.join(value)}")
            else:
                 st.markdown(f"**{key}:** {value}")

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
            # The system prompt remains the same for follow-ups
            system_prompt = "You are SAHELI, a helpful medical assistant continuing a conversation. Answer the user's latest question based on the patient context and conversation history. Keep your response in English and helpful."
            
            # User prompt includes history
            chat_history_for_prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages[-10:]])
            
            payload = {
                "model": MODEL_ID,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": chat_history_for_prompt}
                ],
                "temperature": 0.3
            }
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
    st.session_state.step = 'initial_info'
    st.session_state.patient_data = {}
    st.session_state.messages = []
    st.session_state.audio_player = None

if not bearer_token:
    st.error("BEARER_TOKEN not found in .env file. Please ensure it is set correctly.")
else:
    if st.session_state.step == 'initial_info':
        show_initial_info_form()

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

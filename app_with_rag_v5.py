import streamlit as st
import requests
import os
from dotenv import load_dotenv
import base64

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
LLM_API_URL = "https://cloud.olakrutrim.com/v1/chat/completions"
TTS_API_URL = "https://cloud.olakrutrim.com/v1/audio/generations/krutrim-tts"
MODEL_ID = "Llama-4-Maverick-17B-128E-Instruct"
PERSIST_DIRECTORY = "./chroma_db"
SIGNS_TO_LOOK_FOR = ["Pale inner rims of lower eye lid", "Pale Tongue", "Pale/Whitish Skin", "Pale/Whitish Palm", "Pale and/or Brittle nails"]
SYMPTOMS_TO_ASK_FOR = ["Dizziness/ tiredness", "Rapid heart rate", "Shortness of breath", "Headache", "Difficulty in concentrating", "Leg cramps"]

# --- Finalized Prompts ---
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
no anemia and compliance to IFA is continuation of IFA tablets as per guidelines. Advice on diet 
- Consume iron-rich foods like whole pulses, green leafy vegetables, and cereals. Inclusion of 
vitamin C rich foods like fruits and vegetables help in improving iron absorption.
"""

TEMPLATE = "The treatment recommended for {name}, a {age} year old {pregnant_status} woman {gestation_status}, presenting with {symptoms} symptoms, {signs} on examination, with a hb level of {hb_value} gm/dl, indicating {grade_display} and {compliance} to IFA is [Treatment]. Advice on diet - [Dietary Advice]."


# --- Caching for RAG Components ---
@st.cache_resource
def load_rag_components():
    """Loads and caches the embedding model and the vector store."""
    try:
        model_name = 'pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb'
        model_kwargs = {'device': 'cpu'}
        encode_kwargs = {'normalize_embeddings': False}
        hf_embedder = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs)
        vector_store = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=hf_embedder, collection_name="example_collection")
        return vector_store
    except Exception as e:
        st.error(f"Error loading RAG components. Make sure the '{PERSIST_DIRECTORY}' folder exists. Error: {e}")
        return None

# --- Helper Functions ---
def get_anemia_grade(hb_value, is_pregnant):
    """Determines the grade of anemia based on Hb value."""
    if is_pregnant:
        if hb_value >= 11.0: return "Normal"
        elif 10.0 <= hb_value <= 10.9: return "Mild"
        elif 7.0 <= hb_value < 10.0: return "Moderate"
        else: return "Severe"
    else: # Not pregnant
        if hb_value >= 12.0: return "Normal"
        elif 11.0 <= hb_value <= 11.9: return "Mild"
        elif 8.0 <= hb_value <= 10.9: return "Moderate"
        else: return "Severe"

# --- TTS Function with Translation Step ---
def generate_and_play_audio(english_text, bearer_token):
    """First translates English text to Tamil using an LLM call, then generates audio."""
    headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
    try:
        with st.spinner("Translating to Tamil..."):
            translation_prompt = f"Translate the following English text to Tamil, using Tamil script. Provide only the translated text and nothing else:\n\n{english_text}"
            translation_payload = {"model": MODEL_ID, "messages": [{"role": "user", "content": translation_prompt}], "temperature": 0.1}
            trans_response = requests.post(LLM_API_URL, headers=headers, json=translation_payload, timeout=60)
            trans_response.raise_for_status()
            tamil_text = trans_response.json()["choices"][0]["message"]["content"].strip()

        with st.spinner("Generating audio..."):
            tts_payload = {"modelName": "tts", "input_text": tamil_text, "input_language": "ta", "input_speaker": "female"}
            audio_response = requests.post(TTS_API_URL, json=tts_payload, headers=headers)
            audio_response.raise_for_status()
            audio_output = audio_response.json().get("output")
            if audio_output:
                st.session_state.audio_player = base64.b64decode(audio_output)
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
            
            st.session_state.patient_data = {
                'Name': st.session_state.name,
                'Pregnant': st.session_state.is_pregnant,
                'Age': st.session_state.age
            }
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
            
            # Always proceed to the next step, regardless of signs/symptoms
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

            st.session_state.patient_data['Haemoglobin Value (g/dL)'] = hb_value
            st.session_state.patient_data['IFA Compliance'] = st.session_state.ifa_compliance
            if is_pregnant:
                st.session_state.patient_data['Gestational Age (weeks)'] = gestational_age
            
            with st.spinner("Retrieving context and generating initial advice..."):
                vector_store = load_rag_components()
                if vector_store is None: return

                # Calculate grade using Python function
                grade = get_anemia_grade(hb_value, is_pregnant)
                st.session_state.patient_data['Anemia Grade'] = grade
                grade_display = grade if grade == "Normal" else f"{grade} anemia"

                rag_query = f"Management plan for a {'pregnant' if is_pregnant else 'non-pregnant'} patient with {grade} anemia."
                retrieved_docs = vector_store.similarity_search(rag_query, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
                
                patient_summary = "\n".join([f"- {key}: {', '.join(value) if isinstance(value, list) else value}" for key, value in st.session_state.patient_data.items()])

                # Construct the user prompt with the template to be filled
                filled_template_instruction = TEMPLATE.format(
                    name=st.session_state.patient_data['Name'],
                    age=st.session_state.patient_data['Age'],
                    pregnant_status='pregnant' if is_pregnant else 'non-pregnant',
                    gestation_status=f"with {gestational_age} weeks of gestation" if is_pregnant else "",
                    symptoms=', '.join(st.session_state.patient_data['Reported Symptoms']) if isinstance(st.session_state.patient_data['Reported Symptoms'], list) else st.session_state.patient_data['Reported Symptoms'],
                    signs=', '.join(st.session_state.patient_data['Observed Signs']) if isinstance(st.session_state.patient_data['Observed Signs'], list) else st.session_state.patient_data['Observed Signs'],
                    hb_value=hb_value,
                    grade_display=grade_display,
                    compliance='compliance' if st.session_state.ifa_compliance == 'Yes' else 'non-compliance',
                    treatment="[Treatment]",
                    diet_advice="[Dietary Advice]"
                )

                user_prompt_content = f"""{USER_PROMPT_RULES}

**Template:** "{filled_template_instruction}"

**Patient's Condition:**
{patient_summary}

**Retrieved Clinical Context from Guidelines:**
---
{retrieved_context}
---
"""
                
                payload = {"model": MODEL_ID, "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt_content}], "temperature": 0.1}
                headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
                
                try:
                    r = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
                    r.raise_for_status()
                    assistant_reply = r.json()["choices"][0]["message"]["content"].strip()
                    st.session_state.messages = [{"role": "assistant", "content": assistant_reply}]
                    st.session_state.step = 'chat_interface'
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")
            st.rerun()

def show_chat_interface(bearer_token):
    st.subheader("💬 AI Assistant Chat", divider='blue')
    
    with st.expander("View Patient Summary", expanded=True):
        for key, value in st.session_state.patient_data.items():
            st.markdown(f"**{key}:** {', '.join(value) if isinstance(value, list) else value}")

    if st.button("Start New Assessment"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                col1, col2 = st.columns([4, 1])
                with col1: st.markdown(message["content"])
                with col2:
                    if st.button("Listen 🔊", key=f"tts_{i}"):
                        generate_and_play_audio(message["content"], bearer_token)
            else:
                st.markdown(message["content"])

    if st.session_state.get("audio_player"):
        st.audio(st.session_state.audio_player, format='audio/wav')
        st.session_state.audio_player = None

    if prompt := st.chat_input("Ask a follow-up question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.spinner("Thinking..."):
            system_prompt = "You are SAHELI, a helpful medical assistant continuing a conversation. Answer the user's latest question based on the patient context and conversation history. Keep your response in English and helpful."
            chat_history_for_prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages[-10:]])
            
            payload = {"model": MODEL_ID, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": chat_history_for_prompt}], "temperature": 0.3}
            headers = {"Authorization": bearer_token, "Content-Type": "application/json"}

            try:
                r = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
                r.raise_for_status()
                response = r.json()["choices"][0]["message"]["content"].strip()
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()
            except Exception as e:
                st.error(f"Failed to get response: {e}")

# --- App Header & Main Workflow ---
# Inject custom CSS for colorful buttons
st.markdown("""
<style>
    /* Target all buttons, including form submit buttons */
    .stButton > button, .stFormSubmitButton button {
        color: white;
        background: linear-gradient(90deg, #FF4B2B, #FF416C);
        border: none;
        padding: 10px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 12px;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
        transition: 0.3s;
    }
    
    /* Apply hover effect to both regular and form submit buttons */
    .stButton > button:hover, .stFormSubmitButton button:hover {
        opacity: 0.6;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

st.title("SAHELI 🩺: AI-Powered Decision Support")
st.markdown("A RAG-enabled tool for Frontline Health Workers to manage Anemia.")
st.divider()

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
        st.header("Patient Details", divider='rainbow')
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

# --- Footer ---
st.markdown("---")
st.write("Powered by OLA Krutrim")

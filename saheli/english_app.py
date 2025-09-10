# english_app.py

import streamlit as st
import requests
import base64
from prompts import (
    SIGNS_TO_LOOK_FOR, SYMPTOMS_TO_ASK_FOR, SYSTEM_PROMPT, 
    USER_PROMPT_RULES, CHAT_SYSTEM_PROMPT
)

# --- Global Constants ---
LLM_API_URL = "https://cloud.olakrutrim.com/v1/chat/completions"
TTS_API_URL = "https://cloud.olakrutrim.com/v1/audio/generations/krutrim-tts"
MODEL_ID = "Llama-4-Maverick-17B-128E-Instruct"

# --- English Helper Functions ---
def get_anemia_grade(hb_value, is_pregnant):
    """Determines the anemia grade based on hemoglobin value and pregnancy status."""
    if is_pregnant:
        if hb_value >= 11.0: return "Normal"
        elif 10.0 <= hb_value <= 10.9: return "Mild"
        elif 7.0 <= hb_value < 10.0: return "Moderate"
        else: return "Severe"
    else:
        if hb_value >= 12.0: return "Normal"
        elif 11.0 <= hb_value <= 11.9: return "Mild"
        elif 8.0 <= hb_value <= 10.9: return "Moderate"
        else: return "Severe"

def generate_and_play_audio(english_text, bearer_token):
    """Translates English text to Tamil and generates audio."""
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

# --- English UI Functions ---
def show_initial_info_form():
    """Displays the form for initial patient information."""
    with st.form("initial_info_form"):
        st.text_input("Patient's Name:", key="name", value=st.session_state.get('name', ''))
        st.radio("**Is the patient pregnant?**", ("Yes", "No"), key="is_pregnant", index=None, horizontal=True)
        st.number_input("Patient's Age:", min_value=1, max_value=100, key="age", step=1, value=st.session_state.get('age', 25))
        st.radio("Dietary Preference:", ("Vegetarian", "Non-Vegetarian"), key="diet", index=None, horizontal=True)
        
        submitted = st.form_submit_button("Continue")
        if submitted:
            if not all([st.session_state.name, st.session_state.is_pregnant, st.session_state.diet]):
                st.error("Please fill in all fields.")
                return
            st.session_state.patient_data = {
                'Name': st.session_state.name, 
                'Pregnant': st.session_state.is_pregnant, 
                'Age': st.session_state.age,
                'Dietary Preference': st.session_state.diet
            }
            st.session_state.step = 'signs_symptoms'
            st.rerun()

def show_signs_and_symptoms_form():
    """Displays the form for observing signs and reporting symptoms."""
    with st.form("signs_symptoms_form"):
        st.markdown("**Step 1: Select all observed physical signs**")
        selected_signs = [sign for sign in SIGNS_TO_LOOK_FOR if st.checkbox(sign, key=f"sign_{sign}")]
        st.markdown("**Step 2: Select all reported symptoms**")
        selected_symptoms = [symptom for symptom in SYMPTOMS_TO_ASK_FOR if st.checkbox(symptom, key=f"symptom_{symptom}")]

        col1, col2 = st.columns([1, 3])
        with col1:
            back_submitted = st.form_submit_button("⬅️ Back")
        with col2:
            continue_submitted = st.form_submit_button("Evaluate Signs & Symptoms")

        if back_submitted:
            st.session_state.step = 'initial_info'
            st.rerun()

        if continue_submitted:
            st.session_state.patient_data['Observed Signs'] = selected_signs if selected_signs else "None"
            st.session_state.patient_data['Reported Symptoms'] = selected_symptoms if selected_symptoms else "None"
            st.session_state.step = 'hb_testing'
            st.rerun()

def show_hb_testing_form(is_pregnant, bearer_token, vector_store):
    """Displays the form for Hb testing and generates the initial AI response."""
    with st.form("hb_testing_form"):
        hb_value = st.number_input("Enter Hemoglobin (Hb) value (g/dL):", min_value=2.0, max_value=20.0, value=st.session_state.patient_data.get('Haemoglobin Value (g/dL)'), step=0.1, placeholder="Enter value...")
        st.radio("Is the patient consuming Iron-Folic Acid(IFA) tablets?", ("Yes", "No"), key="ifa_compliance", horizontal=True, index=None)
        st.info("IFA (Iron-Folic Acid) tablets are standard supplements for preventing and treating anemia.", icon="ℹ️")
        gestational_age = None
        if is_pregnant:
            gestational_age = st.number_input("What is the Gestational Age (in weeks) of the patient?:", min_value=1, max_value=45, value=st.session_state.patient_data.get('Gestational Age (weeks)', 12), step=1)
            st.info("This is the number of weeks the patient has been pregnant.", icon="ℹ️")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            back_submitted = st.form_submit_button("⬅️ Back")
        with col2:
            ask_saheli_submitted = st.form_submit_button("Ask Saheli")

        if back_submitted:
            st.session_state.step = 'signs_symptoms'
            st.rerun()

        if ask_saheli_submitted:
            if hb_value is None or st.session_state.ifa_compliance is None:
                st.error("Please fill in all fields.")
                return
            
            st.session_state.patient_data['Haemoglobin Value (g/dL)'] = hb_value
            st.session_state.patient_data['IFA Compliance'] = st.session_state.ifa_compliance
            if is_pregnant:
                st.session_state.patient_data['Gestational Age (weeks)'] = gestational_age

            with st.spinner("Retrieving context and generating initial advice..."):
                if vector_store is None: 
                    st.error("Vector store not loaded. Please check the main application.")
                    return
                
                grade = get_anemia_grade(hb_value, is_pregnant)
                st.session_state.patient_data['Anemia Grade'] = grade
                rag_query = f"Management plan for a {'pregnant' if is_pregnant else 'non-pregnant'} patient with {grade} anemia."
                retrieved_docs = vector_store.similarity_search(rag_query, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
                
                patient_summary = "\n".join([f"- {key}: {', '.join(value) if isinstance(value, list) else value}" for key, value in st.session_state.patient_data.items()])
                user_prompt_content = f"{USER_PROMPT_RULES}\n\n**Patient's Condition:**\n{patient_summary}\n\n**Retrieved Clinical Context from Guidelines:**\n---\n{retrieved_context}\n---"
                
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

def show_chat_interface(bearer_token, vector_store):
    """Displays the main chat interface for follow-up questions."""
    st.subheader("💬 AI Assistant Chat", divider='blue')

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Back"):
            st.session_state.step = 'hb_testing'
            if 'messages' in st.session_state:
                del st.session_state['messages']
            st.rerun()
    with col2:
        if st.button("Start New Assessment"):
            lang = st.session_state.language
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.session_state.language = lang
            st.session_state.step = 'initial_info'
            st.rerun()

    st.sidebar.header("Patient Summary")
    for key, value in st.session_state.patient_data.items():
        st.sidebar.markdown(f"**{key}:** {', '.join(value) if isinstance(value, list) else value}")

    if 'messages' in st.session_state:
        for i, message in enumerate(st.session_state.messages):
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    col1_chat, col2_chat = st.columns([4, 1])
                    with col1_chat: st.markdown(message["content"])
                    with col2_chat:
                        if st.button("Listen 🔊", key=f"tts_{i}"):
                            generate_and_play_audio(message["content"], bearer_token)
                else:
                    st.markdown(message["content"])

    if st.session_state.get("audio_player"):
        st.audio(st.session_state.audio_player, format='audio/wav')
        st.session_state.audio_player = None

    if prompt := st.chat_input("Ask a follow-up question..."):
        if 'messages' not in st.session_state:
            st.session_state.messages = []
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Thinking..."):
            patient_summary = "\n".join([f"- {key}: {', '.join(value) if isinstance(value, list) else value}" for key, value in st.session_state.patient_data.items()])
            
            rewrite_prompt = f"""Given the following patient summary, rewrite the user's potentially vague query into a specific, standalone question suitable for a vector database search. For example, if the user asks "exercise", and the patient is pregnant, a good rewritten query would be "What are the recommended exercises for a pregnant woman with moderate anemia?".

**Patient Summary:**
{patient_summary}

**User's Vague Query:** "{prompt}"

**Rewritten Query:**"""
            rewrite_payload = {"model": MODEL_ID, "messages": [{"role": "user", "content": rewrite_prompt}], "temperature": 0.0}
            headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
            
            try:
                r_rewrite = requests.post(LLM_API_URL, headers=headers, json=rewrite_payload, timeout=60)
                r_rewrite.raise_for_status()
                rewritten_query = r_rewrite.json()["choices"][0]["message"]["content"].strip()

                retrieved_docs = vector_store.similarity_search(rewritten_query, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
                
                chat_history_for_prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages[-10:]])
                final_prompt_content = f"""**Chat History:**
{chat_history_for_prompt}

**Patient Summary:**
{patient_summary}

**Retrieved Context:**
---
{retrieved_context}
---

**User's Original Question:** {prompt}

**Answer:**"""
                payload = {"model": MODEL_ID, "messages": [{"role": "system", "content": CHAT_SYSTEM_PROMPT}, {"role": "user", "content": final_prompt_content}], "temperature": 0.3}
                
                r = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
                r.raise_for_status()
                response = r.json()["choices"][0]["message"]["content"].strip()
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()

            except Exception as e:
                st.error(f"Failed to get response: {e}")

# --- English App Main Workflow ---
def run_english_app(bearer_token, vector_store):
    """Main function to run the English version of the Streamlit app."""
    st.title("SAHELI 🩺: AI-Powered Decision Support")
    st.markdown("A RAG-enabled tool for Frontline Health Workers to manage Anemia.")
    st.divider()
    
    if 'step' not in st.session_state:
        st.session_state.step = 'initial_info'

    if st.session_state.step == 'initial_info':
        st.header("Patient Details", divider='rainbow')
        show_initial_info_form()
    elif st.session_state.step in ['signs_symptoms', 'hb_testing', 'chat_interface']:
        status = st.session_state.patient_data.get('Pregnant', '')
        patient_status_text = "pregnant" if status == 'Yes' else "non-pregnant"
        st.header(f"Assessment for {patient_status_text} Patient", divider='rainbow')
        
        if st.session_state.step == 'signs_symptoms':
            show_signs_and_symptoms_form()
        elif st.session_state.step == 'hb_testing':
            is_pregnant = (status == 'Yes')
            show_hb_testing_form(is_pregnant=is_pregnant, bearer_token=bearer_token, vector_store=vector_store)
        elif st.session_state.step == 'chat_interface':
            show_chat_interface(bearer_token=bearer_token, vector_store=vector_store)

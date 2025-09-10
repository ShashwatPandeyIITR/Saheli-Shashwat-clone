import streamlit as st
import requests
import base64
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --- Global Constants ---
LLM_API_URL = "https://cloud.olakrutrim.com/v1/chat/completions"
TTS_API_URL = "https://cloud.olakrutrim.com/v1/audio/generations/krutrim-tts"
MODEL_ID = "Llama-4-Maverick-17B-128E-Instruct"
PERSIST_DIRECTORY = "./chroma_db"

# --- Tamil Constants & Prompts ---
SIGNS_TO_LOOK_FOR_TA = ["கீழ் கண்ணிமையின் வெளிர் உள் விளிம்புகள்", "வெளிர் நாக்கு", "வெளிர்/வெள்ளையான தோல்", "வெளிர்/வெள்ளையான உள்ளங்கை", "வெளிர் மற்றும்/அல்லது உடையக்கூடிய நகங்கள்"]
SYMPTOMS_TO_ASK_FOR_TA = ["தலைச்சுற்றல்/சோர்வு", "வேகமான இதயத் துடிப்பு", "மூச்சுத் திணறல்", "தலைவலி", "கவனம் செலுத்துவதில் சிரமம்", "கால் தசைப்பிடிப்பு"]
SYSTEM_PROMPT_TA = """நீங்கள் சஹேலி, தேசிய சுகாதார வழிகாட்டுதல்களின்படி ஆரம்பகால பரிசோதனை, கண்டறிதல், சிகிச்சை மற்றும் மேலாண்மையில் நிபுணத்துவம் பெற்ற ஒரு சுகாதார உதவியாளர். இது இந்தியாவில் உள்ள ஒரு சுகாதாரப் பணியாளரால் பரிசோதனை, கண்டறிதல் மற்றும் பரிந்துரைக்கப்பட்ட நடவடிக்கைக்காகப் பயன்படுத்தப்படும்."""
USER_PROMPT_RULES_TA = """- இணைக்கப்பட்டுள்ள அதிகாரப்பூர்வ வழிகாட்டுதல்கள் மற்றும் பிற ஆவணங்களின் அடிப்படையில் குறிப்பிட்ட, செயல்படுத்தக்கூடிய ஆலோசனைகளை வழங்கவும்
- இரத்த சோகையைக் கண்டறிவதற்கான கட்டமைக்கப்பட்ட பரிசோதனை நெறிமுறையைப் பின்பற்றவும்
- ஆதாரங்களின் அடிப்படையில் பொருத்தமான சோதனைகள், சிகிச்சைகள் மற்றும் பின்தொடர்வுகளைப் பரிந்துரைக்கவும்
- கிராமப்புற இந்தியாவில் உள்ள சுகாதாரப் பணியாளர்களுக்குப் பொருத்தமான எளிய, தெளிவான மொழியைப் பயன்படுத்தவும்
- உங்கள் விளக்கங்களில் சுருக்கமாகவும் முழுமையாகவும் இருங்கள்
- வழங்கப்பட்ட சூழலால் ஆதரிக்கப்படாத அறிகுறிகள், சிகிச்சைகள் அல்லது பரிந்துரைகளை ஒருபோதும் கண்டுபிடிக்க வேண்டாம்
- உணவு ஆலோசனையில் எப்போதும் உள்ளூர் பழங்கள் மற்றும் காய்கறிகளுக்கு உதாரணம் கொடுங்கள்.
- பயனர் உங்களுடன் பேசும் மொழியில் பதிலளிக்கவும்.
- **முக்கியம்**: உங்கள் பதிலுக்குப் பின்வரும் டெம்ப்ளேட்டைப் பயன்படுத்தவும், மாறிகளுக்கான மதிப்புகளை நிரப்பவும், சதுர அடைப்புக்குறிகளைச் சேர்க்காமல்.
- **முக்கியம்**: பதில் இலக்கணப்படி சரியாக இருப்பதை உறுதிசெய்ய, டெம்ப்ளேட்டை சிறிது மாற்றியமைக்க உங்களுக்கு அனுமதி உண்டு:
"""
TEMPLATE_TA = "{name} என்பவருக்குப் பரிந்துரைக்கப்படும் சிகிச்சை, {age} வயதுடைய {pregnant_status} பெண், {gestation_status}, {symptoms} அறிகுறிகளுடன், பரிசோதனையில் {signs}, hb அளவு {hb_value} gm/dl, இது {grade_display} மற்றும் IFA-க்கு {compliance} என்பது [Treatment]. உணவு குறித்த ஆலோசனை - [Dietary Advice]."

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
        st.error(f"RAG கூறுகளை ஏற்றுவதில் பிழை. '{PERSIST_DIRECTORY}' கோப்புறை உள்ளதா என்பதை உறுதிப்படுத்தவும். பிழை: {e}")
        return None

# --- Tamil Helper Functions ---
def get_anemia_grade_ta(hb_value, is_pregnant):
    if is_pregnant:
        if hb_value > 11.0: return "சாதாரணமானது"
        elif 10.0 <= hb_value <= 10.9: return "லேசானது"
        elif 7.0 <= hb_value < 10.0: return "மிதமானது"
        else: return "கடுமையானது"
    else:
        if hb_value > 12.0: return "சாதாரணமானது"
        elif 11.0 <= hb_value <= 11.9: return "லேசானது"
        elif 8.0 <= hb_value <= 10.9: return "மிதமானது"
        else: return "கடுமையானது"

def generate_and_play_audio_ta(tamil_text, bearer_token):
    headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
    try:
        with st.spinner("ஒலியை உருவாக்குகிறது..."):
            tts_payload = {"modelName": "tts", "input_text": tamil_text, "input_language": "ta", "input_speaker": "female"}
            audio_response = requests.post(TTS_API_URL, json=tts_payload, headers=headers)
            audio_response.raise_for_status()
            audio_output = audio_response.json().get("output")
            if audio_output:
                st.session_state.audio_player = base64.b64decode(audio_output)
            else:
                st.error("ஆடியோ வெளியீடு காணப்படவில்லை.")
    except Exception as e:
        st.error(f"ஆடியோவை உருவாக்க முடியவில்லை: {e}")

# --- Tamil UI Functions ---
def show_initial_info_form_ta():
    with st.form("initial_info_form_ta"):
        st.text_input("நோயாளியின் பெயர்:", key="name")
        st.radio("**நோயாளி கர்ப்பமாக இருக்கிறாரா?**", ("ஆம்", "இல்லை"), key="is_pregnant", index=None, horizontal=True)
        st.number_input("நோயாளியின் வயது:", min_value=1, max_value=100, key="age", step=1, value=25)
        submitted = st.form_submit_button("தொடரவும்")
        if submitted:
            if not st.session_state.name or st.session_state.is_pregnant is None:
                st.error("அனைத்து புலங்களையும் நிரப்பவும்.")
                return
            st.session_state.patient_data = {'Name': st.session_state.name, 'Pregnant': st.session_state.is_pregnant, 'Age': st.session_state.age}
            st.session_state.step = 'signs_symptoms'
            st.rerun()

def show_signs_and_symptoms_form_ta():
    with st.form("signs_symptoms_form_ta"):
        st.subheader("படி 1 & 2: ஆரம்ப கண்காணிப்பு", divider='gray')
        st.markdown("**படி 1: காணப்பட்ட அனைத்து உடல் அறிகுறிகளையும் தேர்ந்தெடுக்கவும்**")
        selected_signs = [sign for sign in SIGNS_TO_LOOK_FOR_TA if st.checkbox(sign, key=f"sign_{sign}")]
        st.markdown("**படி 2: தெரிவிக்கப்பட்ட அனைத்து அறிகுறிகளையும் தேர்ந்தெடுக்கவும்**")
        selected_symptoms = [symptom for symptom in SYMPTOMS_TO_ASK_FOR_TA if st.checkbox(symptom, key=f"symptom_{symptom}")]
        submitted = st.form_submit_button("அறிகுறிகளை மதிப்பீடு செய்யவும்")
        if submitted:
            st.session_state.patient_data['Observed Signs'] = selected_signs if selected_signs else "ஏதுமில்லை"
            st.session_state.patient_data['Reported Symptoms'] = selected_symptoms if selected_symptoms else "ஏதுமில்லை"
            st.session_state.step = 'hb_testing'
            st.rerun()

def show_hb_testing_form_ta(is_pregnant, bearer_token):
    with st.form("hb_testing_form_ta"):
        st.subheader("படி 3 & 4: சோதனை மற்றும் இணக்கம்", divider='gray')
        hb_value = st.number_input("ஹீமோகுளோபின் (Hb) மதிப்பை உள்ளிடவும் (g/dL):", min_value=2.0, max_value=20.0, value=None, step=0.1, placeholder="மதிப்பை உள்ளிடவும்...")
        st.radio("நோயாளி IFA மாத்திரைகளுக்கு இணங்குகிறாரா?", ("ஆம்", "இல்லை"), key="ifa_compliance", horizontal=True, index=None)
        st.info("IFA (இரும்பு-ஃபோலிக் அமிலம்) மாத்திரைகள் இரத்த சோகையைத் தடுக்கவும் சிகிச்சையளிக்கவும் நிலையான துணைப் பொருட்கள் ஆகும்.", icon="ℹ️")
        gestational_age = None
        if is_pregnant:
            gestational_age = st.number_input("கர்ப்பகால வயது (வாரங்களில்):", min_value=1, max_value=45, value=12, step=1)
            st.info("இது நோயாளி கர்ப்பமாக இருக்கும் வாரங்களின் எண்ணிக்கை.", icon="ℹ️")
        submitted = st.form_submit_button("AI-இயங்கும் ஆலோசனையைப் பெறுக")
        if submitted:
            if hb_value is None or st.session_state.ifa_compliance is None:
                st.error("அனைத்து புலங்களையும் நிரப்பவும்.")
                return
            st.session_state.patient_data['Haemoglobin Value (g/dL)'] = hb_value
            st.session_state.patient_data['IFA Compliance'] = st.session_state.ifa_compliance
            if is_pregnant:
                st.session_state.patient_data['Gestational Age (weeks)'] = gestational_age
            with st.spinner("பரிந்துரைகளைப் பெற்று, ஆரம்ப ஆலோசனைகளை உருவாக்குகிறோம்..."):
                vector_store = load_rag_components()
                if vector_store is None: return
                grade = get_anemia_grade_ta(hb_value, is_pregnant)
                st.session_state.patient_data['Anemia Grade'] = grade
                grade_display = grade if grade == "சாதாரணமானது" else f"{grade} இரத்த சோகை"
                rag_query = f"Management plan for a {'pregnant' if is_pregnant else 'non-pregnant'} patient with {grade} anemia."
                retrieved_docs = vector_store.similarity_search(rag_query, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
                patient_summary = "\n".join([f"- {key}: {', '.join(value) if isinstance(value, list) else value}" for key, value in st.session_state.patient_data.items()])
                filled_template_instruction = TEMPLATE_TA.format(
                    name=st.session_state.patient_data['Name'], age=st.session_state.patient_data['Age'],
                    pregnant_status='கர்ப்பிணி' if is_pregnant else 'கர்ப்பிணி அல்லாத',
                    gestation_status=f"{gestational_age} வார கர்ப்பத்துடன்" if is_pregnant else "",
                    symptoms=', '.join(st.session_state.patient_data['Reported Symptoms']) if isinstance(st.session_state.patient_data['Reported Symptoms'], list) else st.session_state.patient_data['Reported Symptoms'],
                    signs=', '.join(st.session_state.patient_data['Observed Signs']) if isinstance(st.session_state.patient_data['Observed Signs'], list) else st.session_state.patient_data['Observed Signs'],
                    hb_value=hb_value, grade_display=grade_display,
                    compliance='இணக்கம்' if st.session_state.ifa_compliance == 'ஆம்' else 'இணக்கமின்மை',
                    treatment="[சிகிச்சை]", diet_advice="[உணவு ஆலோசனை]"
                )
                user_prompt_content = f"""{USER_PROMPT_RULES_TA}\n\n**டெம்ப்ளேட்:** "{filled_template_instruction}"\n\n**நோயாளியின் நிலை:**\n{patient_summary}\n\n**வழிகாட்டுதல்களிலிருந்து பெறப்பட்ட மருத்துவச் சூழல்:**\n---\n{retrieved_context}\n---"""
                payload = {"model": MODEL_ID, "messages": [{"role": "system", "content": SYSTEM_PROMPT_TA}, {"role": "user", "content": user_prompt_content}], "temperature": 0.1}
                headers = {"Authorization": bearer_token, "Content-Type": "application/json"}
                try:
                    r = requests.post(LLM_API_URL, headers=headers, json=payload, timeout=60)
                    r.raise_for_status()
                    assistant_reply = r.json()["choices"][0]["message"]["content"].strip()
                    st.session_state.messages = [{"role": "assistant", "content": assistant_reply}]
                    st.session_state.step = 'chat_interface'
                except Exception as e:
                    st.error(f"ஓர் எதிர்பாராத பிழை ஏற்பட்டது: {e}")
            st.rerun()

def show_chat_interface_ta(bearer_token):
    st.subheader("💬 AI உதவியாளர் அரட்டை", divider='blue')
    st.sidebar.header("நோயாளி சுருக்கம்")
    for key, value in st.session_state.patient_data.items():
        st.sidebar.markdown(f"**{key}:** {', '.join(value) if isinstance(value, list) else value}")
    if st.button("புதிய மதிப்பீட்டைத் தொடங்கவும்"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                col1, col2 = st.columns([4, 1])
                with col1: st.markdown(message["content"])
                with col2:
                    if st.button("கேட்க 🔊", key=f"tts_{i}"):
                        generate_and_play_audio_ta(message["content"], bearer_token)
            else:
                st.markdown(message["content"])
    if st.session_state.get("audio_player"):
        st.audio(st.session_state.audio_player, format='audio/wav')
        st.session_state.audio_player = None
    if prompt := st.chat_input("ஒரு பின்தொடர் கேள்வியைக் கேட்கவும்..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("சிந்திக்கிறேன்..."):
            system_prompt = "நீங்கள் சஹேலி, ஒரு பயனுள்ள மருத்துவ உதவியாளர், ஒரு உரையாடலைத் தொடர்கிறீர்கள். நோயாளி சூழல் மற்றும் உரையாடல் வரலாற்றின் அடிப்படையில் பயனரின் சமீபத்திய கேள்விக்கு பதிலளிக்கவும். உங்கள் பதிலை தமிழில் வைத்து உதவியாக இருங்கள்."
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
                st.error(f"பதிலைப் பெற முடியவில்லை: {e}")

# --- Tamil App Main Workflow ---
def run_tamil_app(bearer_token):
    st.title("சஹேலி 🩺: AI-இயங்கும் முடிவு ஆதரவு")
    st.markdown("இரத்த சோகையை நிர்வகிக்க முன்னணி சுகாதாரப் பணியாளர்களுக்கான RAG-இயக்கப்பட்ட கருவி.")
    st.divider()

    if 'step' not in st.session_state:
        st.session_state.step = 'initial_info'

    if st.session_state.step == 'initial_info':
        st.header("நோயாளி விவரங்கள்", divider='rainbow')
        show_initial_info_form_ta()
    elif st.session_state.step == 'signs_symptoms':
        status = st.session_state.patient_data.get('Pregnant', '')
        st.header(f"{'கர்ப்பிணி' if status == 'ஆம்' else 'கர்ப்பிணி அல்லாத'} நோயாளிக்கான மதிப்பீடு", divider='rainbow')
        show_signs_and_symptoms_form_ta()
    elif st.session_state.step == 'hb_testing':
        status = st.session_state.patient_data.get('Pregnant', '')
        st.header(f"{'கர்ப்பிணி' if status == 'ஆம்' else 'கர்ப்பிணி அல்லாத'} நோயாளிக்கான மதிப்பீடு", divider='rainbow')
        show_hb_testing_form_ta(is_pregnant=(status == 'ஆம்'), bearer_token=bearer_token)
    elif st.session_state.step == 'chat_interface':
        status = st.session_state.patient_data.get('Pregnant', '')
        st.header(f"{'கர்ப்பிணி' if status == 'ஆம்' else 'கர்ப்பிணி அல்லாத'} நோயாளிக்கான மதிப்பீடு", divider='rainbow')
        show_chat_interface_ta(bearer_token=bearer_token)

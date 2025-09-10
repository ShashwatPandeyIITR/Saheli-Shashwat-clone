import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="SAHELI Decision Support",
    page_icon="🩺",
    layout="centered"
)

# --- Data from Images ---
SIGNS_TO_LOOK_FOR = [
    "Pale inner rims of lower eye lid", "Pale Tongue", "Pale/Whitish Skin",
    "Pale/Whitish Palm", "Pale and/or Brittle nails"
]
SYMPTOMS_TO_ASK_FOR = [
    "Dizziness/ tiredness", "Rapid heart rate", "Shortness of breath",
    "Headache", "Difficulty in concentrating", "Leg cramps"
]

# --- Treatment Logic Functions ---
def get_pregnant_treatment_action(hb_value, gestation_age):
    """
    Determines the action for a pregnant patient based on Hb value and gestational age.
    """
    if hb_value > 11:
        return "Normal. Prophylaxis (preventive): One tablet of IFA (60 mg of elemental iron and 500 mcg of Folic acid) after the first trimester."
    elif 10 <= hb_value <= 10.9:
        return "Mild Anemia. Action: Two Tablets of IFA."
    elif 7 <= hb_value < 10:
        if gestation_age < 34:
            return "Moderate Anemia. Action: Two Tablets of IFA and Adherence to IFA medication. Refer to Health Facility for IV Iron sucrose injection if no improvement."
        else:
            return "Moderate Anemia. Action: Refer to Health Facility for IV Iron sucrose injection."
    elif hb_value < 7:
        if hb_value >= 5:
            if gestation_age < 34:
                return "Severe Anemia. Action: Immediate referral to Health Facility for IV Iron sucrose."
            else:
                return "Severe Anemia. Action: Immediate Hospitalization for Blood Transfusion."
        else:
            return "Very Severe Anemia. Action: Immediate Hospitalization for Blood Transfusion at any gestational age."
    return "Could not determine action. Please consult a doctor."

def get_non_pregnant_treatment_action(hb_value):
    """
    Determines the action for a non-pregnant patient based on Hb value.
    """
    if hb_value > 12:
        return "Normal. Action: Diet rich in iron. Weekly IFA (60mg of Elemental iron and 500 mcg of Folic acid)."
    elif 11 <= hb_value <= 11.9:
        return "Mild Anemia. Action: Two IFA daily for three months."
    elif 8 <= hb_value <= 10.9:
        return "Moderate Anemia. Action: Two IFA daily for three months."
    elif hb_value < 8:
        return "Severe Anemia. Action: Refer to Health Facility for IV Iron sucrose/ Blood transfusion."
    return "Could not determine action. Please consult a doctor."

# --- UI Functions ---
def show_signs_and_symptoms_form():
    """Displays the form for Step 1 and 2."""
    with st.form("signs_symptoms_form"):
        st.subheader("Step 1 & 2: Initial Observation", divider='gray')
        
        with st.expander("**Step 1: Look for these Physical Signs**", expanded=True):
            st.markdown("\n".join(f"- {sign}" for sign in SIGNS_TO_LOOK_FOR))
        physical_signs = st.radio("Are any of the above signs present?", ("Yes", "No"), index=None, horizontal=True, key="physical_signs")

        with st.expander("**Step 2: Ask for these Symptoms**", expanded=True):
            st.markdown("\n".join(f"- {symptom}" for symptom in SYMPTOMS_TO_ASK_FOR))
        symptoms = st.radio("Does the patient report any of the above symptoms?", ("Yes", "No"), index=None, horizontal=True, key="symptoms")

        submitted = st.form_submit_button("Evaluate Signs & Symptoms")
        if submitted:
            if not physical_signs or not symptoms:
                st.error("Please answer both questions before proceeding.")
                return

            st.session_state.patient_data['Physical Signs Present'] = physical_signs
            st.session_state.patient_data['Symptoms Reported'] = symptoms

            if physical_signs == 'No' and symptoms == 'No':
                st.session_state.step = 'final_evaluation_no_test'
            else:
                st.session_state.step = 'hb_testing'
            st.rerun()

def show_hb_testing_form(is_pregnant):
    """Displays the form for Step 3 (and 4 if pregnant)."""
    with st.form("hb_testing_form"):
        st.subheader("Step 3: Haemoglobin (Hb) Testing", divider='gray')
        st.warning("Please perform Hb testing now using a digital hemoglobinometer.", icon="🔬")
        hb_value = st.number_input("Enter Hemoglobin (Hb) value (g/dL):", min_value=2.0, max_value=20.0, value=None, step=0.1, placeholder="Enter value...")

        gestational_age = None
        if is_pregnant:
            st.subheader("Step 4: Gestational Age", divider='gray')
            gestational_age = st.number_input("What is the Gestational Age (in weeks)?", min_value=1, max_value=45, value=12, step=1)

        submitted = st.form_submit_button("Determine Treatment Action")
        if submitted:
            if hb_value is None:
                st.error("Please enter the Haemoglobin value to proceed.")
                return
            
            st.session_state.patient_data['Haemoglobin Value (g/dL)'] = hb_value
            if is_pregnant:
                st.session_state.patient_data['Gestational Age (weeks)'] = gestational_age
                action = get_pregnant_treatment_action(hb_value, gestational_age)
            else:
                action = get_non_pregnant_treatment_action(hb_value)
            
            st.session_state.patient_data['Action to be Taken'] = action
            st.session_state.step = 'final_evaluation_with_test'
            st.rerun()

def show_final_evaluation():
    """Displays the final assessment and action plan."""
    st.subheader("📋 Final Assessment and Action Plan", divider='blue')
    
    if st.session_state.step == 'final_evaluation_no_test':
        st.success("Patient shows no signs or symptoms of Anemia. No Hemoglobin testing is required at this time.", icon="✅")
    else:
        for key, value in st.session_state.patient_data.items():
            st.write(f"- **{key}:** {value}")
        st.success(f"**Action to be Taken:** {st.session_state.patient_data.get('Action to be Taken', 'N/A')}", icon="💡")
    
    if st.button("Start New Assessment"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# --- App Header ---
st.title("SAHELI 🩺: FLW Decision Support Tool")
st.markdown("""
This tool helps Frontline Health Workers (FLWs) capture essential patient information
to enable timely, evidence-based clinical decisions for Anemia management.
""")
st.divider()

# --- Main Workflow ---
if 'step' not in st.session_state:
    st.session_state.step = 'select_pregnancy'
    st.session_state.patient_data = {}

if st.session_state.step == 'select_pregnancy':
    is_pregnant_radio = st.radio(
        "**Is the patient pregnant?**",
        ("Yes", "No"),
        index=None,
        horizontal=True,
        key="is_pregnant_radio"
    )
    if is_pregnant_radio:
        st.session_state.patient_data['Pregnant'] = is_pregnant_radio
        st.session_state.step = 'signs_symptoms'
        st.rerun()

elif st.session_state.step == 'signs_symptoms':
    is_pregnant_status = st.session_state.patient_data.get('Pregnant')
    st.header(f"Assessment for {is_pregnant_status} Patient", divider='rainbow')
    show_signs_and_symptoms_form()

elif st.session_state.step == 'hb_testing':
    is_pregnant_status = st.session_state.patient_data.get('Pregnant')
    st.header(f"Assessment for {is_pregnant_status} Patient", divider='rainbow')
    show_hb_testing_form(is_pregnant=(is_pregnant_status == 'Yes'))

elif 'final_evaluation' in st.session_state.step:
    is_pregnant_status = st.session_state.patient_data.get('Pregnant')
    st.header(f"Assessment for {is_pregnant_status} Patient", divider='rainbow')
    show_final_evaluation()

# --- Footer ---
st.markdown("---")
st.write("Powered by SAHELI LLM Solution")

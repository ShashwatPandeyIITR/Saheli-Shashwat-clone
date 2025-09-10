import streamlit as st # Import Streamlit
import requests
import json
from dotenv import load_dotenv
import os
import base64

# Load environment variables (ensure .env file is accessible by Streamlit)
load_dotenv()

st.title("Text-to-Speech with Krutrim TTS")

# Input text for TTS
input_text = st.text_area(
    "Enter text to convert to speech:",
    "From the beginning of the 19th century, the British East India Company's gradual expansion and consolidation of power brought a major change in taxation and agricultural policies. They were very good at it",
    height=150
)

# Dropdown for language selection (if your API supports multiple)
input_language = st.selectbox(
    "Select input language:",
    ["hi", "kn", "te", "en", "ta"] # Example languages, adjust based on API support
)

# Dropdown for speaker selection (if your API supports multiple)
input_speaker = st.selectbox(
    "Select speaker:",
    ["male", "female"] # Example speakers, adjust based on API support
)

if st.button("Generate Speech"):
    url = "https://cloud.olakrutrim.com/v1/audio/generations/krutrim-tts"
    headers = {
        "Content-Type": "application/json",
        "Authorization": os.getenv("BEARER_TOKEN")
    }
    payload = {
        "modelName": "tts",
        "input_text": input_text,
        "input_language": input_language,
        "input_speaker": input_speaker
    }

    try:
        with st.spinner("Generating audio..."):
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()  # Raise an error for HTTP failure codes

        x = response.json()
        base64_audio = x["output"]

        # Decode the base64 audio data
        audio_data = base64.b64decode(base64_audio)

        # Play the audio directly in Streamlit
        st.audio(audio_data, format='audio/wav')
        st.success("Audio generated successfully!")

    except requests.exceptions.RequestException as e:
        st.error(f"Error generating audio: {e}")
    except KeyError:
        st.error("Error: 'output' key not found in the API response. Please check the API documentation.")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
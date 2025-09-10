import streamlit as st
import requests
import json
import io
import os
from dotenv import load_dotenv

# Load environment variables from a .env file
load_dotenv()

def transcribe_audio(audio_data):
    """
    Sends audio data to the Krutrim API for transcription.
    
    Args:
        audio_data: The bytes-like object from st.audio_input.
    
    Returns:
        The transcribed text or an error message.
    """
    url = "https://cloud.olakrutrim.com/api/v1/languagelabs/transcribe/upload"

    payload = {'lang_code': 'eng'}
    
    files = {
        'file': ('audio.wav', io.BytesIO(audio_data), 'audio/wav')
    }
    
    headers = {
        'Authorization': os.getenv("BEARER_TOKEN"),
    }
    
    try:
        response = requests.post(url, headers=headers, data=payload, files=files)
        response.raise_for_status()
        
        result = response.json()
        if result.get("status") == "success":
            return result["data"]["text"][0]
        else:
            return f"API Error: {result.get('message', 'Unknown error')}"

    except requests.exceptions.RequestException as e:
        return f"Request failed: {e}"
    except json.JSONDecodeError:
        return f"Failed to parse JSON response: {response.text}"

# --- Streamlit App UI ---
st.set_page_config(page_title="Krutrim Audio Transcription", layout="wide")

st.title("🗣️ Krutrim Audio Transcription App")
st.markdown("Upload or record audio to get the transcribed text. Your API key is loaded from a `.env` file.")

api_key = os.getenv("BEARER_TOKEN")

st.divider()

# Audio input widget
audio_file = st.audio_input("Upload an audio file (.wav, .mp3) or record one")

if st.button("Transcribe Audio"):
    if not api_key:
        st.error("API key not found. Please set the 'BEARER_TOKEN' in your .env file.")
    elif audio_file:
        with st.spinner("Transcribing..."):
            transcribed_text = transcribe_audio(audio_file.read())
            
            if "API Error" in transcribed_text or "Request failed" in transcribed_text:
                st.error(transcribed_text)
            else:
                st.subheader("Transcribed Text:")
                st.success(transcribed_text)
    else:
        st.warning("Please upload or record an audio file first.")

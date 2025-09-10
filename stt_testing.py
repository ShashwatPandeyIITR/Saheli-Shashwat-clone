import requests
import json
from dotenv import load_dotenv
import os
import base64 # Import the base64 module

load_dotenv()

url = 'https://cloud.olakrutrim.com/v1/generations/audio/dhawni'

headers = {
    'Content-Type': 'application/json',
    'Authorization': os.getenv("BEARER_TOKEN")
}

# --- Conversion of .wav to Base64 ---
wav_file_path = r'output_audio.wav'

try:
    with open(wav_file_path, 'rb') as audio_file:
        audio_bytes = audio_file.read()
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
except FileNotFoundError:
    print(f"Error: The file '{wav_file_path}' was not found.")
    exit()
except Exception as e:
    print(f"An error occurred while reading or encoding the audio file: {e}")
    exit()

# Prepare the payload
payload = {
    "modelName": "dhwani",
    "audio_base64": audio_base64,
    "task_type": "s2tt_en_mar"
}

# Make the POST request
response = requests.post(url, headers=headers, json=payload)

# Handle the response
if response.status_code == 200:
    response_data = response.json()
    print(json.dumps(response_data, indent=4, ensure_ascii=False))
else:
    print(f"Request failed with status code {response.status_code}: {response.text}")
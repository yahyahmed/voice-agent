import os
import tempfile
import streamlit as st
from gtts import gTTS
import whisper
from langdetect import detect as langdetect_detect
import subprocess
import numpy as np
import sounddevice as sd
import soundfile as sf
import time
import shutil
import librosa
import torch
from scipy.io import wavfile

st.set_page_config(page_title="Live Voice Agent — English/Luganda", layout="centered")

st.title("🎤 Live Voice Agent — Uganda English & Luganda")

st.markdown(
    "**Record live from your microphone** or upload audio. AI-powered responses in **Luganda** and **Ugandan English**."
)

# Create a temp directory in the project for audio files
temp_dir = os.path.join(os.getcwd(), ".audio_temp")
if not os.path.exists(temp_dir):
    os.makedirs(temp_dir)

# Load Whisper model once
@st.cache_resource
def load_whisper_model():
    """Load Whisper model (base model, ~140MB)"""
    return whisper.load_model("base", device="cpu")

model = load_whisper_model()

# Load OpenAI API key for intelligent responses (set via environment variable)
openai_api_key = os.getenv("OPENAI_API_KEY", "")

st.markdown("---")

with st.expander("ℹ️ Instructions"):
    st.markdown(
        "**🎙️ How it works:**\n\n"
        "1. **Record Audio** - Click Start, then speak, then click Stop\n"
        "   - Full manual control over when recording starts and stops\n"
        "   - Perfect for short messages or long speeches\n"
        "   - Max 120 seconds per recording\n\n"
        "2. **Upload File** - Use an existing audio file (WAV, MP3, M4A, OGG, FLAC)\n\n"
        "3. **Get AI Response** - Get intelligent answers to your questions\n"
        "   - In the same language (Luganda or English)\n"
        "   - With natural Ugandan accent\n\n"
        "**Supported Languages:**\n"
        "- 🇺🇬 **Luganda** (lg) - Traditional Uganda language\n"
        "- 🇬🇧 **Ugandan English** (en) - East African English accent"
    )

st.markdown("---")

# ============= RECORDING WITH START/STOP BUTTONS =============
st.subheader("🎙️ Record Audio (Start / Stop Control)")

sample_rate = 16000  # Hz

# Initialize session state for recording
if 'recording' not in st.session_state:
    st.session_state['recording'] = False
if 'audio_stream' not in st.session_state:
    st.session_state['audio_stream'] = None
if 'frames' not in st.session_state:
    st.session_state['frames'] = []

def start_recording():
    """Start recording audio"""
    st.session_state['recording'] = True
    st.session_state['frames'] = []

def stop_recording():
    """Stop recording and save audio"""
    st.session_state['recording'] = False
    
    if st.session_state['frames']:
        # Concatenate all frames
        audio_data = np.concatenate(st.session_state['frames'], axis=0)
        
        # Save to temp directory
        audio_filename = os.path.join(temp_dir, "recorded_audio.wav")
        sf.write(audio_filename, audio_data, sample_rate)
        
        # Store in session state
        st.session_state['recorded_audio'] = audio_filename
        
        st.success(f"✅ Recording saved! ({len(audio_data)/sample_rate:.1f}s)")
        st.audio(audio_filename, format="audio/wav")
        st.info("Click **🚀 Process & Get Response** below to process your recording.")

# Create two columns for Start and Stop buttons
col1, col2 = st.columns(2)

with col1:
    if st.button("🔴 Start Recording", use_container_width=True, key="start_btn"):
        start_recording()
        st.info("🎙️ **Recording started...** Click Stop when done speaking!")

with col2:
    if st.button("⏹️ Stop Recording", use_container_width=True, key="stop_btn"):
        if st.session_state['recording']:
            stop_recording()
        else:
            st.warning("⚠️ No recording in progress. Click Start Recording first!")

# Show recording status
if st.session_state['recording']:
    st.info("🔴 **RECORDING IN PROGRESS...** Click Stop Recording when done.")
    
    # Record audio in real-time
    chunk_size = int(sample_rate * 0.5)  # 500ms chunks
    status_placeholder = st.empty()
    
    try:
        while st.session_state['recording']:
            # Record a chunk
            chunk = sd.rec(chunk_size, samplerate=sample_rate, channels=1, dtype='float32')
            sd.wait()
            st.session_state['frames'].append(chunk)
            
            # Update display
            total_duration = len(st.session_state['frames']) * 0.5
            status_placeholder.metric("Recording Duration", f"{total_duration:.1f}s")
            
            # Safety limit: max 120 seconds
            if total_duration > 120:
                st.warning("⚠️ Max recording time (120s) reached. Stopping...")
                st.session_state['recording'] = False
                stop_recording()
                break
    
    except Exception as e:
        st.error(f"❌ Recording error: {e}")
        st.session_state['recording'] = False

st.markdown("---")

# ============= FILE UPLOAD =============
st.subheader("📁 Or Upload an Audio File")
uploaded_file = st.file_uploader("Choose audio file", type=["wav", "mp3", "m4a", "ogg", "flac"])

if uploaded_file is not None:
    st.success("✅ File uploaded!")
    st.audio(uploaded_file)
    
    # Save uploaded file to temp directory
    audio_filename = os.path.join(temp_dir, "uploaded_audio.wav")
    with open(audio_filename, 'wb') as f:
        f.write(uploaded_file.read())
    
    st.session_state['recorded_audio'] = audio_filename
    st.info("Click **🚀 Process & Get Response** to analyze.")

st.markdown("---")

# ============= AI RESPONSE GENERATION =============
def generate_ai_response(user_input, language="en"):
    """Generate intelligent AI response to user input"""
    # Try using OpenAI API if available
    if openai_api_key and openai_api_key.strip():
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_api_key)
            
            system_prompt = "You are a helpful voice assistant for Uganda. Answer questions in a friendly, concise manner (1-2 sentences max for voice output). Be conversational and warm."
            if language == "lg":
                system_prompt += " Respond in Luganda if the user is asking in Luganda."
            else:
                system_prompt += " Respond in Ugandan English with natural accent."
            
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input}
                ],
                temperature=0.7,
                max_tokens=150
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            pass  # Fall through to rule-based responses
    
    # Use rule-based responses
    user_lower = user_input.lower().strip()
    
    # Luganda responses
    if language == "lg":
        luganda_responses = {
            "webale": "Webale nnyo okukola kino. Nkukakaasa ng'oyambe.",
            "kale": "Kale mu ekiro. Onogela ki?",
            "ssebo": "Ssebo, mbikira ku kye goba.",
            "namulongo": "Namulongo! Wava wa?",
            "kampala": "Kampala ye mvejje ya Uganda. Kifo kya bantu bwa nyo.",
            "kabaka": "Kabaka ye kabaka wa Buganda. Ye munene ku bantu ba Luganda.",
            "luganda": "Luganda lulimi lwa Buganda. Kika kya bantu abaagala okukamba Luganda.",
            "nyo": "Kitufu nyo! Nkukakaasa ng'oyambe.",
            "bamayi": "Bamayi ba Uganda baliwo. Bakunyumiriza ng'ensolo.",
            "kampus": "Makerere ye university ey'okuwayo mu Uganda.",
        }
        for key, response in luganda_responses.items():
            if key in user_lower:
                return response
        # Generic Luganda response
        return "Kitegeeza okukoza. Nzekera okunoonya okukamba mu Luganda."
    
    # English responses
    else:
        english_responses = {
            "hello": "Hello! Welcome to Voice Agent Uganda. How can I help you today?",
            "hi": "Hi there! I'm here to assist you with any questions.",
            "how are you": "I'm doing great, thanks for asking! What can I help you with?",
            "what is": "That's a great question. Let me help you understand that better.",
            "who are you": "I'm your Voice Assistant for Uganda, powered by AI and speaking Ugandan English. Happy to help!",
            "thank you": "You're very welcome! I'm always here to assist you.",
            "bye": "Goodbye! It was wonderful talking with you. Take care!",
            "uganda": "Uganda is a beautiful East African nation known for its friendly people, stunning landscapes, and rich culture.",
            "kampala": "Kampala is the vibrant capital of Uganda. It's a lively city with great food, culture, and history.",
            "how": "I'd be happy to help you with that! Please tell me more details.",
            "why": "That's an interesting question! Let me think about that for you.",
            "what": "Great question! I can help you understand more about that.",
            "weather": "Uganda has a tropical climate. Kampala is usually warm and pleasant year-round.",
            "help": "I can answer questions and have conversations with you in both English and Luganda!",
            "time": "I don't have access to real-time information, but you can check your device for the current time.",
        }
        for key, response in english_responses.items():
            if key in user_lower:
                return response
        # Generic English response
        return "That's an interesting question! I'd be happy to help you explore that further. Feel free to ask me anything about Uganda or beyond."

# ============= PROCESS AUDIO & GENERATE RESPONSE =============
st.subheader("🚀 Process & Get Response")

if st.button("🚀 Transcribe & Generate Response", use_container_width=True, key="process_btn"):
    # Check if audio exists
    audio_path = st.session_state.get('recorded_audio')
    
    if not audio_path:
        st.error("❌ No audio available. Please record or upload audio first.")
        st.stop()
    
    if not os.path.exists(audio_path):
        st.error(f"❌ Audio file not found: {audio_path}")
        st.session_state['recorded_audio'] = None
        st.stop()
    
    # Verify the file has content
    file_size = os.path.getsize(audio_path)
    if file_size < 1000:
        st.error(f"❌ Audio file too small ({file_size} bytes). Please record with clearer speech.")
        st.stop()
    
    st.info(f"📂 Processing audio file ({file_size} bytes)...")
    
    with st.spinner("⏳ Transcribing with Whisper..."):
        try:
            transcription = None
            detected_lang = None

            # Use local Whisper - auto-detect language
            try:
                st.info("📝 Converting speech to text...")
                # Load audio into memory to bypass Windows path issues
                audio_data, sr = sf.read(audio_path)
                
                # Convert to float32 and ensure correct dtype
                audio_data = np.asarray(audio_data, dtype=np.float32)
                
                # Resample to 16kHz if needed
                if sr != 16000:
                    audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
                
                result = model.transcribe(audio_data, language=None, fp16=False, verbose=False)
                
                transcription = result.get("text", "").strip()
                detected_lang = result.get("language", None)
                st.success("✅ Transcription complete!")
            except Exception as e:
                st.error(f"❌ Transcription error: {e}")
                st.warning("Please try again with clearer speech.")
                st.stop()

            if not transcription or len(transcription.strip()) == 0:
                st.warning("⚠️ No speech detected. Please try again with clearer speech.")
                st.stop()

            # Display what the user said
            st.markdown("### 📝 You said:")
            st.write(f"**{transcription}**")
            
            st.markdown("### 🌍 Detected Language:")
            st.write(f"**{detected_lang if detected_lang else 'Unknown'}**")

            # ============= LANGUAGE DETECTION =============
            lang_code = None
            
            # Priority 1: Whisper detected language
            if detected_lang:
                detected_lower = detected_lang.lower()
                if detected_lower == "lg" or "luganda" in detected_lower:
                    lang_code = "lg"
                elif detected_lower == "en" or "english" in detected_lower:
                    lang_code = "en"
            
            # Priority 2: Keyword heuristic for Luganda
            if not lang_code:
                luganda_keywords = [
                    "webale", "yosaano", "ssebo", "jjajja", "kale", "mulungi", "kyono", 
                    "nyo", "okwata", "bamaanyi", "kabaka", "luganda", "ganda", "omulenzi",
                    "omukazi", "nnabagereka", "kampala", "yekka", "nkosi", "katonda"
                ]
                if any(k in transcription.lower() for k in luganda_keywords):
                    lang_code = "lg"
                else:
                    lang_code = "en"
            
            # Priority 3: langdetect fallback
            if not lang_code:
                try:
                    langdetect_result = langdetect_detect(transcription)
                    if langdetect_result.lower().startswith("lg"):
                        lang_code = "lg"
                    elif langdetect_result.lower().startswith("en"):
                        lang_code = "en"
                except:
                    pass
            
            # Default to English
            if not lang_code:
                lang_code = "en"

            st.markdown("### 🎯 Response Language:")
            lang_display = "**Luganda** 🇺🇬" if lang_code == "lg" else "**Ugandan English** 🇬🇧"
            st.write(lang_display)

            # ============= AI RESPONSE GENERATION =============
            st.markdown("---")
            st.markdown("### 💭 Generating AI Response...")
            
            with st.spinner("🤖 Thinking..."):
                ai_response = generate_ai_response(transcription, lang_code)
            
            st.markdown("### 🤖 AI Response:")
            st.write(f"**{ai_response}**")
            st.session_state['ai_response'] = ai_response

            # ============= TEXT-TO-SPEECH =============
            st.markdown("---")
            st.markdown("### 🔊 Generating Voice Response with Ugandan Accent...")
            
            tts_filename = os.path.join(temp_dir, "tts_output.wav")
            tts_generated = False
            
            try:
                st.info(f"🎤 Converting response to speech ({lang_code})...")
                
                # Use Facebook MMS TTS for Luganda with Ugandan accent
                if lang_code == "lg":
                    try:
                        from transformers import VitsModel, AutoTokenizer
                        
                        st.info("⏳ Loading Facebook MMS TTS for Luganda...")
                        model_tts = VitsModel.from_pretrained("facebook/mms-tts-lug")
                        tokenizer_tts = AutoTokenizer.from_pretrained("facebook/mms-tts-lug")
                        
                        st.info("🎤 Generating Luganda speech with Ugandan accent...")
                        inputs = tokenizer_tts(ai_response, return_tensors="pt")
                        
                        with torch.no_grad():
                            output = model_tts(**inputs).waveform
                        
                        # Save audio using scipy (reliable)
                        audio_np = output.cpu().numpy().squeeze()
                        
                        # Normalize audio
                        if np.max(np.abs(audio_np)) > 0:
                            audio_np = audio_np / np.max(np.abs(audio_np)) * 0.95
                        
                        # Convert to int16
                        audio_int16 = np.int16(audio_np * 32767)
                        wavfile.write(tts_filename, 16000, audio_int16)
                        
                        st.markdown("### 🎵 Voice Response (Ugandan Luganda):")
                        st.audio(tts_filename, format="audio/wav")
                        st.success("✅ **TTS: Facebook MMS (Luganda, Ugandan accent)**")
                        tts_generated = True
                        
                    except Exception as e:
                        st.warning(f"⚠️ MMS TTS error: {e}. Using English voice...")
                        try:
                            tts = gTTS(text=ai_response, lang="en", slow=False)
                            tts.save(tts_filename)
                            st.markdown("### 🎵 Voice Response:")
                            st.audio(tts_filename, format="audio/mpeg")
                            st.success("✅ **TTS: gTTS English (reading Luganda text)**")
                            tts_generated = True
                        except Exception as e2:
                            st.error(f"❌ TTS failed: {e2}")
                
                # Use Facebook MMS English TTS for Ugandan English accent
                elif lang_code == "en":
                    try:
                        from transformers import VitsModel, AutoTokenizer
                        
                        st.info("⏳ Loading Facebook MMS TTS for English...")
                        # MMS TTS English - supports East African English
                        model_tts = VitsModel.from_pretrained("facebook/mms-tts-eng")
                        tokenizer_tts = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
                        
                        st.info("🎤 Generating Ugandan English speech...")
                        inputs = tokenizer_tts(ai_response, return_tensors="pt")
                        
                        with torch.no_grad():
                            output = model_tts(**inputs).waveform
                        
                        # Save audio using scipy
                        audio_np = output.cpu().numpy().squeeze()
                        
                        # Normalize audio
                        if np.max(np.abs(audio_np)) > 0:
                            audio_np = audio_np / np.max(np.abs(audio_np)) * 0.95
                        
                        # Convert to int16
                        audio_int16 = np.int16(audio_np * 32767)
                        wavfile.write(tts_filename, 16000, audio_int16)
                        
                        st.markdown("### 🎵 Voice Response (Ugandan English):")
                        st.audio(tts_filename, format="audio/wav")
                        st.success("✅ **TTS: Facebook MMS (English, East African accent)**")
                        tts_generated = True
                        
                    except Exception as e:
                        st.warning(f"⚠️ MMS English TTS error: {e}. Using gTTS fallback...")
                        try:
                            tts = gTTS(text=ai_response, lang="en", slow=False)
                            tts.save(tts_filename)
                            st.markdown("### 🎵 Voice Response:")
                            st.audio(tts_filename, format="audio/mpeg")
                            st.success("✅ **TTS: gTTS English (fallback)**")
                            tts_generated = True
                        except Exception as e2:
                            st.error(f"TTS error: {e2}")
                        
            except Exception as e:
                st.error(f"❌ TTS error: {e}")

            if not tts_generated:
                st.error("❌ Could not generate voice. Check internet or system resources.")
            
            st.markdown("---")
            st.success("✅ **Complete!** You can record another message or upload a new file.")

        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")

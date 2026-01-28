# 🎤 Live Voice Agent — Uganda English & Luganda

A **real-time voice AI assistant** for Uganda that understands and responds in both **Luganda** and **Ugandan English** with native accent. Perfect for voice-based interactions without API dependencies.

## ✨ Features

### 🎙️ **Smart Recording**
- **Manual Start/Stop buttons** - Full control over when recording begins and ends
- **Supports short (3s) and long (120s) messages** - No limitations on duration
- **Real-time recording duration display** - See how long you've been recording
- **Windows, Mac, and Linux compatible** - Works on any OS with a microphone

### 🧠 **AI-Powered Responses**
- **Intelligent conversation** - Generates thoughtful answers to questions
- **ChatGPT integration (optional)** - Set `OPENAI_API_KEY` for unlimited AI responses
- **Fallback responses** - Smart rule-based answers for offline usage
- **Contextual knowledge** - Special responses for Uganda-related questions

### 🌍 **Language Support**
- **Luganda (lg)** - Traditional Ugandan language with native accent
- **Ugandan English (en)** - East African English with natural accent
- **Automatic detection** - Uses Whisper + keyword heuristics + langdetect
- **Responsive in user's language** - Replies in the same language spoken

### 🔊 **High-Quality Audio**
- **Luganda TTS**: Facebook MMS (`facebook/mms-tts-lug`) - Offline, natural pronunciation
- **English TTS**: Facebook MMS (`facebook/mms-tts-eng`) - East African accent
- **Fallback**: gTTS for reliability
- **16kHz audio processing** - Optimized for speech clarity

### 📝 **Speech Recognition**
- **OpenAI Whisper (base model)** - Accurate transcription in both languages
- **Offline processing** - Runs on CPU, no cloud dependency
- **Automatic language detection** - Detects Luganda vs English automatically

---

## 📋 Prerequisites

- **Python**: 3.8 or higher
- **Microphone**: Connected to your computer
- **RAM**: 4GB minimum (8GB recommended for smooth operation)
- **Storage**: ~1-2GB for model downloads (Whisper, MMS TTS models)
- **(Optional)** OpenAI API key for ChatGPT responses: [Get key](https://platform.openai.com/api-keys)

---

## 🚀 Installation

### 1. Clone/Download the Project
```bash
cd TTS-FINAL
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Set OpenAI API Key
For ChatGPT-powered responses:

**Windows (PowerShell):**
```powershell
$env:OPENAI_API_KEY = "your-key-here"
```

**Windows (Command Prompt):**
```cmd
set OPENAI_API_KEY=your-key-here
```

**macOS/Linux:**
```bash
export OPENAI_API_KEY="your-key-here"
```

---

## ▶️ Running the App

### Start the Application
```bash
streamlit run app.py
```

### Access the Web Interface
- Open browser automatically at: `http://localhost:8501`
- Or manually navigate to: `http://localhost:8501`

---

## 📖 How to Use

### 1. **Record Audio**
- Click **🔴 Start Recording** button
- Speak your message in **Luganda** or **English**
- Click **⏹️ Stop Recording** when done
- Recording is automatically saved

### 2. **Process Audio**
- Click **🚀 Transcribe & Generate Response** button
- App transcribes your speech
- Detects the language (Luganda or English)
- Generates an intelligent response

### 3. **Listen to Response**
- App converts response to speech in your language
- Uses native Ugandan accent
- Audio plays automatically in the interface

### Example Interactions

**English:**
```
You: "Hello, how are you?"
AI: "Hi there! I'm doing great, thanks for asking! What can I help you with?"
```

**Luganda:**
```
You: "Webale" (Thank you)
AI: "Webale nnyo okukola kino. Nkukakaasa ng'oyambe."
```

---

## 🏗️ Architecture

### Components

```
┌─────────────────────────────────────────────┐
│         Streamlit Web Interface              │
│  (Start/Stop Recording, Audio Playback)      │
└────────────────┬────────────────────────────┘
                 │
        ┌────────┴────────┐
        │                 │
    ┌───▼────┐      ┌────▼────┐
    │Sounddevice │      │Upload │
    │(Recording) │      │Files  │
    └───┬────┘      └────┬────┘
        │                │
        └────────┬───────┘
                 │
        ┌────────▼──────────┐
        │ Audio Processing   │
        │ (Normalization,    │
        │  Resampling)       │
        └────────┬──────────┘
                 │
        ┌────────▼──────────────────┐
        │ OpenAI Whisper (STT)       │
        │ - Transcription            │
        │ - Language Detection (lg/en)
        └────────┬──────────────────┘
                 │
        ┌────────▼──────────────────┐
        │ AI Response Generation      │
        │ - ChatGPT (if API key set) │
        │ - Fallback Rules (offline)  │
        └────────┬──────────────────┘
                 │
        ┌────────▼──────────────────────┐
        │ Text-to-Speech (TTS)           │
        │ - Facebook MMS (Luganda/Eng)   │
        │ - gTTS (Fallback)              │
        └────────┬──────────────────────┘
                 │
        ┌────────▼──────────────────┐
        │ Audio Output               │
        │ (WAV playback via Streamlit)
        └───────────────────────────┘
```

### Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **UI** | Streamlit 1.53.1 | Web interface |
| **Recording** | sounddevice | Microphone input |
| **Audio I/O** | soundfile, scipy | Audio file handling |
| **STT** | OpenAI Whisper (base) | Speech-to-text |
| **Language Detection** | Whisper + langdetect + keywords | Language identification |
| **AI** | OpenAI GPT-3.5 (optional) + rule-based fallback | Response generation |
| **TTS** | Facebook MMS (Luganda/English) + gTTS | Text-to-speech |
| **Audio Processing** | librosa, numpy, scipy | Normalization, resampling |
| **Deep Learning** | PyTorch 2.2.0, transformers | Model inference |

---

## 📦 Dependencies Explained

```
Core:
  streamlit          - Web UI framework
  torch              - Deep learning framework
  transformers       - Pre-trained models (Whisper, MMS TTS)
  
Speech Recognition:
  openai-whisper     - Speech-to-text (local, offline)
  
Text-to-Speech:
  transformers       - MMS TTS models
  gTTS               - Google Text-to-Speech (fallback)
  
Language Detection:
  langdetect         - Language identification
  
Audio Processing:
  sounddevice        - Microphone recording
  soundfile          - WAV file I/O
  librosa            - Audio resampling
  scipy              - Audio processing
  numpy              - Numerical operations
  
Optional:
  openai             - ChatGPT API (requires API key)
```

---

## 🔧 Configuration

### Recording Settings
Located in `app.py` (~line 60):
```python
sample_rate = 16000      # Audio quality (Hz)
max_duration = 120       # Max recording time (seconds)
```

### TTS Model Selection
- Luganda: `facebook/mms-tts-lug` (native Luganda pronunciation)
- English: `facebook/mms-tts-eng` (East African accent)
- Fallback: `gTTS` (if MMS models fail)

### Language Detection Priority
1. Whisper auto-detection (`en` or `lg`)
2. Keyword heuristics (Luganda keywords like "webale", "ssebo")
3. langdetect library
4. Default to English

---

## 🌐 Offline Usage

The app works **completely offline** without:
- ✅ No OpenAI API key needed
- ✅ No internet required for core functionality
- ✅ All models (Whisper, MMS TTS) run locally on CPU
- ✅ First run downloads models (~1-2GB)

**Optional online features:**
- ChatGPT responses (requires `OPENAI_API_KEY`)
- gTTS fallback (requires internet)

---

## 🐛 Troubleshooting

### Microphone Not Detected
```bash
# Test microphone
python -c "import sounddevice; print(sounddevice.query_devices())"
```

### Model Download Issues
Models auto-download on first use. If stuck:
```bash
# Manually download Whisper
python -c "import whisper; whisper.load_model('base')"

# Manually download MMS TTS
python -c "from transformers import VitsModel; VitsModel.from_pretrained('facebook/mms-tts-lug')"
```

### Out of Memory
Reduce model size:
- Use `tiny` instead of `base` Whisper (faster, less accurate)
- Increase RAM or close other applications

### gTTS Fallback Errors
- Requires internet connection
- Check firewall settings
- Luganda has limited gTTS support

---

## 📊 Performance

| Metric | Value | Notes |
|--------|-------|-------|
| **CPU Recording** | Real-time | No GPU needed |
| **Whisper (base)** | ~5-10s per minute of audio | CPU only |
| **MMS TTS** | ~2-5s per response | CPU only |
| **Total Latency** | ~10-20s per interaction | First run slower (model loading) |
| **Memory Usage** | ~2-3GB RAM | During operation |

---

## 🚀 Future Improvements

- [ ] Fine-tuned Luganda models for better accuracy
- [ ] Real-time streaming transcription
- [ ] Multi-turn conversation history
- [ ] Custom Luganda prompt engineering
- [ ] Voice activity detection (VAD) for auto-stop
- [ ] Speaker identification
- [ ] Conversation export to text/PDF

---

## 📜 License

This project is open source. Use freely for personal and commercial projects.

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Better Luganda language models
- Performance optimizations
- UI/UX enhancements
- Documentation improvements

---

## 📞 Support

For issues, questions, or suggestions:
- Check the troubleshooting section above
- Review Streamlit logs: `streamlit run app.py --logger.level=debug`
- Check Whisper documentation: https://github.com/openai/whisper
- Check Transformers documentation: https://huggingface.co/docs/transformers

---

## 🙏 Acknowledgments

- **OpenAI** - Whisper model
- **Meta AI** - Massively Multilingual Speech (MMS) TTS models
- **Streamlit** - Web application framework
- **HuggingFace** - Model hub and transformers library
- **Sunbird AI** - SALT model reference (optional upgrade)

---

**Made with ❤️ for Uganda 🇺🇬**

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import logging

import streamlit as st
from av.error import FFmpegError
from faster_whisper import WhisperModel


MODEL_NAME = "large-v3"
AUDIO_TYPES = ["opus", "ogg", "m4a", "mp3", "wav", "aac", "mp4", "webm", "flac", "oga"]


@st.cache_resource(show_spinner=False)
def load_model() -> WhisperModel:
    return WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")


def translate_audio(audio: BytesIO, model: WhisperModel) -> str:
    segments, _ = model.transcribe(
        audio,
        language="de",
        task="translate",
        vad_filter=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


st.set_page_config(page_title="Voice Note Translator")
st.title("Voice Note Translator")
st.caption("Swiss German audio → English text")
st.write("Choose one WhatsApp voice note from your computer. Translation runs locally.")
voice_note = st.file_uploader("Voice note", type=AUDIO_TYPES)
st.caption("The first translation downloads the model (about 3.1 GB). Later runs reuse it.")

if voice_note is None:
    st.session_state.pop("translation", None)
    st.stop()

if not voice_note.size:
    st.session_state.pop("translation", None)
    st.error("This file is empty. Choose the original voice note.")
    st.stop()

audio_data = voice_note.getbuffer()
file_digest = sha256(audio_data).hexdigest()
result = st.session_state.get("translation")
if result and result[0] != file_digest:
    st.session_state.pop("translation")
    result = None

if st.button("Translate to English", type="primary"):
    st.session_state.pop("translation", None)
    result = None

    try:
        with st.spinner("Loading the model. The first run downloads it before translating."):
            model = load_model()
    except Exception:
        logging.exception("Could not load the translation model")
        st.error(
            "The model could not load. Check your internet connection and available disk "
            "space for the first download. See the Terminal output for details."
        )
        st.stop()

    try:
        with st.spinner("Translating the voice note…"):
            english = translate_audio(BytesIO(audio_data), model)
    except (FFmpegError, ValueError):
        logging.exception("Could not decode or process the audio")
        st.error("This audio could not be processed. Try re-exporting the voice note or using another file.")
        st.stop()
    except Exception:
        logging.exception("Translation failed")
        st.error("Translation stopped before it finished. See the Terminal output for details.")
        st.stop()

    result = (file_digest, english)
    st.session_state["translation"] = result

if result is not None:
    english = result[1]
    if not english:
        st.warning("The model found no speech to translate in this file.")
        st.stop()

    st.subheader("English translation")
    st.text(english)
    st.download_button(
        "Download translation",
        data=english,
        file_name=f"{Path(voice_note.name).stem}_english.txt",
        mime="text/plain",
    )
    st.caption("Names and strongly regional expressions can come through incorrectly.")

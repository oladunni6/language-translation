from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import logging
from pathlib import Path

import streamlit as st
from av.error import FFmpegError

from translation import BASELINE, GermanToEnglish, SpeechLine, load_speech_model, recognize


AUDIO_TYPES = ["opus", "ogg", "m4a", "mp3", "wav", "aac", "mp4", "webm", "flac", "oga"]
MODEL_LABELS = {
    BASELINE: "Whisper large-v3 · direct to English",
    "swiss-turbo": "Swiss German Whisper Turbo",
    "flix": "Flix Swiss German Full",
}


@dataclass
class Result:
    lines: list[SpeechLine]
    english: str | None


@st.cache_resource(max_entries=1, show_spinner=False)
def speech_model(model_key: str):
    return load_speech_model(model_key)


@st.cache_resource(show_spinner=False)
def text_translator() -> GermanToEnglish:
    return GermanToEnglish()


def run_recognition(audio: BytesIO, model_key: str) -> list[SpeechLine] | None:
    if st.session_state.get("loaded_model") != model_key:
        speech_model.clear()
        st.session_state.pop("loaded_model", None)
    try:
        with st.spinner("Loading the speech model. First use downloads its weights."):
            model = speech_model(model_key)
            st.session_state["loaded_model"] = model_key
    except Exception:
        logging.exception("Could not load the speech model")
        st.error("The speech model could not load. Check disk space, memory, and the Terminal output.")
        return None

    try:
        with st.spinner("Processing the voice note…"):
            return recognize(audio, model, model_key)
    except (FFmpegError, ValueError):
        logging.exception("Could not process the audio")
        st.error("This audio could not be processed. Try re-exporting the original voice note.")
    except Exception:
        logging.exception("Speech recognition failed")
        st.error("Speech recognition stopped before finishing. See the Terminal output.")
    return None


def render_result(model_key: str, result: Result, stem: str) -> None:
    st.subheader(MODEL_LABELS[model_key])
    if not result.lines:
        st.warning("The model found no speech in this file.")
        return

    suffix = "" if model_key == BASELINE else f"_{model_key}"
    if result.english:
        st.text(result.english)
        st.download_button(
            "Download English",
            data=result.english,
            file_name=f"{stem}{suffix}_english.txt",
            mime="text/plain",
            key=f"{model_key}_english",
        )

    if model_key != BASELINE:
        transcript = "\n".join(
            f"[{int(line.start) // 60:02d}:{int(line.start) % 60:02d}] {line.text}"
            for line in result.lines
        )
        with st.expander("Timestamped Standard German transcript"):
            st.text(transcript)
            st.download_button(
                "Download German",
                data=transcript,
                file_name=f"{stem}{suffix}_german.txt",
                mime="text/plain",
                key=f"{model_key}_german",
            )


st.set_page_config(page_title="Voice Note Translator")
st.title("Voice Note Translator")
st.caption("Swiss German audio → English text")
st.write("Choose one voice note and try different models on the same audio. Processing runs locally.")
voice_note = st.file_uploader("Voice note", type=AUDIO_TYPES)
if voice_note is None or not voice_note.size:
    st.session_state.pop("file_digest", None)
    st.session_state.pop("results", None)
    if voice_note is not None:
        st.error("This file is empty. Choose the original voice note.")
    st.stop()

audio_data = voice_note.getbuffer()
file_digest = sha256(audio_data).hexdigest()
if st.session_state.get("file_digest") != file_digest:
    st.session_state["file_digest"] = file_digest
    st.session_state["results"] = {}
results = st.session_state["results"]

st.audio(voice_note.getvalue(), format=voice_note.type or "audio/wav")
model_key = st.selectbox("Speech model", list(MODEL_LABELS), format_func=MODEL_LABELS.__getitem__)
st.caption("First use downloads each model. Cached weights are reused on later runs.")

if st.button("Translate to English", type="primary"):
    result = results.get(model_key)
    if result is None:
        lines = run_recognition(BytesIO(audio_data), model_key)
        if lines is not None:
            english = " ".join(line.text for line in lines) if model_key == BASELINE else None
            result = results[model_key] = Result(lines, english)

    if model_key != BASELINE and result and result.lines and result.english is None:
        try:
            with st.spinner("Translating the German transcript into English…"):
                result.english = text_translator().translate(result.lines)
        except Exception:
            logging.exception("German-to-English translation failed")
            st.error("English translation failed. The German transcript is available below.")

stem = Path(voice_note.name).stem
if model_key != BASELINE and BASELINE in results and model_key in results:
    baseline_column, swiss_column = st.columns(2)
    with baseline_column:
        render_result(BASELINE, results[BASELINE], stem)
    with swiss_column:
        render_result(model_key, results[model_key], stem)
elif model_key in results:
    render_result(model_key, results[model_key], stem)

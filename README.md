# Voice Note Translator

A local Streamlit app for translating Swiss German voice notes into English. It compares direct speech translation with a two-step pipeline that produces a timestamped Standard German transcript before translating it into English. Inference runs on the CPU, and recordings stay on the computer.

## Run locally

Use Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501), choose one voice note, and click **Translate to English**. To compare, run **Whisper large-v3** first, then select **Swiss German Whisper Turbo** or **Flix Swiss German Full** and run the same note again. The app keeps both results for that upload and shows their English text side by side. Open the German transcript and use its timestamps to seek to the relevant part of the original audio.

English and German results are available as text downloads. To listen to an English download on macOS:

```bash
say -f ~/Downloads/"your-voice-note_english.txt"
```

## Models

| Option | Pipeline |
| --- | --- |
| Whisper large-v3 | [Faster-Whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) translates speech directly into English. |
| Swiss German Whisper Turbo | [gcoli’s Swiss German Turbo fine-tune](https://huggingface.co/gcoli/whisper-large-v3-turbo-swiss-german-mit) via its [CTranslate2 build](https://huggingface.co/malaxy/whisper-large-v3-turbo-swiss-german-ct2) produces Standard German. |
| Flix Swiss German Full | [Flix-AI’s Swiss German large-v3 fine-tune](https://huggingface.co/Flix-AI/flix-swissgerman-full) via its [CTranslate2 build](https://huggingface.co/malaxy/flix-swissgerman-ct2) also produces Standard German. |

Both Swiss German options use [Helsinki-NLP OPUS-MT German to English](https://huggingface.co/Helsinki-NLP/opus-mt-de-en) via a [CTranslate2 build](https://huggingface.co/Sams200/opus-mt-de-en) for the second step.

## Current limitations

- **Quality varies across notes.** Early tests produced mostly readable English on some recordings and garbled lines on others. Names, dates, idioms, and specialized terms need checking against the audio. Fluent English can still misrepresent what the speaker said.
- **The baseline uses Whisper’s German setting.** Whisper has no separate Swiss German language token. The Swiss German models are trained on dialect speech, and the Turbo model card describes parliamentary training data from Bern and Zürich. Performance on spontaneous WhatsApp speech still needs to be measured.
- **The intermediate transcript is in Standard German.** Dialect spellings and word choices may be normalized. Errors from recognition can carry into English, and translating short segments independently can lose context across segments.
- **Speed and memory depend on the machine.** Each checkpoint downloads on first use and is cached on disk. Baseline Whisper alone downloads about 3.1 GB. Model switching can take time even with cached weights. The app accepts one file at a time. Swiss German Turbo ran end to end on a short test clip. The Flix test process was killed in the development environment, so Flix still needs an end-to-end run on the target machine.
- **Evaluation is qualitative so far.** Compare the same audio across runs and verify names, numbers, omissions, and phrases whose meaning changes with a Swiss German speaker or a trusted reference transcript. Public examples should use recordings made for the project or samples licensed for redistribution.

Keep recordings and exports outside the repository or in the ignored `private/` folder. Results remain in the browser session until the file changes, the session closes, or you download them.

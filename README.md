# Voice Note Translator

A local Streamlit app that translates Swiss German WhatsApp voice notes into English text with Faster-Whisper `large-v3`. It runs inference on the CPU using INT8 and sends no recordings to a translation service.

## Run on a Mac

Use Python 3.12. In Terminal, open this folder and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser opens at [localhost:8501](http://localhost:8501). Choose a voice note and click **Translate to English**. You can read the result or download it as a text file. If you want to listen to the English translation on macOS, use Terminal with the downloaded file:

```bash
say -f ~/Downloads/"your-voice-note_english.txt"
```

The first translation downloads about 3.1 GB from Hugging Face. Later runs reuse the cached model. PyAV decodes WhatsApp Ogg/Opus and other supported formats using bundled FFmpeg libraries. Whisper uses its German language setting for Swiss German input. Regional expressions and names may need review.

## Version control

Keep recordings and translation exports outside the repository or in the ignored `private/` folder. The app holds the current result in the browser session and writes a text file only when you click the download button.

After trying the app locally, initialize Git from the project folder:

```bash
git init -b main
git add app.py README.md requirements.txt .gitignore .streamlit/config.toml
git commit -m "Build local Swiss German voice note translator"
```

Then create an empty GitHub repository, add it as `origin`, and push `main`.

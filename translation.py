from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import ctranslate2
import sentencepiece
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download


BASELINE = "large-v3"
SWISS_MODELS = {
    "swiss-turbo": (
        "malaxy/whisper-large-v3-turbo-swiss-german-ct2",
        "8840363171b010f348bb9709820305267b77d695",
    ),
    "flix": (
        "malaxy/flix-swissgerman-ct2",
        "7e41bc41f6b25b63a58cb8977aac4247ff42b657",
    ),
}


class SpeechLine(NamedTuple):
    start: float
    text: str


def load_speech_model(model_key: str) -> WhisperModel:
    model_path = BASELINE
    if model_key != BASELINE:
        repository, revision = SWISS_MODELS[model_key]
        model_path = snapshot_download(
            repository,
            revision=revision,
            allow_patterns=[
                "config.json", "model.bin", "preprocessor_config.json",
                "tokenizer.json", "vocabulary.json",
            ],
        )
    return WhisperModel(model_path, device="cpu", compute_type="int8")


def recognize(audio: BytesIO, model: WhisperModel, model_key: str) -> list[SpeechLine]:
    baseline = model_key == BASELINE
    segments, _ = model.transcribe(
        audio,
        language="de",
        task="translate" if baseline else "transcribe",
        vad_filter=baseline,
        condition_on_previous_text=baseline,
    )
    lines = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            lines.append(SpeechLine(segment.start, text))
    return lines


class GermanToEnglish:
    def __init__(self) -> None:
        model_path = Path(snapshot_download(
            "Sams200/opus-mt-de-en",
            revision="2208937e820c99e335e3be5f43de28eecffca51f",
            allow_patterns=[
                "config.json", "model.bin", "shared_vocabulary.json",
                "source.spm", "target.spm",
            ],
        ))
        self.translator = ctranslate2.Translator(str(model_path), device="cpu", compute_type="int8")
        self.source = sentencepiece.SentencePieceProcessor(model_file=str(model_path / "source.spm"))
        self.target = sentencepiece.SentencePieceProcessor(model_file=str(model_path / "target.spm"))

    def translate(self, lines: list[SpeechLine]) -> str:
        tokens = self.source.encode([line.text for line in lines], out_type=str, add_eos=True)
        results = self.translator.translate_batch(tokens, max_batch_size=16, max_input_length=512)
        return " ".join(self.target.decode(result.hypotheses[0]) for result in results).strip()

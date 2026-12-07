"""Local, document-grounded voice-assistant components for the Lumen Assure demo."""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any


DEMO_POLICIES = [
    {
        "source": "DEMO_health_policy.txt (fictional demo)",
        "text": (
            "Lumen Assure Health Secure pays eligible hospitalization expenses "
            "after a 30-day initial waiting period. The initial waiting period "
            "does not apply to treatment for an accident. Pre-existing diseases "
            "are covered after 36 months of continuous coverage. Cashless "
            "treatment is available at network hospitals after pre-authorization "
            "by Lumen Assure."
        ),
    },
    {
        "source": "DEMO_motor_policy.txt (fictional demo)",
        "text": (
            "Lumen Assure Motor Protect provides own-damage cover for accidental "
            "loss or damage to the insured vehicle, subject to policy terms and "
            "deductibles. The policyholder must notify Lumen Assure promptly "
            "after an accident and submit the claim form, driving licence, "
            "vehicle registration certificate, and repair estimates. Third-party "
            "liability cover is provided as stated in the policy schedule. "
            "Depreciation and mechanical breakdown are not covered unless an "
            "applicable add-on says otherwise."
        ),
    },
]

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}


def load_policy_documents(directory: str | Path) -> tuple[list[dict[str, str]], bool]:
    """Load TXT, Markdown, and PDF policies; return demo content only if none exist."""
    root = Path(directory)
    documents: list[dict[str, str]] = []
    if root.exists():
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in {".txt", ".md"}:
                text = path.read_text(encoding="utf-8").strip()
            elif suffix == ".pdf":
                try:
                    from pypdf import PdfReader
                except ImportError as exc:
                    raise RuntimeError(
                        "PDF policies require pypdf. Install requirements.txt."
                    ) from exc
                text = "\n".join(
                    page.extract_text() or "" for page in PdfReader(path).pages
                ).strip()
            else:
                continue
            if text:
                documents.append({"source": str(path), "text": text})
    if documents:
        return documents, False
    return [dict(doc) for doc in DEMO_POLICIES], True


class PolicyRetriever:
    """TF-IDF retrieval with a conservative score threshold and source metadata."""

    def __init__(
        self, documents: list[dict[str, str]], min_score: float = 0.08
    ) -> None:
        if not documents:
            raise ValueError("At least one policy document is required.")
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:
            raise RuntimeError(
                "scikit-learn is required. Install requirements.txt."
            ) from exc
        self.documents = documents
        self.min_score = min_score
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [document["text"] for document in documents]
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        from sklearn.metrics.pairwise import cosine_similarity

        query = query.strip()
        if not query:
            return []
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        ranked = sorted(
            enumerate(scores), key=lambda item: float(item[1]), reverse=True
        )[:top_k]
        return [
            {
                **self.documents[index],
                "score": float(score),
            }
            for index, score in ranked
            if score >= self.min_score
        ]


def _normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def _extractive_quote(
    query: str, evidence: list[dict[str, Any]], vectorizer: Any
) -> tuple[str, str]:
    from sklearn.metrics.pairwise import cosine_similarity

    best: tuple[float, str, str] = (0.0, "", "")
    for document in evidence:
        sentences = re.split(r"(?<=[.!?])\s+", document["text"].strip())
        sentences = [sentence.strip() for sentence in sentences if sentence.strip()]
        if not sentences:
            continue
        vectors = vectorizer.transform(sentences)
        scores = cosine_similarity(vectorizer.transform([query]), vectors).ravel()
        index = int(scores.argmax())
        if float(scores[index]) > best[0]:
            best = (float(scores[index]), sentences[index], document["source"])
    return best[1], best[2]


def _ollama_quote(
    query: str,
    evidence: list[dict[str, Any]],
    model: str,
    endpoint: str,
    timeout: float,
) -> tuple[str, str]:
    context = "\n\n".join(
        f"[{doc['source']}]\n{doc['text']}" for doc in evidence
    )
    prompt = (
        "Select the single sentence from the supplied policy excerpts that best "
        "answers the question. Return JSON only with keys answer_quote and source. "
        "answer_quote must be copied verbatim from one excerpt; source must exactly "
        "match its bracketed source. If no sentence answers the question, return "
        '{"answer_quote":"","source":""}. Do not add facts or paraphrase.\n\n'
        f"Question: {query}\n\nPolicy excerpts:\n{context}"
    )
    payload = json.dumps(
        {"model": model, "prompt": prompt, "stream": False, "format": "json"}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    content = json.loads(result["response"])
    quote = content.get("answer_quote", "")
    source = content.get("source", "")
    normalized_quote = _normalized_text(quote)
    matching_source = next(
        (doc for doc in evidence if doc["source"] == source), None
    )
    if (
        not normalized_quote
        or matching_source is None
        or normalized_quote not in _normalized_text(matching_source["text"])
    ):
        raise ValueError("Ollama response was not a verbatim quote from retrieved evidence.")
    return quote, source


def answer_question(
    query: str,
    retriever: PolicyRetriever,
    *,
    use_ollama: bool = False,
    ollama_model: str = "llama3.2",
    ollama_endpoint: str = "http://localhost:11434",
    ollama_timeout: float = 30.0,
) -> dict[str, Any]:
    """Retrieve supporting excerpts and answer only with a validated policy quote."""
    retrieval_started = time.perf_counter()
    evidence = retriever.retrieve(query)
    retrieval_seconds = time.perf_counter() - retrieval_started
    if not evidence:
        return {
            "answer": "I don't know based on the available policy documents.",
            "source": "",
            "evidence": [],
            "retrieval_seconds": retrieval_seconds,
            "llm_seconds": 0.0,
            "answer_mode": "abstain",
        }

    answer_mode = "extractive"
    llm_seconds = 0.0
    quote = ""
    source = ""
    if use_ollama:
        llm_started = time.perf_counter()
        try:
            quote, source = _ollama_quote(
                query,
                evidence,
                ollama_model,
                ollama_endpoint,
                ollama_timeout,
            )
            answer_mode = "ollama-validated-quote"
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            warnings.warn(
                f"Local Ollama answer was unavailable or failed quote validation; "
                f"using a document-extractive answer instead ({exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            llm_seconds = time.perf_counter() - llm_started
    if not quote:
        quote, source = _extractive_quote(query, evidence, retriever.vectorizer)
    if not quote:
        return {
            "answer": "I don't know based on the available policy documents.",
            "source": "",
            "evidence": evidence,
            "retrieval_seconds": retrieval_seconds,
            "llm_seconds": llm_seconds,
            "answer_mode": "abstain",
        }
    return {
        "answer": quote,
        "source": source,
        "evidence": evidence,
        "retrieval_seconds": retrieval_seconds,
        "llm_seconds": llm_seconds,
        "answer_mode": answer_mode,
    }


def load_asr_model(
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
) -> Any:
    """Load faster-whisper once; the first use may download model weights."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required. Install requirements.txt."
        ) from exc
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_audio(audio_path: str | Path, model: Any) -> dict[str, Any]:
    """Transcribe one clip and report inference latency and real-time factor."""
    started = time.perf_counter()
    segments, info = model.transcribe(str(audio_path), beam_size=5)
    segments = list(segments)
    elapsed = time.perf_counter() - started
    text = " ".join(segment.text.strip() for segment in segments).strip()
    duration = float(info.duration)
    return {
        "transcription": text,
        "audio_duration_seconds": duration,
        "stt_seconds": elapsed,
        "stt_rtf": elapsed / duration if duration > 0 else None,
        "detected_language": info.language,
    }


def synthesize_speech(
    text: str,
    output_path: str | Path,
    *,
    rate: int = 175,
    voice_id: str | None = None,
) -> dict[str, float]:
    """Synthesize speech to WAV and report elapsed time and output-audio RTF."""
    if not text.strip():
        raise ValueError("Cannot synthesize an empty answer.")
    try:
        import pyttsx3
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "pyttsx3 and soundfile are required. Install requirements.txt."
        ) from exc

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    if voice_id is not None:
        engine.setProperty("voice", voice_id)
    started = time.perf_counter()
    engine.save_to_file(text, str(output))
    engine.runAndWait()
    elapsed = time.perf_counter() - started
    if not output.is_file():
        raise RuntimeError(f"TTS engine did not create its output file: {output}")
    duration = float(sf.info(str(output)).duration)
    return {
        "tts_seconds": elapsed,
        "tts_audio_duration_seconds": duration,
        "tts_rtf": elapsed / duration if duration > 0 else float("inf"),
    }


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute word-level Levenshtein distance divided by reference word count."""
    normalize = lambda text: re.findall(r"\b[\w']+\b", text.lower())
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        raise ValueError("WER is undefined for an empty reference transcript.")
    previous = list(range(len(hyp) + 1))
    for row, ref_word in enumerate(ref, start=1):
        current = [row]
        for col, hyp_word in enumerate(hyp, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[col] + 1,
                    previous[col - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1] / len(ref)


def audio_files(directory: str | Path) -> list[Path]:
    """Find supported audio files recursively in a directory."""
    root = Path(directory)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def evaluate_manifest(
    manifest_path: str | Path,
    audio_directory: str | Path,
    asr_model: Any,
    retriever: PolicyRetriever,
    output_directory: str | Path,
    *,
    use_ollama: bool = False,
) -> list[dict[str, Any]]:
    """Run the full pipeline for manifest clips and attach reference-based WER."""
    audio_root = Path(audio_directory).resolve()
    output_root = Path(output_directory)
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with Path(manifest_path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"audio_file", "reference"}.issubset(reader.fieldnames or []):
            raise ValueError(
                "Transcript manifest must have 'audio_file' and 'reference' columns."
            )
        for row in reader:
            named_path = Path(row["audio_file"])
            clip = named_path if named_path.is_absolute() else audio_root / named_path
            if not clip.is_file():
                raise FileNotFoundError(f"Audio clip listed in manifest was not found: {clip}")
            stt = transcribe_audio(clip, asr_model)
            answer = answer_question(
                stt["transcription"], retriever, use_ollama=use_ollama
            )
            tts = synthesize_speech(
                answer["answer"], output_root / f"{clip.stem}_answer.wav"
            )
            rows.append(
                {
                    "audio_file": str(clip),
                    "reference": row["reference"],
                    **stt,
                    "wer": word_error_rate(row["reference"], stt["transcription"]),
                    "answer": answer["answer"],
                    "source": answer["source"],
                    "answer_mode": answer["answer_mode"],
                    "retrieval_seconds": answer["retrieval_seconds"],
                    "llm_seconds": answer["llm_seconds"],
                    **tts,
                }
            )
    return rows

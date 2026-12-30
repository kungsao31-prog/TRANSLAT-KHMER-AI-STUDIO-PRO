import threading
import asyncio
import base64
import json
import mimetypes
import queue
import os
import shutil
import subprocess
import tempfile
import uuid
import unicodedata
from pathlib import Path

import requests
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import external_storage

BASE_DIR = Path(__file__).resolve().parent
# Render persistent disk is mounted at /var/data. Locally, use ./data.
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
JOB_DIR = DATA_DIR / "jobs"
for folder in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, JOB_DIR):
    folder.mkdir(parents=True, exist_ok=True)
MAX_FILE_SIZE = int(os.getenv("MAX_UPLOAD_MB", "500")) * 1024 * 1024
CHUNK_SIZE = 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}

app = FastAPI(title="TRANSLAT KHMER AI STUDIO PRO", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

@app.get("/", include_in_schema=False)
async def home():
    p = BASE_DIR / "index.html"
    return FileResponse(p, media_type="text/html") if p.is_file() else {"app": "TRANSLAT KHMER AI STUDIO PRO", "status": "online"}

@app.get("/health")
async def health():
    return {"success": True, "status": "healthy"}

def env_text(name, default=""):
    """Read an environment value defensively; never call strip() on None."""
    value = os.getenv(name)
    return str(default if value is None else value).strip()


def gemini_keys():
    names = ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(1, 7)]
    return [value for n in names if (value := env_text(n))]

def gemini_translate(text, source="auto"):
    keys = gemini_keys()
    if not keys:
        raise RuntimeError("មិនទាន់កំណត់ GEMINI_API_KEY នៅ Render Environment ទេ")

    # Gemini 2.5 Flash is no longer a safe default for new projects.
    # Try the configured model first, then the current cost-efficient model.
    configured_model = env_text("GEMINI_MODEL", "gemini-3.5-flash-lite")
    # Prefer the current low-cost/free-tier model even if Render still has an old model set.
    models = list(dict.fromkeys(["gemini-3.5-flash-lite", configured_model]))
    text = unicodedata.normalize("NFC", str(text or ""))
    prompt = ("Translate the COMPLETE spoken dialogue into fluent, natural Khmer as a native Cambodian speaker would say it. "
              "Preserve every idea, detail, name, relationship, negation, number and emotional nuance from the source; never summarize, shorten, skip, or invent content. "
              "Use natural spoken Khmer word order and everyday expressions, not stiff word-for-word translation. "
              "Keep the speaker's tone and register (polite, casual, emotional, etc.). "
              "Use correct Khmer spelling, particles and punctuation. "
              "Return only the full Khmer translation, with no explanation or quotation marks.\\n"
              f"Source language: {source}\\nSpoken dialogue: {text}")
    last = "Gemini request failed"

    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for key in keys:
            try:
                r = requests.post(url, headers={"x-goog-api-key": key},
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"temperature": 0.2}}, timeout=60)
                if r.status_code == 404:
                    # A model may be listed but unavailable to this API key/project.
                    last = f"model {model} is unavailable (HTTP 404)"
                    break
                if r.status_code in (401, 403, 429, 500, 502, 503, 504):
                    last = f"Gemini HTTP {r.status_code}"
                    continue
                r.raise_for_status()
                candidates = r.json().get("candidates", [])
                parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
                answer = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
                answer = str(answer or "").strip()
                if answer:
                    return unicodedata.normalize("NFC", answer)
                last = "Gemini returned empty text"
            except requests.RequestException as e:
                last = str(e)

    raise RuntimeError("Gemini keys/models failed: " + last)

def gemini_translate_many(texts, source="auto", visual_context=""):
    """Translate indexed batches concurrently while preserving original order and scene context."""
    from concurrent.futures import ThreadPoolExecutor
    if not texts:
        return []
    keys = gemini_keys()
    if not keys:
        raise RuntimeError("មិនទាន់កំណត់ GEMINI_API_KEY នៅ Render Environment ទេ")
    # Larger batches reduce Gemini API round trips while preserving bounded payload size.
    # Keep prompt/response buffers small on 512 MB instances.
    batch_size = max(8, min(20, int(env_text("TRANSLATION_BATCH_SIZE", "20"))))
    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    models = list(dict.fromkeys([env_text("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                                 "gemini-3.5-flash-lite"]))
    def translate_batch(item):
        batch_index, batch = item
        numbered = [{"id": i, "text": str(value)} for i, value in enumerate(batch)]
        prompt = (
            "Translate every dialogue item COMPLETELY into fluent, natural spoken Khmer as a native Cambodian speaker would say it. "
            "Preserve every meaning, detail, name, relationship, negation, number, emotion and the original order. Never summarize, shorten, omit, merge, or invent content. "
            "Use natural Khmer word order and everyday expressions rather than literal word-for-word phrasing. "
            "Keep the speaker's tone and register. Use correct Khmer spelling, grammar, particles and punctuation. "
            "Each item must be a complete translation of its corresponding input, not a fragment. "
            'Return ONLY valid JSON: {"translations":[{"id":0,"text":"Khmer translation"}]}. '
            "Use every input id exactly once. Source language: " + source +
            "\\nVIDEO SCENE / CHARACTER CONTEXT (use only when relevant; never invent facts): " +
            ((visual_context or "Not available")[:1200]) +
            "\\nINPUT JSON:\\n" + json.dumps(numbered, ensure_ascii=False)
        )
        last_error = "Gemini batch translation failed"
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            for key in keys:
                try:
                    response = requests.post(
                        url, headers={"x-goog-api-key": key},
                        json={"contents": [{"parts": [{"text": prompt}]}],
                              "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"}},
                        timeout=90)
                    if response.status_code in (401, 403, 429, 500, 502, 503, 504):
                        last_error = "Gemini HTTP " + str(response.status_code)
                        continue
                    response.raise_for_status()
                    candidates = response.json().get("candidates", [])
                    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
                    raw = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
                    data = parse_gemini_json(raw)
                    rows = data.get("translations", [])
                    mapped = {int(row["id"]): unicodedata.normalize("NFC", str(row["text"]).strip()) for row in rows
                              if isinstance(row, dict) and "id" in row and row.get("text")}
                    if len(mapped) == len(batch) and all(i in mapped for i in range(len(batch))):
                        return batch_index, [mapped[i] for i in range(len(batch))]
                    last_error = "Gemini returned incomplete batch"
                except Exception as exc:
                    last_error = str(exc)
        # If structured batch output fails, translate individual lines concurrently.
        # Keep the fallback bounded so Render Free does not exhaust its memory.
        with ThreadPoolExecutor(max_workers=min(4, len(batch))) as fallback_pool:
            translated = list(fallback_pool.map(lambda value: gemini_translate(value, source), batch))
        return batch_index, translated
    # Three network-bound batches overlap; response payloads remain small and bounded.
    results = [None] * len(batches)
    workers = max(1, min(3, len(batches), int(env_text("TRANSLATION_WORKERS", "3"))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_index, translated in pool.map(translate_batch, enumerate(batches)):
            results[batch_index] = translated
    return [value for batch in results for value in batch]

@app.get("/api/status")
async def api_status():
    keys = gemini_keys()
    return {"success": True, "backend": "running", "upload": "ready",
            "ffmpeg": "installed" if shutil.which("ffmpeg") else "not_installed",
            "ai_translation": "ready" if keys else "missing_api_key",
            "speech_to_text": "gemini_audio",
            "khmer_tts": "edge_tts"}

@app.get("/api/ai/status")
async def ai_status():
    return {"provider": "Google Gemini", "configured": bool(gemini_keys()),
            "available_key_slots": len(gemini_keys()),
            "model": env_text("GEMINI_MODEL", "gemini-3.5-flash-lite") }

@app.get("/api/ffmpeg")
async def ffmpeg_status():
    return {"success": True, "installed": bool(shutil.which("ffmpeg")), "path": shutil.which("ffmpeg")}

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    name = Path(file.filename or "video.mp4").name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported video format")
    video_id = uuid.uuid4().hex
    dest = UPLOAD_DIR / f"{video_id}{ext}"
    total = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_FILE_SIZE:
                    raise HTTPException(413, f"Video exceeds {MAX_FILE_SIZE // 1048576} MB")
                out.write(chunk)
        if total == 0:
            raise HTTPException(400, "Empty video file")
        if external_storage.configured():
            external_storage.upload_object(dest, "uploads/" + dest.name,
                mimetypes.guess_type(dest.name)[0] or "application/octet-stream")
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    return {"success": True, "video_id": video_id, "filename": dest.name,
            "size_bytes": total, "video_url": f"/api/video/{dest.name}"}

@app.get("/api/video/{filename}")
async def get_video(filename: str):
    safe = Path(filename).name
    p = UPLOAD_DIR / safe
    if safe != filename:
        raise HTTPException(404, "Video not found")
    if not p.is_file() and external_storage.configured():
        try:
            external_storage.download_object("uploads/" + safe, p)
        except requests.RequestException:
            pass
    if not p.is_file():
        raise HTTPException(404, "Video not found")
    return FileResponse(p, media_type=mimetypes.guess_type(safe)[0] or "application/octet-stream")

@app.get("/api/videos")
async def videos():
    items = [{"filename": p.name, "size_bytes": p.stat().st_size, "url": f"/api/video/{p.name}"}
             for p in UPLOAD_DIR.iterdir() if p.is_file()]
    return {"success": True, "total": len(items), "videos": items}

@app.get("/api/outputs")
async def outputs():
    items = [{"filename": p.name, "url": f"/outputs/{p.name}", "size_bytes": p.stat().st_size}
             for p in OUTPUT_DIR.iterdir() if p.is_file()]
    return {"success": True, "total": len(items), "outputs": items}

class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    source_language: str = "auto"
    target_language: str = "Khmer"

@app.post("/api/translate")
async def translate_text(payload: TranslationRequest):
    try:
        translated = gemini_translate(payload.text, payload.source_language)
        return {"success": True, "provider": "Google Gemini", "translated_text": translated}
    except RuntimeError as e:
        raise HTTPException(502, str(e))

class ProcessRequest(BaseModel):
    filename: str
    source_language: str | None = "auto"
    voice: str | None = "female"
    segment_minutes: int = Field(default=5, ge=1, le=20)
    title: str | None = ""
    ticker: str | None = ""
    transcript: str | None = Field(default="", max_length=20000)
    blur_x: float | None = None
    blur_y: float | None = None
    blur_w: float | None = None
    blur_h: float | None = None
    remove_original_text: bool = False

def run_cmd(args, capture_stdout=False):
    # Keep every FFmpeg subprocess within the Render Free memory budget.
    # Limit filter and codec threads for audio extraction, TTS conversion and export.
    command = list(args)
    if command and Path(command[0]).name == "ffmpeg":
        if "-loglevel" not in command:
            command[1:1] = ["-nostdin", "-loglevel", "error"]
        if "-filter_threads" not in command:
            command[1:1] = ["-filter_threads", "1", "-filter_complex_threads", "1"]
        if "-threads" not in command:
            # The final argument is the output path for all FFmpeg calls in this app.
            command.insert(max(1, len(command) - 1), "-threads")
            command.insert(max(1, len(command) - 1), "1")
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    p = subprocess.run(command, stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
                        stderr=subprocess.PIPE, text=True, env=env)
    if p.returncode:
        raise RuntimeError((p.stderr or "Processing command failed")[-2500:])
    return p.stdout

def split_manual_transcript(text, duration, max_segments=80, max_chars=180):
    """Split text without ever separating Khmer vowel/diacritic grapheme clusters."""
    import re
    import regex as grapheme_regex
    text = unicodedata.normalize("NFC", str(text or ""))
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentences = []
    for line in raw_lines:
        parts = re.split(r"(?<=[.!?。！？។])\s*", line)
        sentences.extend(part.strip() for part in parts if part.strip())
    if not sentences:
        sentences = [str(text or "").strip()]
    chunks = []
    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        current = ""
        for word in words:
            candidate = (current + " " + word).strip()
            if len(candidate) > max_chars and current:
                chunks.append(current)
                current = word
            else:
                current = candidate
        if current:
            chunks.append(current)
    # Never slice Khmer by Python code-point index: dependent vowels and
    # combining signs must stay attached to their base consonant.
    bounded = []
    for chunk in chunks:
        clusters = grapheme_regex.findall(r"\X", chunk)
        current = ""
        for cluster in clusters:
            if len(current) + len(cluster) > max_chars and current:
                bounded.append(current)
                current = ""
            current += cluster
        if current:
            bounded.append(current)
    if len(bounded) > max_segments:
        # Merge overflow into the final allowed segment instead of creating
        # hundreds of tiny TTS requests on low-memory instances.
        bounded = bounded[:max_segments - 1] + [" ".join(bounded[max_segments - 1:])]
    weights = [max(1, len(part)) for part in bounded]
    total = sum(weights) or 1
    cursor = 0.0
    result = []
    for index, (part, weight) in enumerate(zip(bounded, weights)):
        end = duration if index == len(bounded) - 1 else cursor + duration * weight / total
        result.append({"start": cursor, "end": end, "text": part,
                       "speaker": "SPEAKER_1", "emotion": "neutral"})
        cursor = end
    return result


def srt_time(seconds):
    ms = max(0, int(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def parse_gemini_json(raw):
    """Parse Gemini JSON safely, repairing malformed backslash escapes in text."""
    import re
    value = str(raw or "").strip()
    value = re.sub(r"^\`\`\`(?:json)?\\s*", "", value, flags=re.I)
    value = re.sub(r"\\s*\`\`\`$", "", value)
    start = value.find("{")
    end = value.rfind("}")
    if start >= 0 and end > start:
        value = value[start:end + 1]
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        # Preserve literal backslashes while escaping invalid JSON unicode escapes.
        value = re.sub(r"\\\\u(?![0-9a-fA-F]{4})", r"\\\\\\\\u", value)
        value = re.sub(r"\\\\(?![\\"\\\\/bfnrtu])", r"\\\\\\\\", value)
        return json.loads(value)


def gemini_transcribe_audio(audio_path: Path, source="auto"):
    audio_data = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    source = str(source or "auto")
    prompt = (
        "Transcribe every spoken line and return ONLY JSON: "
        '{"language":"English","segments":[{"start":0.0,"end":3.0,"speaker":"SPEAKER_1","emotion":"neutral","text":"spoken words"}]}. '
        "Timestamps are seconds relative to this audio clip. Keep each utterance separate. "
        "Assign stable speaker IDs (SPEAKER_1, SPEAKER_2...) by voice identity across this clip; "
        "do not create a new speaker for the same voice. Note emotion briefly. "
        "Do not summarize or translate. Source language: " + source
    )
    models = list(dict.fromkeys([env_text("GEMINI_TRANSCRIBE_MODEL", "gemini-3.8-flash"),
                                 "gemini-3.5-flash-lite"]))
    last = "Gemini transcription failed"
    for model in models:
        url = "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent"
        for key in gemini_keys():
            try:
                response = requests.post(url, headers={"x-goog-api-key": key},
                    json={"contents": [{"parts": [{"text": prompt},
                        {"inlineData": {"mimeType": "audio/mpeg", "data": audio_data}}]}],
                        "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 8192}},
                    timeout=240)
                if response.status_code == 404:
                    last = "Model unavailable: " + model
                    break
                if response.status_code in (401, 403, 429, 500, 502, 503, 504):
                    last = "Gemini HTTP " + str(response.status_code)
                    continue
                response.raise_for_status()
                candidates = response.json().get("candidates", [])
                raw = "".join(x.get("text", "") for x in candidates[0].get("content", {}).get("parts", []))
                data = parse_gemini_json(raw)
                rows = data.get("segments", [])
                result = []
                for row in rows:
                    text = unicodedata.normalize("NFC", str(row.get("text", "")).strip())
                    start = max(0.0, float(row.get("start", 0)))
                    end = max(start + 0.1, float(row.get("end", start + 2)))
                    if text:
                        result.append({"start": start, "end": end, "text": text,
                                       "speaker": str(row.get("speaker", "SPEAKER_1")),
                                       "emotion": str(row.get("emotion", "neutral"))})
                return result, data.get("language", source)
            except Exception as exc:
                last = str(exc)
    raise RuntimeError("Gemini audio transcription failed: " + last)


def media_duration(path: Path) -> float:
    value = (run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "default=noprint_wrappers=1:nokey=1", str(path)], capture_stdout=True) or "").strip()
    return float(value)


def remove_original_text_video(source: Path, destination: Path, progress_callback=None) -> int:
    """Detect visible Khmer/English text with Tesseract and inpaint its regions."""
    import cv2
    import pytesseract
    if not shutil.which("tesseract"):
        raise RuntimeError("មិនមាន Tesseract OCR នៅ Server")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("មិនអាចបើកវីដេអូសម្រាប់ OCR បាន")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("ទំហំវីដេអូមិនត្រឹមត្រូវ")
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("មិនអាចបង្កើតវីដេអូសម្រាប់ Inpainting បាន")
    sample_every = max(1, int(fps * 0.5))
    boxes, frame_index, detected_regions = [], 0, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % sample_every == 0:
                # OCR on a bounded thumbnail to avoid allocating Tesseract buffers at
                # the source video's full 1080p/4K resolution.
                ocr_scale = min(1.0, 960.0 / max(width, height))
                if ocr_scale < 1.0:
                    ocr_frame = cv2.resize(frame, (max(1, int(width * ocr_scale)),
                                                   max(1, int(height * ocr_scale))),
                                           interpolation=cv2.INTER_AREA)
                else:
                    ocr_frame = frame
                data = pytesseract.image_to_data(ocr_frame, lang="khm+eng", config="--psm 11",
                                                  output_type=pytesseract.Output.DICT)
                boxes = []
                for i, raw_text in enumerate(data.get("text", [])):
                    if not str(raw_text).strip():
                        continue
                    try:
                        confidence = float(data["conf"][i])
                    except (TypeError, ValueError, KeyError):
                        confidence = -1
                    if confidence < 45:
                        continue
                    x, y = int(data["left"][i] / ocr_scale), int(data["top"][i] / ocr_scale)
                    w, h = int(data["width"][i] / ocr_scale), int(data["height"][i] / ocr_scale)
                    if w < 8 or h < 8:
                        continue
                    pad = max(3, int(h * 0.22))
                    boxes.append((max(0,x-pad), max(0,y-pad), min(width-1,x+w+pad), min(height-1,y+h+pad)))
                detected_regions += len(boxes)
            if boxes:
                mask = __import__("numpy").zeros((height, width), dtype="uint8")
                for x1,y1,x2,y2 in boxes:
                    cv2.rectangle(mask, (x1,y1), (x2,y2), 255, -1)
                frame = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
            writer.write(frame)
            frame_index += 1
            if progress_callback and frame_index % max(1, int(fps*5)) == 0:
                progress_callback(min(8, int(8*frame_index/total)), "កំពុងស្គេនអក្សរដើម និងលុបដោយ OCR/Inpainting")
    finally:
        capture.release()
        writer.release()
    if detected_regions == 0:
        destination.unlink(missing_ok=True)
    return detected_regions


def gemini_analyze_video_frames(video_path: Path, duration: float, work: Path, progress_callback=None) -> str:
    """Sample keyframes and ask Gemini Vision for scene, visible-character and role context."""
    frames = []
    # Keep requests small for Render Free: up to 8 keyframes, JPEG thumbnails.
    sample_count = min(3, max(1, int(duration // 30) + 1))
    for index in range(sample_count):
        timestamp = min(max(0.0, duration - 0.2), index * duration / max(1, sample_count - 1))
        frame_path = work / ("scene_" + str(index) + ".jpg")
        try:
            run_cmd(["ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path),
                     "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "6", str(frame_path)])
            if frame_path.is_file() and frame_path.stat().st_size > 500:
                frames.append((timestamp, frame_path))
        except Exception as exc:
            print("Scene frame extraction failed:", str(exc))
    if not frames:
        return ""
    prompt = (
        "Analyze these video keyframes in chronological order. Return concise plain text in English. "
        "Identify scene/location changes with approximate timestamps, visible characters, their apparent "
        "story roles only when visually supported (for example host, customer, narrator, police officer), "
        "and notable actions/objects. Do not guess real identities, relationships, or unseen facts. "
        "This is visual context to improve dialogue translation, not a replacement for audio transcription."
    )
    parts = [{"text": prompt}]
    for timestamp, frame_path in frames:
        parts.append({"text": "Frame at " + str(round(timestamp, 1)) + " seconds"})
        parts.append({"inlineData": {"mimeType": "image/jpeg",
                                    "data": base64.b64encode(frame_path.read_bytes()).decode("ascii")}})
    for model in list(dict.fromkeys([env_text("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite"),
                                     "gemini-3.5-flash-lite"])):
        for key in gemini_keys():
            try:
                response = requests.post(
                    "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent",
                    headers={"x-goog-api-key": key},
                    json={"contents": [{"parts": parts}],
                          "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1200}},
                    timeout=90)
                if response.status_code in (401, 403, 404, 429, 500, 502, 503, 504):
                    continue
                response.raise_for_status()
                candidates = response.json().get("candidates", [])
                answer = "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", [])) if candidates else ""
                if answer.strip():
                    return answer.strip()[:6000]
            except Exception as exc:
                print("Gemini scene analysis failed:", str(exc))
    return ""


def process_video(payload: ProcessRequest, progress_callback=None):
    # Browser clients may submit explicit JSON nulls for optional text fields.
    # Normalize them before any translation/TTS code can pass them to libraries.
    payload.source_language = str(payload.source_language or "auto").strip() or "auto"
    payload.voice = str(payload.voice or "male").strip().lower() or "male"
    payload.title = str(payload.title or "").strip()
    payload.ticker = str(payload.ticker or "").strip()
    payload.transcript = str(payload.transcript or "").strip()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg/FFprobe មិនទាន់ដំឡើងនៅ Server")
    source = Path(payload.filename).name
    src = UPLOAD_DIR / source
    if source != payload.filename or not src.is_file():
        raise RuntimeError("រកមិនឃើញវីដេអូដើម")
    if not gemini_keys():
        raise RuntimeError("សូមកំណត់ GEMINI_API_KEY នៅ Render Environment")
    import edge_tts
    with tempfile.TemporaryDirectory(dir=str(DATA_DIR)) as td:
        work = Path(td)
        working_src = src
        ocr_regions = 0
        if payload.remove_original_text:
            if progress_callback:
                progress_callback(2, "កំពុងបង្រួមវីដេអូសម្រាប់ OCR ដើម្បីសន្សំ RAM")
            # OpenCV/Tesseract otherwise allocate full-resolution frames and masks.
            # The final export is 720x1280, so OCR at <=720px and 24fps is a
            # practical bounded working size for Render Free's 512 MB instance.
            ocr_source = work / "ocr_source.mp4"
            run_cmd([
                "ffmpeg", "-y", "-i", str(src),
                "-vf", "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24",
                "-an", "-c:v", "libx264", "-preset", "ultrafast",
                "-threads", "1", "-crf", "30", "-pix_fmt", "yuv420p",
                str(ocr_source),
            ])
            cleaned_video = work / "ocr_cleaned.mp4"
            ocr_regions = remove_original_text_video(ocr_source, cleaned_video, progress_callback)
            if ocr_regions:
                working_src = cleaned_video
            elif progress_callback:
                progress_callback(8, "មិនរកឃើញអក្សរដើមដែលអាចស្គេនបាន — បន្តដោយវីដេអូដើម")
        duration = media_duration(working_src)
        # Vision analysis is optional: disabling it by default reduces extra
        # Gemini requests, temporary JPEGs, and memory pressure on small instances.
        visual_context = ""
        if env_text("ENABLE_SCENE_ANALYSIS", "false").lower() in ("1", "true", "yes", "on"):
            if progress_callback:
                progress_callback(9, "AI កំពុងវិភាគឈុតឆាក ទីតាំង និងតួអង្គក្នុងវីដេអូ")
            visual_context = gemini_analyze_video_frames(working_src, duration, work, progress_callback)
        # Adapt chunk size to the actual video length: short clips need fewer API round trips,
        # while long clips stay in smaller pieces to bound memory and request size.
        chunk_seconds = 60 if duration <= 90 else (45 if duration <= 600 else 30)
        segments = []
        language = str(payload.source_language or "auto")
        manual_transcript = str(payload.transcript or "").strip()
        if manual_transcript:
            segments = split_manual_transcript(manual_transcript, duration)
            if not segments:
                raise RuntimeError("សូមបញ្ចូលអត្ថបទ Transcript ដែលអាចបកប្រែបាន")
        audio_chunks = max(1, (int(duration) + chunk_seconds - 1) // chunk_seconds)
        for chunk_index, offset in enumerate([] if manual_transcript else range(0, int(duration) + 1, chunk_seconds)):
            length = min(chunk_seconds, duration - offset)
            if length <= 0:
                break
            audio = work / ("audio_" + str(offset) + ".mp3")
            # Always transcribe the original upload: the OCR-cleaned intermediate
            # intentionally contains video only.
            run_cmd(["ffmpeg", "-y", "-ss", str(offset), "-i", str(src), "-t", str(length),
                     "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(audio)])
            if audio.exists() and audio.stat().st_size > 256:
                found, detected = gemini_transcribe_audio(audio, payload.source_language)
                if language == "auto" and detected:
                    language = detected
                for row in found:
                    row["start"] += offset
                    row["end"] += offset
                    segments.append(row)
            audio.unlink(missing_ok=True)
            if progress_callback:
                progress_callback(10 + int(35 * (chunk_index + 1) / audio_chunks),
                                  f"កំពុងស្ដាប់សំឡេង៖ ផ្នែក {chunk_index + 1}/{audio_chunks}")
        segments.sort(key=lambda x: x["start"])
        if not segments:
            raise RuntimeError("មិនបានរកឃើញសំឡេងនិយាយក្នុងវីដេអូ")
        if progress_callback:
            progress_callback(48, "កំពុងបកប្រែអត្ថបទជាភាសាខ្មែរ")
        translated = [unicodedata.normalize("NFC", str(value)) for value in
                      gemini_translate_many([x["text"] for x in segments], language, visual_context)]
        if progress_callback:
            progress_callback(62, "បកប្រែរួចរាល់ កំពុងរៀបចំ Subtitle")
        srt = work / "khmer.srt"
        with srt.open("w", encoding="utf-8") as sf:
            for i, (seg, text) in enumerate(zip(segments, translated), 1):
                sf.write(str(i) + "\n" + srt_time(seg["start"]) + " --> " + srt_time(seg["end"]) + "\n" + text + "\n\n")
        # Use the selected Khmer neural voice directly; avoid downloading the full catalogue.
        voice_name = "km-KH-PisethNeural" if payload.voice == "male" else "km-KH-SreymomNeural"
        voices = [voice_name]
        playlist = []
        used_voice = voice_name
        if segments[0]["start"] > 0.05:
            silence = work / "silence.mp3"
            run_cmd(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                     "-t", str(segments[0]["start"]), "-c:a", "libmp3lame", "-b:a", "48k", str(silence)])
            playlist.append(silence)
        # Generate short Khmer voice clips concurrently (bounded to 3 workers for 512MB RAM).
        from concurrent.futures import ThreadPoolExecutor
        unique_voices = list(dict.fromkeys(voices))
        def make_voice_clip(item):
            i, text = item
            raw = work / ("raw_" + str(i) + ".mp3")
            clean = " ".join(str(text or "").split()).strip()
            if not clean:
                raise RuntimeError("អត្ថបទបកប្រែទទេ មិនអាចបង្កើតសំឡេងបាន")
            chosen = None
            for voice in unique_voices:
                try:
                    asyncio.run(edge_tts.Communicate(clean, voice, rate="+0%", volume="+0%").save(str(raw)))
                    if raw.exists() and raw.stat().st_size > 512:
                        chosen = voice
                        break
                except Exception:
                    raw.unlink(missing_ok=True)
            if chosen is None:
                from gtts import gTTS
                asyncio.run(asyncio.to_thread(gTTS(text=clean, lang="km").save, str(raw)))
                if not raw.exists() or raw.stat().st_size < 256:
                    raise RuntimeError("បង្កើតសំឡេងខ្មែរមិនបាន")
                chosen = "Google Translate TTS (km)"
            return i, raw, chosen
        if progress_callback:
            progress_callback(68, "កំពុងបង្កើតសំឡេងនិយាយខ្មែរ")
        # Edge TTS is network-bound; use up to three concurrent requests, bounded for Render Free.
        tts_workers = max(1, min(3, len(translated), int(env_text("TTS_WORKERS", "3"))))
        with ThreadPoolExecutor(max_workers=tts_workers) as pool:
            voice_files = list(pool.map(make_voice_clip, enumerate(translated)))
        if progress_callback:
            progress_callback(84, "សំឡេងខ្មែររួចរាល់ កំពុងបញ្ចូលក្នុងវីដេអូ")
        if any(item[2] == "Google Translate TTS (km)" for item in voice_files):
            used_voice = "Google Translate TTS (km)"
        else:
            used_voice = voice_files[0][2] if voice_files else voice_name
        timeline_cursor = 0.0
        for i, raw, _voice in voice_files:
            segment_start = max(timeline_cursor, float(segments[i]["start"]))
            next_start = segments[i + 1]["start"] if i + 1 < len(segments) else duration
            slot = max(0.25, min(duration - segment_start, float(next_start) - segment_start))
            # Preserve pauses from the original video instead of concatenating
            # every translated sentence back-to-back.
            gap = segment_start - timeline_cursor
            if gap > 0.05:
                gap_file = work / ("gap_" + str(i) + ".mp3")
                run_cmd(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                         "-t", str(gap), "-c:a", "libmp3lame", "-b:a", "48k", str(gap_file)])
                playlist.append(gap_file)
            raw_duration = media_duration(raw)
            tempo = max(1.0, min(1.6, raw_duration / slot))
            slot_file = work / ("slot_" + str(i) + ".mp3")
            run_cmd(["ffmpeg", "-y", "-i", str(raw), "-af",
                     "atempo=" + str(tempo) + ",apad,atrim=duration=" + str(slot),
                     "-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "48k", str(slot_file)])
            playlist.append(slot_file)
            timeline_cursor = segment_start + slot
            raw.unlink(missing_ok=True)
        # Pad the dubbed track to the full source-video duration so the export
        # does not end early when the last spoken line finishes before the video.
        remaining = max(0.0, duration - timeline_cursor)
        if remaining > 0.05:
            tail = work / "tail_silence.mp3"
            run_cmd(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                     "-t", str(remaining), "-c:a", "libmp3lame", "-b:a", "48k", str(tail)])
            playlist.append(tail)
        concat = work / "audio_list.txt"
        with concat.open("w", encoding="utf-8") as cf:
            for item in playlist:
                cf.write("file '" + str(item).replace("'", "'\\''") + "'\n")
        dubbed = work / "dubbed.mp3"
        run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", str(dubbed)])
        output_name = "khmer_" + uuid.uuid4().hex + ".mp4"
        output = OUTPUT_DIR / output_name
        srt_path = str(srt).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        # Force libass to load the installed Khmer font explicitly. A missing font
        # silently falls back to tofu/square glyphs on some Linux containers.
        khmer_fonts = "/usr/share/fonts/truetype/noto"
        # WrapStyle=0 lets libass wrap long dialogue naturally. NFC keeps Khmer
        # dependent vowels/diacritics in canonical order; libass handles shaping.
        subtitle_style = "FontName=Noto Sans Khmer,FontSize=24,Outline=2,Shadow=1,Alignment=2,MarginV=82,WrapStyle=0"
        # Apply the user-positioned blur box to the exported video, not only the browser preview.
        # Coordinates are normalized (0..1) against the same 9:16 cover-cropped frame.
        video_chain = "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280"
        blur_values = (payload.blur_x, payload.blur_y, payload.blur_w, payload.blur_h)
        if all(value is not None for value in blur_values):
            bx, by, bw, bh = [max(0.0, min(1.0, float(value))) for value in blur_values]
            x = max(0, min(718, int(bx * 720))) // 2 * 2
            y = max(0, min(1278, int(by * 1280))) // 2 * 2
            w = max(2, min(720 - x, int(bw * 720))) // 2 * 2
            h = max(2, min(1280 - y, int(bh * 1280))) // 2 * 2
            if w >= 4 and h >= 4:
                video_chain += (
                    ",split=2[base][blur_src];"
                    f"[blur_src]crop={w}:{h}:{x}:{y},boxblur=18:2[blurred];"
                    f"[base][blurred]overlay={x}:{y}"
                )
        video_chain += (
            ",subtitles='" + srt_path + "':charenc=UTF-8:fontsdir=" + khmer_fonts +
            ":force_style='" + subtitle_style + "'"
        )
        title_text = str(payload.title or "").strip()
        if title_text:
            title = title_text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace("%", "\\%")
            video_chain += ",drawtext=text='" + title + "':fontfile=/usr/share/fonts/truetype/noto/NotoSansKhmer-Regular.ttf:fontcolor=white:fontsize=30:borderw=3:x=(w-text_w)/2:y=h*0.05"
        ticker_text = str(payload.ticker or "").strip()
        if ticker_text:
            ticker = ticker_text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace("%", "\\%")
            video_chain += ",drawtext=text='" + ticker + "':fontfile=/usr/share/fonts/truetype/noto/NotoSansKhmer-Regular.ttf:fontcolor=white:fontsize=22:borderw=2:x=w-mod(t*100\\,w+text_w):y=h*0.90"
        video_graph = "[0:v]" + video_chain + "[vout]"
        # Keep a quiet amount of the original track (music/ambience) under the
        # Khmer dub instead of discarding the source audio completely.
        audio_probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(src)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if audio_probe.returncode == 0 and (audio_probe.stdout or "").strip():
            # Keep original ambience/music even when OCR created a video-only
            # intermediate. The third input supplies the original audio track.
            run_cmd(["ffmpeg", "-y", "-filter_threads", "1", "-filter_complex_threads", "1",
                     "-i", str(working_src), "-i", str(dubbed), "-i", str(src),
                     "-filter_complex", video_graph + ";[2:a:0]volume=0.18[original];[1:a:0]volume=1.0[dub];"
                                        "[original][dub]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                     "-map", "[vout]", "-map", "[aout]",
                     "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-crf", "23",
                     "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(output)])
        else:
            run_cmd(["ffmpeg", "-y", "-filter_threads", "1", "-filter_complex_threads", "1", "-i", str(working_src), "-i", str(dubbed),
                     "-filter_complex", video_graph,
                     "-map", "[vout]", "-map", "1:a:0",
                     "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-crf", "23",
                     "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(output)])
        if progress_callback:
            progress_callback(97, "កំពុងបញ្ចប់ និងរក្សាទុក MP4")
        output_url = "/outputs/" + output_name
        if external_storage.configured():
            external_storage.upload_object(output, "outputs/" + output_name, "video/mp4")
            output_url = external_storage.create_signed_url("outputs/" + output_name, 7 * 24 * 3600) or output_url
        return {"success": True, "filename": output_name, "url": output_url,
                "storage": "supabase" if external_storage.configured() else "local",
                "segments": len(segments), "detected_language": language, "voice": used_voice,
                "translated_text": "\n".join(translated),
                "speakers": sorted(set(x.get("speaker", "SPEAKER_1") for x in segments)),
                "scene_analysis": bool(visual_context), "ocr_regions_removed": ocr_regions,
                "message": "វីដេអូបកប្រែរួចរាល់"}

# Job state is mirrored to small JSON files so status polling works across
# application workers and survives a process restart (active work itself cannot survive a restart).
JOBS = {}
JOB_LOCK = threading.Lock()
PROCESS_LOCK = threading.Lock()  # compatibility for older imports
JOB_QUEUE = queue.Queue()
WORKER_LOCK = threading.Lock()
WORKER_STARTED = False
QUEUED_JOB_IDS = set()


def _job_worker():
    while True:
        job_id, payload = JOB_QUEUE.get()
        try:
            _run_job(job_id, payload)
        except Exception as exc:
            import traceback
            trace = traceback.format_exc()
            print("VIDEO_WORKER_FAILED", job_id, trace, flush=True)
            _save_job(job_id, {"status": "failed", "progress": 0,
                               "message": str(exc), "debug_traceback": trace[-12000:],
                               "payload": payload.dict()})
        finally:
            with WORKER_LOCK:
                QUEUED_JOB_IDS.discard(job_id)
            JOB_QUEUE.task_done()


def enqueue_job(job_id, payload):
    """Run one video job at a time to avoid competing FFmpeg/TTS workloads."""
    global WORKER_STARTED
    with WORKER_LOCK:
        if job_id in QUEUED_JOB_IDS:
            return False
        QUEUED_JOB_IDS.add(job_id)
        if not WORKER_STARTED:
            threading.Thread(target=_job_worker, name="video-job-worker", daemon=True).start()
            WORKER_STARTED = True
        JOB_QUEUE.put((job_id, payload))
    return True

def _job_file(job_id):
    if not job_id or not all(ch in "0123456789abcdef" for ch in job_id.lower()):
        raise HTTPException(400, "Job ID មិនត្រឹមត្រូវ")
    return JOB_DIR / (job_id + ".json")

def _save_job(job_id, data):
    safe_data = dict(data)
    with JOB_LOCK:
        JOBS[job_id] = safe_data
        path = _job_file(job_id)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(safe_data, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)
    if external_storage.configured():
        try:
            external_storage.save_job(job_id, safe_data)
        except requests.RequestException as exc:
            print("Supabase job save failed:", str(exc))

def _load_job(job_id):
    # Read the shared persistent file on every poll; an in-memory cache can be
    # stale when Render sends requests to different worker processes.
    with JOB_LOCK:
        path = _job_file(job_id)
        if path.is_file():
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                JOBS[job_id] = job
                return dict(job)
            except Exception:
                return None
        cached = dict(JOBS[job_id]) if job_id in JOBS else None
    if cached is not None:
        return cached
    if external_storage.configured():
        try:
            remote = external_storage.load_job(job_id)
            if isinstance(remote, dict):
                with JOB_LOCK:
                    JOBS[job_id] = dict(remote)
                return dict(remote)
        except requests.RequestException as exc:
            print("Supabase job load failed:", str(exc))
    return None

def _run_job(job_id, payload):
    payload_data = payload.dict()
    _save_job(job_id, {"status": "queued", "progress": 0, "message": "កំពុងរង់ចាំ Server",
                       "payload": payload_data})
    def update_progress(value, message):
        _save_job(job_id, {"status": "processing", "progress": max(1, min(99, int(value))),
                           "message": message, "payload": payload_data})
    try:
        source_name = Path(payload.filename).name
        source_path = UPLOAD_DIR / source_name
        # Report recovery before any potentially slow remote-storage request.
        update_progress(1, "កំពុងពិនិត្យ និងស្ដារឯកសារវីដេអូ...")
        if not source_path.is_file():
            if not external_storage.configured():
                raise RuntimeError("រកមិនឃើញវីដេអូក្នុង Server។ សូម Upload វីដេអូម្ដងទៀត")
            update_progress(2, "វីដេអូមិននៅក្នុង Server ទេ៖ កំពុងទាញយកពី Supabase Storage...")
            restored = external_storage.download_object("uploads/" + source_name, source_path)
            if not restored or not source_path.is_file():
                raise RuntimeError("មិនអាចស្ដារវីដេអូពី Supabase Storage បានទេ។ សូមពិនិត្យ Bucket និង Secret Key រួច Upload ម្ដងទៀត")
        update_progress(3, "ឯកសាររួចរាល់៖ កំពុងរង់ចាំម៉ាស៊ីនដំណើរការ...")
        update_progress(4, "ចាប់ផ្ដើមស្ដាប់សំឡេង និងដំណើរការវីដេអូ")
        result = process_video(payload, progress_callback=update_progress)
        _save_job(job_id, {"status": "completed", "progress": 100, "message": "រួចរាល់",
                           "result": result, "payload": payload_data})
    except Exception as exc:
        import traceback
        trace = traceback.format_exc()
        print("VIDEO_JOB_FAILED", job_id, trace, flush=True)
        _save_job(job_id, {"status": "failed", "progress": 0, "message": str(exc),
                           "debug_traceback": trace[-12000:], "payload": payload_data})

@app.post("/api/process")
def process_endpoint(payload: ProcessRequest):
    job_id = uuid.uuid4().hex
    _save_job(job_id, {"status": "queued", "progress": 0, "message": "បានដាក់ក្នុងជួរ",
                       "payload": payload.dict()})
    enqueue_job(job_id, payload)
    return {"success": True, "job_id": job_id, "status": "queued"}

@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = _load_job(job_id)
    if not job:
        raise HTTPException(404, "មិនមានព័ត៌មាន Job នេះទេ។ សូមចាប់ផ្ដើមបង្កើតវីដេអូម្តងទៀត")
    # Return the last persisted state. Do not assume this web worker owns the
    # background task: Render may route polling to another worker/instance.
    return {"success": True, "job_id": job_id, **job}

@app.on_event("startup")
async def resume_interrupted_jobs():
    # Only jobs that never started processing are safe to resume automatically.
    # Replaying an interrupted FFmpeg/Gemini job on Render Free can trigger an
    # out-of-memory restart loop. Preserve the job for an explicit manual retry.
    for state_file in JOB_DIR.glob("*.json"):
        try:
            job_id = state_file.stem
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            status = saved.get("status")
            payload_data = saved.get("payload")
            if not isinstance(payload_data, dict):
                continue
            if status == "processing":
                _save_job(job_id, {
                    "status": "failed",
                    "progress": 0,
                    "message": "Server បាន Restart ខណៈកំពុងដំណើរការ។ ដើម្បីការពារ RAM កុំឱ្យលើសកម្រិត សូមចុច Retry ដោយដៃ។",
                    "payload": payload_data,
                })
                continue
            if status != "queued":
                continue
            payload = ProcessRequest(**payload_data)
            enqueue_job(job_id, payload)
        except Exception as exc:
            print("Startup job recovery skipped:", str(exc))

@app.get("/api/history")
async def get_history():
    items = []
    if external_storage.configured():
        try:
            rows = external_storage.list_jobs(limit=50)
            for row in rows:
                data = row.get("data") or {}
                result = data.get("result") or {}
                payload = data.get("payload") or {}
                items.append({"job_id": row.get("id"), "status": data.get("status", "unknown"),
                              "progress": data.get("progress", 0), "message": data.get("message", ""),
                              "filename": result.get("filename", ""), "url": result.get("url", ""),
                              "source_filename": payload.get("filename", "")})
            if items:
                return {"success": True, "items": items}
        except requests.RequestException as exc:
            print("Supabase history load failed:", str(exc))
    for state_file in sorted(JOB_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            job_id = state_file.stem
            data = json.loads(state_file.read_text(encoding="utf-8"))
            result = data.get("result") or {}
            payload = data.get("payload") or {}
            items.append({"job_id": job_id, "status": data.get("status", "unknown"),
                          "progress": data.get("progress", 0), "message": data.get("message", ""),
                          "filename": result.get("filename", ""), "url": result.get("url", ""),
                          "source_filename": payload.get("filename", "")})
        except Exception:
            continue
        if len(items) >= 50:
            break
    return {"success": True, "items": items}

@app.post("/api/jobs/{job_id}/retry")
async def retry_job(job_id: str):
    previous = _load_job(job_id)
    if not previous:
        raise HTTPException(404, "រកមិនឃើញ Job")
    if previous.get("status") != "failed":
        raise HTTPException(400, "អាចចាប់ផ្ដើមម្ដងទៀតបានតែ Job ដែលបរាជ័យ")
    payload_data = previous.get("payload")
    if not isinstance(payload_data, dict) or not payload_data.get("filename"):
        raise HTTPException(400, "រកមិនឃើញវីដេអូដើម។ សូម Upload ម្ដងទៀត")
    source_name = Path(payload_data["filename"]).name
    source_path = UPLOAD_DIR / source_name
    if not source_path.is_file() and external_storage.configured():
        try:
            external_storage.download_object("uploads/" + source_name, source_path)
        except requests.RequestException:
            pass
    if not source_path.is_file():
        raise HTTPException(410, "ឯកសារវីដេអូដើមមិនមានទៀតទេ។ សូម Upload ម្ដងទៀត")
    new_id = uuid.uuid4().hex
    payload = ProcessRequest(**payload_data)
    _save_job(new_id, {"status": "queued", "progress": 0, "message": "បានដាក់ការងារឡើងវិញ",
                       "payload": payload_data, "retry_of": job_id})
    enqueue_job(new_id, payload)
    return {"success": True, "job_id": new_id, "status": "queued"}

@app.get("/manifest.json", include_in_schema=False)
async def manifest():
    p = BASE_DIR / "manifest.json"
    if not p.is_file():
        raise HTTPException(404, "Manifest not found")
    return FileResponse(p, media_type="application/manifest+json")

@app.get("/sw.js", include_in_schema=False)
async def service_worker():
    p = BASE_DIR / "sw.js"
    if not p.is_file():
        raise HTTPException(404, "Service worker not found")
    return FileResponse(p, media_type="application/javascript")

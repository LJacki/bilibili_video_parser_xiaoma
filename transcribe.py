import time
from faster_whisper import WhisperModel

model_size = "medium"
audio_path = "data/audio/test_1min.mp3"
segments_path = "data/output/test_segments.txt"
result_path = "data/output/test_result.txt"

print(f"Loading faster-whisper {model_size} model...")
start_load = time.time()
model = WhisperModel(model_size, device="cpu", compute_type="int8")
load_time = time.time() - start_load
print(f"Model loaded in {load_time:.2f}s")

print(f"Transcribing {audio_path}...")
start_transcribe = time.time()
segments, info = model.transcribe(audio_path, beam_size=5, vad_filter=True)
transcribe_time = time.time() - start_transcribe

segments_list = list(segments)
detected_lang = info.language

print(f"Transcription complete! Detected language: {detected_lang}")
print(f"Transcription time: {transcribe_time:.2f}s")
print(f"Total segments: {len(segments_list)}")

# Write segments
with open(segments_path, "w", encoding="utf-8") as f:
    for seg in segments_list:
        f.write(f"[{seg.start:.2f} -> {seg.end:.2f}] {seg.text}\n")

# Write result summary
with open(result_path, "w", encoding="utf-8") as f:
    f.write(f"Total segments: {len(segments_list)}\n")
    f.write(f"Transcription time: {transcribe_time:.2f}s\n")
    f.write(f"Language: {detected_lang}\n")

print(f"\nSegments written to {segments_path}")
print(f"Result written to {result_path}")

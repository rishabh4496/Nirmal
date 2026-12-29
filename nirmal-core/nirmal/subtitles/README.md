# Subtitle engine

`nirmal.subtitles.generate_subtitles(source, model_root, checkpoint, device)`
uses the pinned `faster-whisper` 1.2.1 API. It detects speech language
automatically, transcribes English speech, translates non-English speech to
English, and returns timed SRT text in `SubtitleJobResult.srt`. It returns
`status="skipped_existing_subtitles"` before checking model readiness whenever
the input has any embedded subtitle stream.

`engine_status` checks local artifact hashes, the installed package versions,
and CUDA visibility when CUDA was explicitly requested. It does not load the
checkpoint or run inference. Generation passes a local directory to
`WhisperModel` with `local_files_only=True`; the engine does not download model
files.

## Pinned checkpoint

The model is `Systran/faster-whisper-small`, revision
`536b0662742c02347bc0e980a01041f333bce120`, with the upstream model card's MIT
license. The checkpoint is multilingual and reports support for 99 languages.
The upstream repository at that immutable revision contains `README.md`,
`config.json`, `model.bin`, `tokenizer.json`, and `vocabulary.txt`. SHA-256
values in `engine.py` were checked against files served from that exact revision;
the large `model.bin` hash is also published on its upstream file page.

Place those exact files under
`nirmal-core/models/subtitles/faster-whisper-small/` and write the pinned commit
to `nirmal-revision.txt` in that directory. The model cache is ignored by Git.
`engine_status` stays unavailable until every file hash matches. No model weights
are included in this source tree.

## Runtime notes

Install the optional dependencies with `uv sync --project nirmal-core --extra
subtitle`. CPU uses CTranslate2's default compute type. An explicit `device="cuda"`
fails closed when CTranslate2 cannot see a CUDA device; the adapter does not
silently move an explicitly requested GPU job to CPU. `device="auto"` leaves
device selection to the pinned runtime.

The `faster-whisper` wheel accepts `device`, `compute_type`, and
`local_files_only` in `WhisperModel`; `transcribe` accepts `language` and
`task="transcribe" | "translate"` and returns timed segments plus language
metadata. `transcribe` segments are lazy, so generation consumes them before
returning.

Upstream evidence:

- [faster-whisper 1.2.1 source](https://github.com/SYSTRAN/faster-whisper/tree/1.2.1)
- [Pinned model card and file list](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120)
- [Pinned `model.bin` SHA-256](https://huggingface.co/Systran/faster-whisper-small/blob/536b0662742c02347bc0e980a01041f333bce120/model.bin)
- [CTranslate2 CUDA device count API](https://opennmt.net/CTranslate2/python/ctranslate2.get_cuda_device_count.html)

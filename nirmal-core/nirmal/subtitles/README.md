# Subtitle engine

`nirmal.subtitles.generate_subtitles(source, model_root, checkpoint, device)`
uses the pinned upstream `faster-whisper` API revision `2ce7f9d7a9fbe315a5804a33bf7224d42e101174` (version 1.2.1). It detects speech language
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
`config.json`, `model.bin`, `tokenizer.json`, and `vocabulary.txt` as the five
checked checkpoint files, plus `.gitattributes` metadata. SHA-256 values in
`engine.py` were checked against files served from that exact revision; the
large `model.bin` hash is also published on its upstream file page. Readiness
rejects additional files and directories, including an unpinned
`preprocessor_config.json`, because faster-whisper may load that configuration.
The upstream `.gitattributes` file is optional and is ignored by the runtime.

Place those exact files under
`nirmal-core/models/subtitles/faster-whisper-small/` and write the pinned commit
to `nirmal-revision.txt` in that directory. The model cache is ignored by Git.
`engine_status` stays unavailable until every file hash matches. No model weights
are included in this source tree.

## Runtime notes

Install the optional dependencies with `uv sync --project nirmal-core --extra
subtitle`. The pinned source revision includes the upstream PyAV 19 fix: it
passes `metadata_errors` to `av.open()` only on older PyAV versions. A focused
regression test invokes faster-whisper's real audio decoder on a generated WAV
without loading model weights, and a pytest case checks that the installed
faster-whisper comes from the pinned git commit with `av` 19.1.0. Readiness
also reports `runtime_source_mismatch` for any other faster-whisper install,
including the PyPI 1.2.1 release, because that release cannot decode with PyAV
19. CPU uses CTranslate2's default compute type. An explicit `device="cuda"`
fails closed when CTranslate2 cannot see a CUDA device; the adapter does not
silently move an explicitly requested GPU job to CPU. `device="auto"` leaves
device selection to the pinned runtime.

The `faster-whisper` wheel accepts `device`, `compute_type`, and
`local_files_only` in `WhisperModel`; `transcribe` accepts `language` and
`task="transcribe" | "translate"` and returns timed segments plus language
metadata. Generation first auto-detects the source language. It uses
`task="transcribe"` for English speech and `task="translate"` for other
detected languages, returning timed English SRT cues. Segments are lazy, so
generation consumes them before returning. Readiness checks hash the five
pinned checkpoint files directly by default. Callers can opt in with
`use_cache=True`; the digest cache is keyed by normalized path, file size,
`mtime_ns`, device, and inode. Windows can report unchanged metadata for an
in-place rewrite with restored timestamps, so the opt-in cache may not detect
that rewrite. Leave caching disabled when readiness must verify current bytes.
Run the focused tests with both the test and runtime extras:

```powershell
uv run --project nirmal-core --extra test --extra subtitle pytest nirmal-core/tests/test_subtitles_engine.py -q
```

Upstream evidence:

- [Pinned faster-whisper source revision](https://github.com/SYSTRAN/faster-whisper/commit/2ce7f9d7a9fbe315a5804a33bf7224d42e101174)
- [Upstream PyAV 19 incompatibility report](https://github.com/SYSTRAN/faster-whisper/issues/1589)
- [Pinned model card and file list](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120)
- [Pinned `model.bin` SHA-256](https://huggingface.co/Systran/faster-whisper-small/blob/536b0662742c02347bc0e980a01041f333bce120/model.bin)
- [CTranslate2 CUDA device count API](https://opennmt.net/CTranslate2/python/ctranslate2.get_cuda_device_count.html)

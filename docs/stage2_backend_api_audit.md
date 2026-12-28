# Stage 2 Windows backend API audit

Date: 2026-12-29

Host: Windows x64

Audit branch: `t3/stage-2-backend-api-audit`, based on `origin/main` at
`0f94c77ad994d11e47de20c1786035de4c8d5bf4`

Python used for package introspection: `F:\Nirmal\.venv\Scripts\python.exe`
(Python 3.12.10)

## Scope and status boundary

This is a read-only API and executable-help audit. It records installed package
metadata, import locations, signatures exposed by Python introspection or
installed docstrings/source, and relevant lines from the installed FFmpeg and
ffprobe help. It does not run a Nirmal media pipeline, benchmark, or test.

The Nirmal Stage 2 implementation is still in a separate active branch. This
audit does not claim that any Stage 2 implementation or gate has passed. No
Kukkiri weight payload was opened, loaded, hashed, copied, or changed.

The repository's `nirmal-core/pyproject.toml` pins `av==19.1.0`,
`PyNvVideoCodec==3.0.0`, and `rfdetr==1.14.1`; those versions match the
distributions found in Nirmal's existing `.venv`. The shell's unqualified
`python` was Python 3.15.3 and did not contain these distributions, so all
package introspection below explicitly used the Nirmal Python 3.12 environment.

## Package inventory

Command:

```powershell
@'
import importlib.metadata as md, importlib.util, sys
print('python=', sys.executable, sys.version.split()[0])
for dist in ('av', 'PyNvVideoCodec', 'rfdetr'):
    d = md.distribution(dist)
    print(f'package={dist} version={d.version} root={d.locate_file("")}')
for mod in ('av', 'PyNvVideoCodec', 'rfdetr'):
    s = importlib.util.find_spec(mod)
    print(f'module={mod} origin={s.origin}')
'@ | & 'F:\Nirmal\.venv\Scripts\python.exe' -
```

Observed output:

```text
python= F:\Nirmal\.venv\Scripts\python.exe 3.12.10
package=av version=19.1.0 root=F:\Nirmal\.venv\Lib\site-packages
package=PyNvVideoCodec version=3.0.0 root=F:\Nirmal\.venv\Lib\site-packages
package=rfdetr version=1.14.1 root=F:\Nirmal\.venv\Lib\site-packages
module=av origin=F:\Nirmal\.venv\Lib\site-packages\av\__init__.py
module=PyNvVideoCodec origin=F:\Nirmal\.venv\Lib\site-packages\PyNvVideoCodec\__init__.py
module=rfdetr origin=F:\Nirmal\.venv\Lib\site-packages\rfdetr\__init__.py
```

Importing PyNvVideoCodec selected
`F:\Nirmal\.venv\Lib\site-packages\PyNvVideoCodec\PyNvVideoCodec_131.cp312-win_amd64.pyd`.
The package directory also contains 12.1 and 13.0 native module variants.
PyAV reports these bundled library versions: `libavutil (61, 19, 100)`,
`libavcodec (63, 24, 100)`, `libavformat (63, 16, 100)`,
`libavdevice (63, 5, 100)`, `libavfilter (12, 8, 100)`,
`libswscale (10, 5, 100)`, and `libswresample (7, 6, 100)`. These are the
libraries loaded by PyAV; they are separate from the standalone FFmpeg build
listed below.

## PyAV 19.1.0

Sources: `F:\Nirmal\.venv\Lib\site-packages\av\__init__.py` and the
installed `av.container`, `av.stream`, `av.packet`, and `av.frame` Cython
types. `inspect.signature()` cannot inspect these Cython built-ins on this
installation. The signatures below are their installed docstring forms; they
were not inferred from another PyAV version.

Relevant call forms and documented options:

```text
av.open: open(file, mode='r', **kwargs)
  documented kwargs include format, options, container_options, buffer_size,
  timeout, io_open, and hwaccel
InputContainer.decode(streams=None, video=None, audio=None, subtitles=None, data=None)
InputContainer.demux(streams=None, video=None, audio=None, subtitles=None, data=None)
InputContainer.seek(offset, *, backward=True, any_frame=False, stream=None)
OutputContainer.add_stream(codec_name, rate=None, *, hwaccel=None)
OutputContainer.add_stream_from_template(Stream template: Stream,
    bool opaque: bool | None = None, **kwargs)
OutputContainer.mux(packets: object)
VideoStream.encode(VideoFrame frame: VideoFrame | None = None) -> list
```

`av.open` documents `mode='r'` and `mode='w'`; `format` chooses a specific
container, `options` are passed to the container and streams,
`container_options` are container-only, `buffer_size` applies to Python
file-like objects, `timeout` can be a scalar or `(open timeout, read timeout)`
pair, and `hwaccel` configures accelerated decoding. `decode()` yields decoded
frames; `demux()` yields packets and documents dummy drain packets at end of
input. `seek()` expresses offsets in the selected stream time base, or in
`av.time_base` without a stream; the docstring advises seeking back to a key
frame and decoding forward. `add_stream_from_template()` supports audio,
video, subtitle, data, and attachment stream templates. `VideoStream.encode()`
accepts `None` to drain delayed packets.

Installed timestamp properties document `Frame.pts` and
`Frame.best_effort_timestamp` in `Frame.time_base` units; `Packet.pts`,
`Packet.dts`, and `Packet.duration` use `Packet.time_base`; and stream
`time_base`, `start_time`, `duration`, and `frames` are exposed. This proves
the local binding documents those values and units. It does not establish that
a particular input has valid, monotonic, or complete timestamps, nor that a
chosen seek maps to a requested frame index.

What this confirms: the pinned local PyAV package imports, and its installed
docstrings expose demux/decode/encode and timestamp APIs suitable for a caller
to inspect and use.

Not verified: opening a media file, decoder output, timestamp/frame-count
accuracy, PyAV hardware decode, encoding, packet passthrough, or A/V mux
correctness. No PyAV media operation was run.

## PyNvVideoCodec 3.0.0

Sources: `F:\Nirmal\.venv\Lib\site-packages\PyNvVideoCodec\__init__.py`,
`F:\Nirmal\.venv\Lib\site-packages\PyNvVideoCodec\decoders\SimpleDecoder.py`,
and the loaded native extension named in Package inventory. Native binding
signatures below come from the installed binding docstrings, which explicitly
mark overloaded functions.

```text
CreateDecoder(*args, **kwargs)
  1. CreateDecoder(gpuid: int = 0, codec: _PyNvVideoCodec.cudaVideoCodec = <cudaVideoCodec.H264: 4>,
     cudacontext: int = 0, cudastream: int = 0, usedevicememory: bool = 0,
     maxwidth: int = 0, maxheight: int = 0, outputColorType: _PyNvVideoCodec.OutputColorType = <OutputColorType.NATIVE: 0>,
     enableSEIMessage: bool = 0, bWaitForSessionWarmUp: bool = 0,
     latency: _PyNvVideoCodec.DisplayDecodeLatencyType = <DisplayDecodeLatencyType.NATIVE: 0>, enableDecodeStats: bool = 0)
     -> PyNvDecoder
  2. CreateDecoder(gpuid: int = 0, codec: _PyNvVideoCodec.cudaVideoCodec = <cudaVideoCodec.H264: 4>,
     cudacontext: int = 0, cudastream: int = 0, usedevicememory: bool = 1,
     enableasyncallocations: bool = 1, maxwidth: int = 0, maxheight: int = 0,
     outputColorType: _PyNvVideoCodec.OutputColorType = <OutputColorType.NATIVE: 0>, enableSEIMessage: bool = 0,
     latency: _PyNvVideoCodec.DisplayDecodeLatencyType = <DisplayDecodeLatencyType.NATIVE: 0>, enableDecodeStats: bool = 0)
     -> PyNvDecoder

CreateSimpleDecoder(*args, **kwargs)
  1. CreateSimpleDecoder(encSourceBytes: bytes, gpuid: int = 0,
     cudaContext: int = 0, cudaStream: int = 0, useDeviceMemory: bool = 0,
     maxWidth: int = 0, maxHeight: int = 0, needScannedStreamMetadata: bool = 0,
     decoderCacheSize: int = 0, outputColorType: _PyNvVideoCodec.OutputColorType = 0,
     bWaitForSessionWarmUp: bool = False, enableDecodeStats: bool = False)
     -> SimpleDecoder
  2. CreateSimpleDecoder(encSource: str, gpuid: int = 0,
     cudaContext: int = 0, cudaStream: int = 0, useDeviceMemory: bool = 0,
     maxWidth: int = 0, maxHeight: int = 0, needScannedStreamMetadata: bool = 0,
     decoderCacheSize: int = 0, outputColorType: _PyNvVideoCodec.OutputColorType = 0,
     bWaitForSessionWarmUp: bool = False, enableDecodeStats: bool = False)
     -> SimpleDecoder
  3. CreateSimpleDecoder(stream: object, gpuid: int = 0,
     cudaContext: int = 0, cudaStream: int = 0, useDeviceMemory: bool = 0,
     maxWidth: int = 0, maxHeight: int = 0, decoderCacheSize: int = 0,
     outputColorType: _PyNvVideoCodec.OutputColorType = 0, bWaitForSessionWarmUp: bool = False,
     enableDecodeStats: bool = False, needScannedStreamMetadata: bool = False)
     -> SimpleDecoder

CreateDemuxer(*args, **kwargs)
  1. CreateDemuxer(filename: str) -> PyNvDemuxer
  2. CreateDemuxer(callback: Callable[[bytearray], int]) -> PyNvDemuxer

CreateEncoder(width, height, fmt, usecpuinputbuffer, **kwargs)
```

The Python `SimpleDecoder` wrapper has this installed source signature:

```text
SimpleDecoder(enc_file_path, gpu_id=0, cuda_context=0, cuda_stream=0,
    use_device_memory=True, max_width=0, max_height=0,
    need_scanned_stream_metadata=0, decoder_cache_size=4,
    output_color_type=<OutputColorType.NATIVE: 0>,
    bWaitForSessionWarmUp=False, enableDecodeStats=False)
```

Its source accepts a path, `bytes`, `bytearray`, `memoryview`, `Path`, or a
seekable binary file-like object. The Python wrapper documents these methods:

```text
get_stream_metadata(self)
get_scanned_stream_metadata(self)
get_batch_frames(self, batch_size)
get_batch_frames_by_index(self, indices)
get_index_from_time_in_seconds(self, time_in_seconds)
seek_to_index(self, index)
```

The wrapper source says that a full metadata scan is optional through
`need_scanned_stream_metadata`; its `__len__` reads `num_frames` from stream
metadata and requests scanned metadata when that value is zero and scanning
was enabled. `CreateDecoder` also exposes device-memory and decode latency
options (`NATIVE`, `LOW`, `ZERO`). The installed `CreateEncoder` Python wrapper
documents `extra_output_delay` (default 3, accepted range 0 through 32) and
extracts `cudacontext` / `cudastream`; its remaining keyword arguments are
converted and forwarded to the native encoder. The wrapper transforms nested
`slice` and `timinginfo` fields into native option names. No additional native
encoder option list is claimed here.

Other documented native call forms include
`GetDecoderCaps(gpuid: int = 0, codec: _PyNvVideoCodec.cudaVideoCodec = <cudaVideoCodec.H264: 4>, chromaformat: _PyNvVideoCodec.cudaVideoChromaFormat = <cudaVideoChromaFormat.420: 1>, bitdepth: int = 8) -> dict[str, int>`
and `GetEncoderCaps(gpuid: int = 0, codec: str = 'h264') -> dict[str, int>`.
Neither capability function was called.

What this confirms: the pinned package imports, a CUDA 13.1 named extension was
loaded by the Python wrapper, and the installed API documents path/stream
decoders, metadata/index access, and encoder construction.

Not verified: GPU enumeration, decoder or encoder capability results, opening
any input, frame or PTS behavior, color conversion, NVDEC/NVENC execution,
device-memory ownership, or transcoding. Importing the extension and reading
its signatures do not prove that an actual device operation succeeds.

## FFmpeg and ffprobe

Executable paths observed with `Get-Command`:

```text
ffmpeg.exe  D:\ffmpeg\bin\ffmpeg.exe
ffprobe.exe D:\ffmpeg\bin\ffprobe.exe
```

Commands: `& 'D:\ffmpeg\bin\ffmpeg.exe' -hide_banner -version` and the same
command with `ffprobe.exe`.

Version output:

```text
ffmpeg version 2026-05-13-git-a327bc0561-full_build-www.gyan.dev
ffprobe version 2026-05-13-git-a327bc0561-full_build-www.gyan.dev
built with gcc 16.1.0 (Rev2, Built by MSYS2 project)
ffmpeg libraries: libavutil 60.31.100, libavcodec 62.32.100,
  libavformat 62.15.100, libavdevice 62.4.100, libavfilter 11.17.100
```

The build configuration line includes `--enable-cuvid`, `--enable-ffnvcodec`,
`--enable-nvdec`, and `--enable-nvenc`. That records build flags only.

Commands: `ffmpeg -hide_banner -h full` and `ffprobe -hide_banner -h full`.
The following are exact relevant lines selected from those real help outputs:

```text
FFmpeg:
-progress <url>     write program-readable progress information
-copyts             copy timestamps
-start_at_zero      shift input timestamps to start at 0 when using copyts
-copytb <mode>      copy input stream time base when stream copying
-init_hw_device <args>  initialise hardware device
-filter_hw_device <device>  set hardware device used when filtering
-vsync <>           set video sync method globally; deprecated, use -fps_mode
-map <[-]input_file_id[:stream_specifier][,sync_file_id[:stream_specifier]]>  set input stream mapping
-map_metadata[:<spec>] <outfile[,metadata]:infile[,metadata]>  set metadata information of outfile from infile
-map_chapters <input_file_index>  set chapters mapping
-shortest           finish encoding within shortest input
-muxdelay <seconds>  set the maximum demux-decode delay
-muxpreload <seconds>  set the initial demux-decode delay
-c[:<stream_spec>] <codec>  select encoder/decoder ('copy' to copy stream without reencoding)
-fps_mode[:<stream_spec>]  set framerate mode for matching video streams; overrides vsync
-avoid_negative_ts <int>        E.......... shift timestamps so they start at 0 (from -1 to 2) (default auto)

ffprobe:
-output_format <format>  set the output printing format (available formats are: default, compact, csv, flat, ini, json, xml)
-of <format>        alias for -output_format
-select_streams <stream_specifier>  select the specified streams
-show_format        show format/container info
-show_frames        show frames info
-show_entries <entry_list>  show a set of specified entries
-show_packets       show packets info
-show_programs      show programs info
-show_streams       show streams info
-show_chapters      show chapters info
-count_frames       count the number of frames per stream
-show_private_data  show private data
-bitexact           force bitexact output
-read_intervals <read_intervals>  set read intervals
```

The command `ffmpeg -hide_banner -h muxer=mp4` also reported these MP4 muxer
options:

```text
-brand             <string>     Override major brand
-frag_duration     <int>        Maximum fragment duration
-frag_size         <int>        Maximum fragment size
-movflags          <flags>      MOV muxer flags
-movie_timescale   <int>        set movie timescale (default 1000)
-use_editlist      <boolean>    use edit list (default auto)
-video_track_timescale <int>    set timescale of all video tracks (default 0)
-write_btrt        <boolean>    force or disable writing btrt (default auto)
-write_prft        <int>        Write producer reference time box
```

What this confirms: these exact executables and versions are on PATH, and
their installed help describes the listed stream mapping, timestamp, codec
copy, progress, probe, and MP4 muxer options. The configuration line reports
NVIDIA-related build flags.

Not verified: any input file probe, output file, codec availability at runtime,
successful timestamp preservation, stream selection for an actual file,
subtitles/audio compatibility, sync, or NVENC/NVDEC device use. No ffmpeg or
ffprobe media command was run.

## Installed RF-DETR 1.14.1

Sources: `F:\Nirmal\.venv\Lib\site-packages\rfdetr\__init__.py`,
`variants.py`, `detr\_core.py`, and `inference.py`. The package exports
`RFDETRSegMedium`; its constructor and image prediction signatures are:

```text
RFDETRSegMedium(*, trust_checkpoint: 'bool' = False, **kwargs: 'Any') -> 'None'
RFDETRSegMedium.predict(
    self,
    images: '_ImageInput | Iterable[_ImageInput]',
    threshold: '_ThresholdInput' = 0.5,
    shape: 'tuple[int, int] | None' = None,
    patch_size: 'int | None' = None,
    include_source_image: 'bool' = True,
    *,
    antialias: 'bool' = False,
    **kwargs: 'Any',
) -> '_PredictionOutput'
```

The installed `predict` docstring says image inputs can be paths/URLs, PIL
images, NumPy arrays, or tensors. Three-channel models use RGB arrays/tensors;
tensors must be normalized to `[0, 1]` with shape `(C, H, W)` (a `(B, C, H,
W)` tensor is split into images). `shape` is `(height, width)`, defaults to
model resolution, and must satisfy the model's patch/window divisibility
requirement. The default confidence `threshold` is `0.5`. The docstring says
video, directories, globs, manifests, webcams, and streams should go through
`RFDETRInference` instead of this per-image method.

The separate inference facade has these installed signatures:

```text
RFDETRInference(
    source: 'RFDETR | str | os.PathLike[str]',
    *, device: 'str | torch.device' = 'auto',
    metadata: 'Mapping[str, Any] | str | os.PathLike[str] | None' = None,
    trust_checkpoint: 'bool' = False,
    runtime_options: 'Mapping[str, Any] | None' = None,
) -> 'None'
RFDETRInference.predict(
    self,
    images: '_PredictionInput',
    threshold: '_ThresholdInput' = 0.5,
    shape: 'tuple[int, int] | None' = None,
    patch_size: 'int | None' = None,
    include_source_image: 'bool' = True,
    *, antialias: 'bool | None' = None, stream: 'bool' = False,
    batch: 'int | None' = None, vid_stride: 'int' = 1,
    stream_buffer: 'bool' = False, tta: 'TTAConfig | None' = None,
) -> '_PredictionOutput | Generator[_PredictionResult, None, None]'
```

`RFDETRInference.predict` documents path/video/live-source handling and the
`stream`, `batch`, `vid_stride`, and `stream_buffer` controls. `RFDETRInference`
also accepts a live `RFDETR` model or a path to a checkpoint/export, but no
instance was constructed in this audit. The `RFDETRSegMedium` constructor
exposes `**kwargs`; accepted model-construction keywords were not guessed or
expanded beyond the installed signature.

What this confirms: the installed package exports the registry-aligned
segmentation class and documents image and video inference entry points,
including input layout and thresholds.

Not verified: compatibility of any Kukkiri checkpoint with RF-DETR 1.14.1,
model construction, checkpoint reads, GPU placement, prediction outputs,
mask/box schema for Nirmal, or inference quality. No RF-DETR instance was
created and no Kukkiri weight was accessed.

## Commands and evidence boundary

The Python checks used `importlib.metadata`, `importlib.util.find_spec`,
`inspect.signature`, installed `__doc__` strings, `inspect.getsourcefile`, and
read-only source reads under the existing `.venv\Lib\site-packages` tree.
`PYTHONDONTWRITEBYTECODE=1` was set for Python introspection. No packages were
installed or updated. FFmpeg/ffprobe checks were version and help commands
only. No tests or benchmarks were run.

Signatures and help prove what the locally installed interfaces advertise;
they do not prove the Nirmal Stage 2 call sites, media semantics, hardware
execution, model compatibility, or product gates. Those remain to be checked
against the separate active Stage 2 implementation and real media fixtures.

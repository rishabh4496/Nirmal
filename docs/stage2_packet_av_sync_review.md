# Stage 2 / Stage 4 packet timestamp and A/V sync review

Reviewed 2026-12-29 on `origin/main` at `e3a6deb5167a03bfe8f36be9634084af0b8c9cfa`.

This is a requirements and evidence note. It does not implement or run Nirmal Stage 2/4. The Stage 1 core README says inference, verification, and muxing are later-stage work. No Nirmal mux gate was run or passed. The fixture probes and FFmpeg remux control below are separate from Nirmal.

## What the RFC fixes, and what it leaves open

`docs/nirmal_rfc.md` fixes these relevant rules:

- Section 1 says media timing retains exact integer PTS and rational time base alongside derived display time. Frame ranges are zero-based and inclusive.
- Sections 4 and 5 define `assembly.progress`, the `assemble` stage, and that Stage 4 can consume restored spans only after Stage 3 verification.
- Section 6 stores source frame-rate and time-base numerators/denominators and span frame bounds.

The RFC does not specify packet-copy behavior, PTS versus DTS handling, output time-base rescaling, A/V offset preservation, VFR frame mapping, unknown frame counts, timestamp discontinuities, or a numeric sync tolerance. The span manifest has frame bounds and a nominal frame rate, but no per-frame PTS map. For VFR, frame indices plus `fps_num/fps_den` are not enough to reconstruct presentation times. `docs/kukkiri_architecture_audit.md` independently calls out packet/time-base/keyframe boundaries and audio/subtitle synchronization as requirements for lossless clean-span passthrough.

## Recommended timing contract to close the gap

1. **Use one exact source timeline.** Store each decoded video frame's presentation-order index, integer PTS, duration when known, and rational stream time base (or an equivalent lossless mapping). Store audio stream timing in its own exact rational time base. Compare times as `integer_timestamp * time_base`, using rational arithmetic. Do not compare raw PTS integers across streams or files with different time bases.
2. **Keep PTS and DTS separate.** PTS is presentation time; DTS is decode time. Packet iteration is not necessarily presentation order: H.264 with B frames can have packet PTS go backward while DTS advances. Do not sort packets by PTS and then mux them in that order. Use packet/decode order for packet handling and decoded frame PTS for presentation checks.
3. **Preserve the source A/V relationship.** Keep each stream's source start and end times and the relative audio/video offset. If the output intentionally rebases timestamps, apply one shared offset to all streams and verify the relative offset remains unchanged. Subtracting each stream's own first PTS hides sync errors.
4. **Do not infer frame count from `nb_frames=0`.** In PyAV 19.1 documentation, `Stream.frames` returns zero when the count is unknown. Treat zero or a missing `nb_frames` as "unknown"; count decoded frames or decode through EOF. Do not synthesize count or timestamps from `duration * avg_frame_rate` for VFR or incomplete metadata.
5. **Preserve VFR as timestamps.** Stage 2 should assign span frame indices in decoded presentation order while retaining the per-frame PTS mapping. Stage 4 should emit the corresponding output frames at those source presentation times. `r_frame_rate`, `avg_frame_rate`, and packet count are not substitutes for per-frame timestamps.
6. **Make packet-copy eligibility explicit.** Copy packets only when stream/codec/container compatibility is established, timestamp values can be represented in the output time base, and the video boundaries are independently decodable random-access boundaries. `is_keyframe` alone should not be treated as proof of a closed GOP. If a requested boundary cuts through dependencies, expand the affected video interval to safe random-access points and re-encode that interval, preserving the source presentation timeline. Keep compatible audio continuous on that same timeline.
7. **Handle discontinuities as timeline segments.** A PTS reset, wrap, signaled discontinuity, or unexplained jump must not be flattened into a constant-rate sequence. Preserve and validate each known epoch with a shared A/V mapping. If decoding yields a deterministic presentation timeline, fall back to decoding/re-encoding the affected interval (or full file when no safe boundary exists). If source time cannot be mapped unambiguously, fail with a media-timing error rather than guessing timestamps.
8. **Validate the output by media time.** For unchanged packet streams, compare packet PTS, DTS, and duration after conversion to rational seconds. For re-encoded video, compare decoded presentation-frame times against the corresponding source frame times. For copied audio, compare packet times and durations; for re-encoded audio, compare decoded sample intervals and account for encoder priming/discard metadata. The RFC has no numeric tolerance. Set one before declaring a production mux gate; do not imply that a threshold is already contractual.

## Safe fallback boundaries and concrete failure cases

| Condition | Safe handling | Failure if ignored |
| --- | --- | --- |
| `nb_frames` is `0` or absent | Treat as unknown; count/decode actual frames. | A valid stream is misclassified as empty or an incorrect frame range is computed. |
| PTS values are compared as bare integers | Convert each stream's PTS through its own rational time base first. | A time-base change looks like a timestamp shift, or a real A/V shift is hidden. |
| Video packet PTS decreases in packet order | Keep packet/decode order; check presentation order from decoded frame PTS. | Valid B-frame packets are rejected or muxed in the wrong order. |
| VFR is summarized by a single average rate | Preserve the per-frame PTS sequence; if output cannot represent it, use an explicit conversion policy or fail. | Frames are duplicated/dropped and video timing drifts against audio. |
| Audio and video are independently shifted to zero | Apply a common origin shift only and compare the inter-stream offset. | The output loses a real source offset or introduces a new sync error. |
| A span starts/ends inside a dependent GOP | Expand to safe random-access boundaries and re-encode that interval. | The passthrough segment can begin with missing reference pictures or show decode corruption. |
| A timestamp jump/reset is treated as ordinary CFR timing | Keep the discontinuity/epoch explicit; decode/re-encode only when it can be mapped safely. | A real gap is collapsed, or timestamps from separate epochs are mixed. |
| `packet.dts is None` is used as the only "flush packet" test | Check the actual empty/drain condition and preserve valid payload packets. | A valid reordered keyframe can be dropped. PyAV 19.1 docs call out a valid keyframe with no DTS in a B-frame stream. |
| Stream/container `duration` is used as the only end boundary | Inspect packet/frame timestamps and durations too. | Stale duration metadata truncates or extends a track. The fixture below has a concrete mismatch. |

If neither safe packet boundaries nor a deterministic decoded timeline can be established, the safe boundary is the whole input and the safe result is a clear failure, not a guessed offset or frame rate.

## Verified probe and comparison commands

The commands below were run with the installed Windows FFmpeg build listed in Evidence. `ffprobe -h full` on this installation lists `-show_packets`, `-show_frames`, `-show_entries`, `-select_streams`, `-count_frames`, `-count_packets`, and `-of`. `ffmpeg -h full` lists `-copyts`, `-map`, `-c`, and the MPEG-TS muxer option `-mpegts_copyts` (`don't offset dts/pts`, default `auto`).

Set paths in PowerShell:

```powershell
$input = 'C:\path\to\input.ts'
$output = 'C:\path\to\output.ts'
```

Probe stream metadata and explicit read counts:

```powershell
ffprobe -v error -count_frames -count_packets -show_streams -show_format -show_entries 'stream=index,codec_type,codec_name,time_base,start_pts,start_time,duration_ts,duration,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,nb_read_packets:format=format_name,start_time,duration' -of json $input
```

Probe encoded packet timestamps, separately by audio/video stream:

```powershell
ffprobe -v error -select_streams v:0 -show_streams -show_packets -show_entries 'stream=index,codec_type,time_base:packet=stream_index,pts,dts,duration,flags' -of json $input
ffprobe -v error -select_streams a:0 -show_streams -show_packets -show_entries 'stream=index,codec_type,time_base:packet=stream_index,pts,dts,duration,flags' -of json $input
```

For frame-level checks after decoding or re-encoding, use decoded frame timestamps rather than packet order. The stream's `time_base` is needed to turn `best_effort_timestamp` into time:

```powershell
ffprobe -v error -select_streams v:0 -show_streams -show_frames -show_entries 'stream=index,time_base:frame=pts,best_effort_timestamp,pkt_duration,key_frame,pict_type' -of json $input
ffprobe -v error -select_streams a:0 -show_streams -show_frames -show_entries 'stream=index,time_base,sample_rate:frame=pts,best_effort_timestamp,nb_samples,side_data_list' -of json $input
```

For a packet-copy/remux path, this Python standard-library comparator reads `ffprobe` JSON and compares exact rational PTS/DTS/duration values. It was run against the fixture and an FFmpeg-only stream-copy remux. Use it only where packet identity/order is expected to remain the same; it is not a packet-equality gate for re-encoded spans.

```powershell
@'
import json, subprocess, sys
from fractions import Fraction

def timeline(path, selector):
    args = ['ffprobe', '-v', 'error', '-select_streams', selector,
            '-show_streams', '-show_packets',
            '-show_entries', 'stream=index,codec_type,time_base:packet=pts,dts,duration',
            '-of', 'json', path]
    doc = json.loads(subprocess.check_output(args, text=True))
    if len(doc.get('streams', [])) != 1:
        raise RuntimeError(f'{path}: expected one {selector} stream')
    stream = doc['streams'][0]
    tb = Fraction(stream['time_base'])
    def scaled(packet, key):
        return None if key not in packet else int(packet[key]) * tb
    packets = [(scaled(p, 'pts'), scaled(p, 'dts'), scaled(p, 'duration'))
               for p in doc.get('packets', [])]
    return stream, packets

source, output = sys.argv[1:]
for selector in ('v:0', 'a:0'):
    src_stream, src = timeline(source, selector)
    out_stream, out = timeline(output, selector)
    print(f'{selector}: input_tb={src_stream["time_base"]} input_packets={len(src)} '
          f'output_tb={out_stream["time_base"]} output_packets={len(out)} '
          f'exact_pts_dts_duration_equal={src == out}')
'@ | py -3 - $input $output
```

If a container applies a deliberate common timestamp offset, adjust the comparator to report the same offset for both streams and compare the preserved A/V difference. Do not independently zero each stream. For VFR or re-encoded spans, compare source/output decoded frame times and audio sample intervals instead of requiring equal packet counts.

## Evidence collected

### Fixture facts (not Nirmal results)

The file `%TEMP%\nirmal-stage2-fixtures-20261229\av-sync.ts` existed at 92,120 bytes. The command in this note reported MPEG-TS with stream 0 H.264 video and stream 1 AAC mono audio. Both streams reported time base `1/90000`.

- Video: `start_pts=132000` (`1.466667 s`), `duration_ts=360000` (`4 s`), 120 read packets and 120 decoded frames. All packet PTS/DTS values were present. Sorting frame PTS gave 119 equal deltas of 3,000 ticks (`1/30 s`).
- Audio: `start_pts=130080` (`1.445333 s`), 189 read packets and 189 decoded frames. All packet PTS/DTS values were present. Its packet PTS deltas were 1,920 ticks (`0.021333... s`). Audio begins 1,920 ticks (about 21.333 ms) before video; that source relationship must not be erased by separately zeroing streams.
- The video packet PTS sequence begins `132000, 144000, 138000, 135000, 141000` while DTS begins `126000, 129000, 132000, 135000, 138000`. The decoded video frames are in presentation order with PTS deltas of 3,000 ticks; the probe also reports B pictures. This is a concrete reason not to require packet-order PTS monotonicity.
- The direct stream probe did not provide `nb_frames`; with `-count_frames -count_packets`, ffprobe provided `nb_read_frames` and `nb_read_packets`. The fixture itself therefore demonstrates "missing count metadata," not a literal `nb_frames=0` value.
- The audio stream's reported `duration_ts=343680` (`3.818667 s`) does not match 189 contiguous packets of 1,920 ticks each (`362880` ticks, `4.032 s` total packet duration). The last audio packet starts at PTS 491040 and has duration 1920. This note records the probe discrepancy without assigning a cause; it is evidence to inspect packet/frame timing rather than trust one duration field.
- No per-stream PTS gap was observed in the probed fixture timeline. It is a steady 30 fps video plus regular AAC packet timing; it does not test VFR or timestamp discontinuity handling.

### FFmpeg stream-copy control (not a Nirmal test)

The following command created a separate FFmpeg remux output in the fixture's temp directory; it did not edit the input:

```powershell
ffmpeg -hide_banner -loglevel warning -copyts -i $input -map 0:v:0 -map 0:a:0 -c copy -mpegts_copyts 1 $output
```

The rational comparator returned `exact_pts_dts_duration_equal=True` for video (120 packets) and audio (189 packets); both input/output stream time bases were `1/90000`. This validates the probe/comparison procedure on a simple FFmpeg stream-copy control only. It does not validate Nirmal, Stage 2, Stage 4, mixed restored/passthrough segments, VFR, or discontinuity behavior.

### Installed tools and PyAV documentation

- `ffmpeg` and `ffprobe`: `2026-05-13-git-a327bc0561-full_build-www.gyan.dev`; `libavformat 62.15.100`, `libavcodec 62.32.100`.
- The default `py -3` environment raised `ModuleNotFoundError: No module named 'av'`. Nirmal's `nirmal-core/pyproject.toml` pins optional `av==19.1.0`; it is not installed in this environment. No PyAV runtime probe was performed.
- The PyAV 19.1 documentation page currently labels itself `19.1.1pre0`. Its API docs define PTS/DTS/duration in packet time-base units, explain stream/frame time bases and timestamp rescaling, say unknown `Stream.frames` is reported as zero, and warn that frame-rate attributes may not be accurate. Its remux cookbook also warns that a valid reordered keyframe can have no DTS, so `dts is None` alone is not a safe empty-packet test.

## References

- Local RFC: [`docs/nirmal_rfc.md`](nirmal_rfc.md), Sections 1, 4, 5, 6, and 9.
- Local audit note: [`docs/kukkiri_architecture_audit.md`](kukkiri_architecture_audit.md), the passthrough requirement in the gap table. No Kukkiri file was edited.
- Local stage README: [`nirmal-core/README.md`](../nirmal-core/README.md), current later-stage implementation status.
- PyAV 19.1 API: [time](https://pyav.basswood.io/docs/19.1/api/time.html), [streams](https://pyav.basswood.io/docs/19.1/api/stream.html), [packets](https://pyav.basswood.io/docs/19.1/api/packet.html), and [remux cookbook](https://pyav.basswood.io/docs/19.1/cookbook/basics.html#remuxing).

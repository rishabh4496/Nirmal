# Nirmal upscale engine boundary

`publish_verified_spandrel_part` is the supported real-model path. It requires a
registry entry with complete provenance and artifact metadata, checks the
artifact's byte count and SHA-256, loads it through Spandrel, then sends decoded
PyAV windows through the frame adapter. A part is fully decoded and verified
before the temporary file is atomically published.

No verified upscaler artifact is present in this repository. The registered
`fast.realesrgan-x4plus` candidate is unavailable: its current record has no
pinned revision, expected byte count, or SHA-256, and its recorded upstream
`.pth` filename is rejected by the loader. No real inference or selectable
upscaler is claimed. The identity adapter used to exercise media plumbing is
defined in the focused test module only.

To enable a real artifact, the registry must have all of the following facts
from the artifact source and license records:

- Canonical source repository and an immutable release revision or commit.
- Exact final artifact filename in the weights root.
- Exact artifact size in bytes and the lowercase or uppercase 64-digit SHA-256.
- Separate code and checkpoint license identifiers, with evidence tied to the
  source revision.
- A Spandrel-loadable `.safetensors` file with the registered scale and RGB
  channel contract.

The currently recorded Real-ESRGAN upstream asset is a `.pth` checkpoint. It
cannot be substituted for the accepted safetensors file. If a safetensors
conversion is supplied, record its own filename, byte count, SHA-256, and
conversion provenance, including the exact input checkpoint revision and the
conversion procedure. Do not fill any registry fields from guessed or
unverified artifact data. Until those records and matching local bytes exist,
`engine_status` and `create_spandrel_adapter` must continue to refuse inference.

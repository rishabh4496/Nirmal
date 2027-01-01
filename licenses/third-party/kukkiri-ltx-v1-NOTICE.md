# kiyo-ltx-v1: notices

**The LTX files in this folder are Derivatives of LTX-2.x by Lightricks Ltd.** They are distributed **exclusively under
the LTX-2.x Community License Agreement** (`LICENSE-LTX-2.x.txt`, a complete copy), including Section 4, Attachment A
(use restrictions) and the Lightricks Acceptable Use Policy, which apply to everyone who uses them. Commercial
Entities as defined there (annual revenues of USD 10,000,000 or more) need a paid licence from Lightricks before any use.

Modified files (LTX-2.x Community License §3.3):

| File | Changes made by the kukkiri authors |
|---|---|
| `kiyo-ltx-v1-transformer.safetensors` | LTX-2.5 transformer, fine-tuned by the kukkiri authors to restore mosaics; video branch only; quantized to INT8 |
| `kiyo-ltx-v1-vae.safetensors` | LTX-2.5 video VAE, in its own file |
| `kiyo-ltx-v1-prompt.safetensors` | a fixed prompt embedding made with LTX-2.5's text encoder |
| `kiyo-ltx-v1-lora.safetensors` | the restore LoRA itself, trained by the kukkiri authors on LTX-2.5 (optional: kukkiri uses the merged transformer above) |

Content made with kiyo-ltx is machine-generated; disclose it as such wherever you publish it (Attachment A, item 5).

The other files (`kiyo-ltx-v1-detector*`, `kiyo-ltx-v1-restorer.safetensors`) are the kiyo-v4 detector and restorer,
which are not LTX derivatives; they are under the repository's GPL-3.0 licence (`../LICENSE`), like `v4/`.

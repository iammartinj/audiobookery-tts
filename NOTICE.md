# Third-party components

The MIT licence in [`LICENSE`](LICENSE) covers the Audiobookery source code
only. The pieces below carry their own terms.

## Bundled in this repository

| Component | Licence | Location |
|---|---|---|
| [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) | SIL Open Font License 1.1 | `fonts/` — full text in [`fonts/OFL.txt`](fonts/OFL.txt) |
| Czech pronunciation data, adapted from [Wikislovník](https://cs.wiktionary.org/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `vyslovnost_cs.json` |

The font is redistributed under the OFL, which permits bundling provided the
licence travels with it. Audiobookery loads it for its own process only, via
`AddFontResourceEx` with `FR_PRIVATE`; nothing is installed into the system.

`vyslovnost_cs.json` is adapted from pronunciation data in Wikislovník, the Czech
Wiktionary, by its contributors, as extracted by [kaikki.org](https://kaikki.org/)
with [wiktextract](https://github.com/tatuylonen/wiktextract). The adaptation keeps
only the soft *ti/di/ni* readings and rewrites them with a háček;
[`vyslovnost_wiki.py`](vyslovnost_wiki.py) records exactly how. The file is
distributed under CC BY-SA 4.0, like its source — the MIT licence does not apply
to it.

## Downloaded at runtime — not part of this repository

| Component | Licence | Note |
|---|---|---|
| [Chatterbox TTS](https://github.com/resemble-ai/chatterbox) | MIT | the synthesis engine, installed via pip |
| [`ResembleAI/chatterbox`](https://huggingface.co/ResembleAI/chatterbox) | see model card | base weights, ~3 GB |
| [`ResembleAI/chatterbox-turbo`](https://huggingface.co/ResembleAI/chatterbox-turbo) | MIT | distilled decoder `s3gen_meanflow.safetensors`, ~1.1 GB, only when *fast decoder* is on |
| [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT | speech recognition for the *transcription check*, ~1.6 GB, only when it is on |
| [`Thomcles/Chatterbox-TTS-Czech`](https://huggingface.co/Thomcles/Chatterbox-TTS-Czech) | see model card | Czech checkpoint, access-gated |
| [`pekiskol/chatterbox-tts-slovak`](https://huggingface.co/pekiskol/chatterbox-tts-slovak) | see model card | Slovak checkpoint |
| [`ResembleAI/Chatterbox-Multilingual-pt-br`](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br) | see model card | Brazilian Portuguese |
| [`Thomcles/Chatterbox-TTS-French`](https://huggingface.co/Thomcles/Chatterbox-TTS-French) | see model card | French |
| [`Thomcles/Chatterbox-TTS-Persian-Farsi`](https://huggingface.co/Thomcles/Chatterbox-TTS-Persian-Farsi) | see model card | Persian, access-gated |
| [`Mamsu/chatterbox-tts-et-lobiseja`](https://huggingface.co/Mamsu/chatterbox-tts-et-lobiseja) | see model card | Estonian |
| [`multimodalart/higgs-audio-v3-tts-4b-transformers`](https://huggingface.co/multimodalart/higgs-audio-v3-tts-4b-transformers) | Boson AI licence, research and non-commercial use only | optional voice model, ~8.7 GB, only when Higgs is selected — see below |
| [`bosonai/higgs-audio-v2-tokenizer`](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer) | see model card | audio codec for Higgs, ~0.8 GB |
| [Perth](https://github.com/resemble-ai/perth) | see repository | watermarker, pulled in by Chatterbox |

### Higgs Audio v3

Built with Higgs Audio v3 licensed from Boson AI USA, Inc.

The MIT licence of Audiobookery does not extend to this model or to the audio it
produces. This is a summary, the full text on the model page decides:

- research and non-commercial use only;
- cloning a real person's voice needs that person's explicit consent, and there
  is no exception for personal use;
- products built with the model must carry the attribution above. Audiobookery
  writes it into the comment tag of every MP3 made with Higgs.

**No model weights are committed to this repository.** Everything is fetched
from Hugging Face on first use, under whatever terms the individual model
carries. Check the model card before using a checkpoint commercially — the
community fine-tunes vary, and some are trained on datasets with their own
restrictions.

Adding a model to [`modely.json`](modely.json) does not grant you any rights to
it. That stays between you and whoever published it.

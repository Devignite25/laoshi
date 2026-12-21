# Laoshi 老师

A private Mandarin tutor for Android that runs entirely on your phone. Nothing you say or type leaves it.

- **Tutor:** Gemma 4 (E2B or E4B) on the phone through LiteRT-LM. Ask how to say anything; she teaches it as a phrase
  card with pinyin, meaning, and Play / Slow / Say it / Save.
- **Tone judge:** our own tone model listens to you say a phrase and colors each syllable: green right, orange wrong
  tone, red not heard. It writes down what it hears without knowing what you meant, so it can't be fooled.
- **Speech:** the phone's own on-device speech recognition and voice.
- **My Deck:** save phrases as you go. No fixed course.
- An animated avatar tutor in the background.

The app also serves Mandarin speakers learning English (English judging comes later).

## Install

Download the APK from [Releases](https://github.com/Devignite25/laoshi/releases). On first start the app downloads
Gemma (2.6 or 3.7 GB, Wi-Fi by default); the tone judge (318 MB) downloads from Settings or the first time you tap
🎤 Say it. Every download is checked against its SHA-256.

Needs Android 12+, a 64-bit ARM phone, and about 8 GB of memory.

## Folders

- `v2/` — the current app (Kotlin, Jetpack Compose). Build: `cd v2 && ./gradlew :app:assembleDebug`
- `training/` — tone model training, export and evaluation scripts
- `docs/` — the v2 spec
- `app/`, `server/`, `tools/` — v1 (retired: a PC-server version)

## Tone model

Fine-tuned from [jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn)
(Apache-2.0) on AISHELL-1, THCHS-30 and Mozilla Common Voice. It outputs initials and toned finals (CTC).
On held-out native speech (int8): 12.9% syllable error counting tone, 94.7% tone accuracy when the sound is right.

## Credits

- Model engine code adapted from [Google AI Edge Gallery](https://github.com/google-ai-edge/gallery) (Apache-2.0)
- [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) (Apache-2.0), [ONNX Runtime](https://onnxruntime.ai) (MIT)
- [houbb/pinyin](https://github.com/houbb/pinyin) (Apache-2.0)
- [three.js](https://threejs.org) and [three-vrm](https://github.com/pixiv/three-vrm) (MIT)
- Avatars: Karindou 式神 Collection (CC0)

## License

AGPL-3.0. See [LICENSE](LICENSE).

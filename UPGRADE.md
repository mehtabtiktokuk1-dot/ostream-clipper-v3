# Upgrading from v2 (single-file `clipper.py`) to v3

Everything v2 accepted still works: every command-line flag and every `IN_*` variable of the old workflow
(`--url --mode --niche --num-clips --clip-len --start --end --layout --facecam --cam-size --game-fit --captions --hook
--language --whisper-model --quality --resolution --fps --snap --focus --segment-minutes --live-max-minutes
--auto-continue --chain-index`) keeps its meaning, and `COHERE_API_KEY`, `YT_COOKIES`, `PROXY_URL` and the Telegram secrets
are read the same way. The old `crop` layout is now called `letterbox` (the old name is accepted).

## What changed

| Area | v2 | v3 |
|---|---|---|
| Layout | 4:5 letterbox, ~40 % of the screen unused | full 9:16: split / pip / duo / talk / fill / blur / letterbox, chosen per clip |
| Gameplay reframe | static centre crop | virtual camera that follows the action (dead zones, smoothing, speed limit) |
| Facecam | found once from the first clip | found per run from the picture (edges + face), refined to the exact box, tracked, painted out of the gameplay panel |
| Faces | Haar cascade | YuNet (bundled ONNX), head-incl.-hair framing, active-speaker detection |
| Hype detection | audio loudness in fixed windows | audio (baseline-relative, pitch, laughter, optional YAMNet) + lag-corrected chat + YouTube replays + transcript + motion, fused per niche; adaptive clip boundaries snapped to pauses |
| AI | Cohere only | Cohere, Anthropic, OpenAI, Gemini, Groq, OpenRouter, Ollama, any OpenAI-compatible endpoint; works offline too |
| Captions | one style, 78 % height (under the app UI) | six styles, platform safe zones, emphasis words, RTL/Indic text, hook for the first seconds only |
| Editing | none | zoom punch / push / shake, jump cuts, sfx, music ducking, grade, sharpening, progress bar, handle / logo |
| Audio | single-pass loudnorm | EQ + compression + two-pass loudnorm + limiter, profanity mask or bleep |
| Pipeline | sequential, many re-encodes | one decode → threaded compositor → one encode, cached analysis, hardware encoders when present |
| Outputs | mp4 | mp4 + cover jpg + .txt (title/tags/description) + `moments.json` + `report.html` + `manifest.csv/json` |
| Modes | auto / vod / live | + analyze, rerender, preview, selftest, doctor, `--exact` |
| Code | 1 file, ~1300 lines | `streamclip/` package (about 7k lines), 95 tests |

## Things to know
- It is a package now. Upload the whole folder to GitHub, or use the one-file build (`dist/clipper.py`, see README).
- The workflow form has the same 25-input limit as before; rarely used options go in the **extra** box as `key=value`.
- Clips are 1080×1920 (was 1080×1350). `resolution = 1440` gives 1440×2560.
- `clipper.toml` (see `clipper.example.toml`) lets you keep your preferred settings in the repo.

# Stream Clipper v3

Give it a live stream or a video link (YouTube, Twitch, Kick, a file…). It finds the moments that are actually worth
clipping, then cuts and edits each one into a finished **1080×1920 vertical clip**: reframed to follow the action,
facecam handled, word-by-word captions, a hook headline, punch-in zooms, sound design, loudness-matched audio and a cover
image. It runs on GitHub Actions (phone friendly) or on your own computer.

## What's new in v3 (all of it is in this repo, nothing needs a paid service)

**Finding the moments**
- Hype detection fuses *audio* (loudness jumps against the local baseline, pitch rises, laughter, screams, optional
  audio-event model), *chat* (message rate, emote/caps/laugh share — the reaction delay is measured automatically per stream),
  YouTube "most replayed", the *transcript* (hype words, questions, exclamations, numbers) and *video motion / scene cuts*.
  Weights depend on the niche; a missing signal is simply left out.
- Clip boundaries follow the hype curve (lead-in → peak → reaction), then snap to pauses so nobody is cut mid-word.
  `length_mode = fixed` gives exact lengths instead.
- Optional AI re-ranking (Cohere, Anthropic, OpenAI, Gemini, Groq, OpenRouter, Ollama or any OpenAI-compatible endpoint):
  scores each candidate, checks it is a complete moment, writes hook / title / hashtags, and can mine the whole transcript.
  Works fully offline too (rule-based scoring and hooks).
- `prompt = "funny rage moments"` / `"when he talks about the trade"` searches for what you describe.
- Duplicate protection (time gap, overlap, repeated content), and for live: segments overlap so a moment on a boundary is not lost.

**Reframing and layouts** (`layout = auto` decides per clip)
- **split** — facecam strip on top (face-tracked, hair included), gameplay below that follows the action.
- **pip** — full-screen gameplay with a round facecam bubble. **duo** — two people stacked, speaker ring on whoever talks.
  **talk** — one speaker, smooth face-tracked crop. **fill / blur / letterbox** — full-screen smart crop, whole frame over
  a blurred background, or classic 4:5.
- Webcam is found automatically from the picture (edges + face), refined to the exact box and painted out of the gameplay
  panel so it is not shown twice. Force a corner with `facecam`, or give an exact box with `cam_rect`.
- Virtual camera with dead zones, smoothing and limited pan speed (no jitter), sub-pixel scaling, content-aware zoom.
- **Podcast / IRL adaptive framing:** one visible person is cropped full-screen and kept near centre; two simultaneous faces
  become stacked top/bottom panels. When a solo camera shot switches to another tracked person, the crop uses a short
  cross-dissolve; face movement is followed with smoothed camera motion. Brief detection dropouts are stabilised.
- **Gaming:** an actual webcam face triggers the facecam/gameplay split; the lower gameplay panel follows the main motion
  area. Faces inside the game itself do not hijack the crop when no webcam is detected.
- Captions and hook sit inside the safe zones of TikTok / Reels / Shorts (not under the app buttons).

**Editing**
- Six caption styles (pop, karaoke, minimal, neon, box, bold) with emphasis colours for numbers, shouted words and AI-picked
  words; profanity masked or bleeped. Right-to-left scripts (Urdu, Arabic, Persian, Hebrew) are laid out in the right word
  order, Hindi (Devanagari) renders correctly too — these use the system fonts (the workflow installs Noto), the bundled
  display fonts are Latin only. Checked on rendered frames; not checked against real Urdu/Hindi speech recognition.
- Hook headline for the first seconds (box or text), progress bar, @handle / logo watermark.
- Zoom punch-ins on emphasis and peaks, impact shake, jump-cut zoom, dead-air removal for talk content, synthesised
  whoosh / hit sound effects, optional music auto-ducked under speech.
- Colour grade (clean / pop / cinematic), sharpening after scaling, two-pass loudness normalisation (−14 LUFS) with limiter.
- Five editing styles that bundle all of the above: `hype`, `clean`, `podcast`, `cinematic`, `minimal`.

**Pipeline**
- One decode → multi-threaded compositor → one encode (colour-accurate BT.709, no repeated re-compression).
- Cached analysis, parallel work where it is safe, hardware encoders when present (NVENC / VideoToolbox).
- `report.html` per run (hype timeline + every clip with reasons), `moments.json`, `manifest.csv/json`, a `.txt` with
  title / tags / description next to every clip, Telegram / Discord / GitHub Release delivery.
- `rerender` mode: change style, layout or captions on moments you already found without analysing again; `--pick 1,3`.
- `preview`, `selftest`, `doctor` modes so you can check the setup before spending a long run.

## Setup on GitHub (works from a phone browser, "Desktop site")

1. Create a **private** repository.
2. Put the project in it.
   - **Easiest from a phone (3 files):** `dist/clipper.py` is the whole program in **one** self-unpacking file (rebuild it
     any time with `python tools/make_bundle.py`). Upload it as `clipper.py`, plus `requirements.txt`, plus
     `.github/workflows/clipper.yml` (*Add file → Create new file*, typing the full path creates the folders; paste the text).
   - **Normal:** upload the whole folder (drag it into *Add file → Upload files* from a computer, or `git push`).
3. *Settings → Secrets and variables → Actions → New repository secret* (all optional):

   | Secret | What for |
   |---|---|
   | `COHERE_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` | AI scoring, hooks, titles (first one found is used; `llm=...` in *extra* picks one) |
   | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | any OpenAI-compatible endpoint |
   | `YT_COOKIES` | YouTube anti-bot (see Troubleshooting) |
   | `PROXY_URL` | optional proxy, e.g. `http://user:pass@host:port` |
   | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | every clip is sent to your Telegram |
   | `DISCORD_WEBHOOK_URL` | every clip is posted to a Discord channel |
4. *Settings → Actions → General → Workflow permissions* → **Read and write permissions**.

### Run it
*Actions → Stream Clipper → Run workflow*

1. **First run: `mode = selftest`** (no link). Renders demo clips on generated footage and checks loudness, layouts,
   facecam detection and hype detection — if it is green, the install is good. `mode = doctor` only lists what is missing.
2. **Gaming/IRL streamers: run `mode = preview` once** with a link and a `start_time` where the facecam is visible. You get
   `preview_detection.png` (green box = detected webcam) and `preview_clip.mp4` (your layout, captions and hook).
3. **Real run:** link + niche + number of clips. VODs: optional `start_time` / `end_time`. Live: segments of
   `segment_minutes` are recorded and clipped while the next one records; a run lasts ~5.5 h and then starts the next run itself.
4. Clips appear in **Releases** (download on the phone) and as a run artifact (7 days), and in Telegram/Discord if configured.

Anything not in the form goes into **extra** as `key=value`:
`punch=strong sfx=on min_score=0.4 llm=anthropic caption_scale=1.15 handle=@me`

## Run it on your own computer

```bash
pip install -r requirements.txt        # needs ffmpeg installed (with libass)
python clipper.py --mode selftest
python clipper.py --url "https://www.twitch.tv/videos/123456789" --niche gaming --num-clips 6
python clipper.py --url stream.mp4 --niche podcast --prompt "when they argue about money"
python clipper.py --url "https://youtu.be/..." --exact --start 00:12:10 --end 00:12:48     # one clip, exactly this range
python clipper.py --mode analyze --url ...       # only find moments (moments.json + report.html), render nothing
python clipper.py --mode rerender --url ... --moments output/moments.json --pick 1,3 --style cinematic
python clipper.py --help                         # every option, with defaults
```

Options can also live in `clipper.toml` (copy `clipper.example.toml`). Precedence, lowest to highest: defaults → niche →
style → `clipper.toml` → workflow/env (`IN_*`) → command line → *extra* / `--set key=value`.

## The options you will actually use

| Option | Values | Notes |
|---|---|---|
| `niche` | gaming, irl, podcast, general | what a "good moment" means; podcasts use transcript mining and light jump cuts |
| `style` | auto, hype, clean, podcast, cinematic, minimal | bundles captions, zooms, shake, grade, sfx |
| `layout` | auto, split, pip, fill, blur, talk, duo, letterbox | an impossible choice (split without a webcam) falls back and says so |
| `facecam` / `cam_rect` | auto, corner name, none / `x,y,w,h` fractions | use when auto-detection picks the wrong box |
| `game_fit` | auto, smart, fill, wide | smart follows the action, wide shows the whole game |
| `caption_style` | pop, karaoke, minimal, neon, box, bold | `caption_scale`, `caption_y`, `accent`, `profanity` fine-tune |
| `num_clips`, `clip_len`, `min_gap`, `min_score`, `length_mode` | | how many, how long, how spread out |
| `prompt` | free text | search by description |
| `language`, `whisper_model`, `translate` | `ur`, `hi`, `small`, … | speech recognition (faster-whisper) |
| `quality`, `resolution`, `fps` | fast/high/max, 1080/1440, 30/60 | on the 2-core test box a 20 s clip took ~27 s to render; GitHub's 4-core runners should be faster |
| `punch`, `shake`, `grade`, `sfx`, `tighten`, `music` | | editing effects, each can be turned off |

## Troubleshooting

- **"Sign in to confirm you're not a bot" (YouTube).** Datacentre IPs (GitHub) are often challenged. The workflow starts a
  PO-token helper automatically; adding your browser's cookies as the `YT_COOKIES` secret (Netscape format, exported with a
  "cookies.txt" extension while logged in) or a `PROXY_URL` fixes most cases. Twitch/Kick are rarely affected.
- **Facecam not found / wrong box.** Run `mode = preview`, look at `preview_detection.png`; then set `facecam=bottom-right`
  (+ `cam_size`) or an exact `cam_rect`. `facecam=none` skips the split layout.
- **No captions.** The speech model could not be downloaded or loaded; the log says `whisper … unavailable`. Clips are still
  made without captions. Re-run, or try `whisper_model=tiny`.
- **Wrong moments for a podcast / talk stream.** Use `niche=podcast` (or `deep=on`) and an AI key; use `prompt` to steer.
- **Podcast/IRL crops are not following a speaker.** Check `track=true` (the default); adaptive solo/duo framing runs
  in `layout=auto`, `talk` or `duo`. The default podcast/IRL path ignores automatic game-style facecam detection; for an
  intentional webcam overlay, set `facecam=bottom-right` or provide `cam_rect=...`.
- **Too slow.** `quality=fast`, `whisper_model=tiny`, fewer clips, shorter `clip_len`, or `style=minimal`.
- **A clip starts or ends oddly.** `snap=false` turns pause-snapping off; `length_mode=fixed` forces exact lengths; or
  re-run just that clip with `--mode rerender --pick N` after editing its `start`/`end` in `moments.json`.
- Run `python clipper.py --mode doctor` — it lists missing tools and tells you what each one is for.

## What was verified, and what was not

Current build verification: 97 non-slow tests pass, including adaptive podcast/IRL solo/duo framing, subject-switch
transitions, gameplay face handling, camera tracking, layouts and single-file bundle unpacking. This build's four
end-to-end render tests were not completed in the current execution environment, so full real-media render behaviour
should still be checked with `mode=preview` and a short VOD before a long batch run.

**Not possible to run in that sandbox, so they have not been exercised for real:** downloading speech and audio-event models,
the AI providers, yt-dlp / streamlink / chat-downloader against real sites, a real live recording, GPU encoders.
Those code paths fail soft (the run continues without that signal and says so), and `selftest` / `preview` on your
first Actions run will show you quickly whether anything environment-specific needs attention.

## Project layout

```
clipper.py            entry point                 clipper.example.toml   copy to clipper.toml
streamclip/           the program                 .github/workflows/     GitHub Actions form
  hype.py pipeline.py   moment finding + control    tools/make_bundle.py   builds the single-file edition
  layouts.py camera.py faces.py visual.py   reframing
  captions.py render.py fx.py audiofx.py    editing
  audio.py chat.py speech.py llm.py media.py   inputs and signals
tests/                pytest -q   (add -m "not slow" to skip the end-to-end renders)
assets/fonts, models/ bundled fonts (OFL) and the YuNet face model (MIT) — see the licence files next to them
```

## Credits and research this design builds on
- Platform safe zones for vertical video (caption and hook placement).
- Google **AutoFlip** (scene-aware reframing: shot detection, saliency, stationary / panning / tracking cameras).
- **Lightor** (ICDE 2020): chat reactions lag the event by ~20 s — the reason chat is lag-corrected here.
- **OpusClip** feature set (split layouts, speaker tracking, prompt-based moment search, keyword-highlighted animated captions).
- **faster-whisper** (CTranslate2) for speech, **YuNet** (OpenCV Zoo) for faces, **YAMNet** (AudioSet) for audio events,
  **yt-dlp**, **streamlink**, **chat-downloader**, **FFmpeg / libass**, **OpenCV**.
- Fonts: Anton, Archivo Black, Poppins, Inter (SIL OFL 1.1).

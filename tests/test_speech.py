import types
import numpy as np
from streamclip import speech as S


def W(text, t=0.0, dt=0.4, gap_after=None):
    out = []
    for i, w in enumerate(text.split()):
        out.append({"w": w, "s": t, "e": t + dt * 0.8})
        t += dt + ((gap_after or {}).get(i, 0))
    return out


def test_profanity_mask_and_bleep():
    ws = W("this is fucking insane, holy shit!")
    out, r = S.apply_profanity(ws, "mask")
    assert out[2]["w"].startswith("f**") and out[2]["prof"] and r == []
    out, r = S.apply_profanity(ws, "bleep")
    assert len(r) == 2
    assert S.apply_profanity(ws, "keep")[0][2]["w"] == "fucking"
    assert not S.is_profane("class") and not S.is_profane("assistant") and S.is_profane("Fuck!")
    assert S.mask_word("Shit!") == "S***!"


def test_text_features_alerts_and_hype():
    hot = W("NO WAY!! oh my god did you see that!! that was insane!")
    f = S.text_features(hot, 0, 5)
    assert f["keyword"] > 0.5 and f["exclaim"] >= 3 and f["hype"] > 0.3
    boring = W("thank you so much for the sub welcome to the stream everyone")
    fb = S.text_features(boring, 0, 5)
    assert fb["alert"] == 1.0 and fb["hype"] < f["hype"] * 0.6


def test_snap_to_pauses_prefers_sentence_edges():
    ws = W("so we were walking down the street. and then he screamed really loud. everyone froze. it was crazy.",
           gap_after={5: 0.6, 10: 0.6, 12: 0.6})
    t0 = ws[7]["s"] + 0.1                      # mid-sentence
    t1 = ws[11]["e"] - 0.3
    s, e = S.snap_to_pauses(ws, t0, t1, tol=3.0)
    starts = [w["s"] for w in ws]
    assert s <= t0 and any(abs(s - (x - 0.25)) < 0.3 or abs(s - x) < 0.3 for x in starts)
    assert e >= t1 - 0.01
    assert S.snap_to_pauses(ws[:2], 0, 1) == (0, 1)                  # too few words: unchanged


def test_emphasis_numbers_and_shout():
    ws = W("he did 300 damage in ONE shot never again")
    em = S.mark_emphasis(ws, extra=["shot"], max_frac=0.4)
    assert sum(w["emph"] for w in S.mark_emphasis(ws, extra=["shot"])) == 1      # default cap is 20%
    flagged = {w["w"] for w in em if w["emph"]}
    assert "300" in flagged and "ONE" in flagged and "shot" in flagged


def test_hooks_and_title():
    h = S.fallback_hook("It was quiet. Then he did the impossible in the final second!", "gaming")
    assert 1 <= len(h.split()) <= 8
    assert S.fallback_hook("", "podcast", 1) in S.HOOK_POOL["podcast"]
    assert len(S.fallback_title("x " * 100)) <= 70


def test_drop_repeats():
    ws = W("the " * 12 + "end")
    assert len(S._drop_repeats(ws)) < 6


def test_transcriber_with_fake_model(monkeypatch):
    seg = lambda s, e, t, ws: types.SimpleNamespace(start=s, end=e, text=t, no_speech_prob=0.0, avg_logprob=-0.3,
                                                    compression_ratio=1.2, words=ws)
    word = lambda w, s, e: types.SimpleNamespace(word=w, start=s, end=e, probability=0.9)
    class FakeModel:
        def transcribe(self, x, **kw):
            assert kw["word_timestamps"] and kw["vad_filter"]
            segs = [seg(0.5, 1.5, " hello world", [word(" hello", 0.5, 0.9), word(" world", 1.0, 1.4)]),
                    types.SimpleNamespace(start=2, end=3, text=" junk", no_speech_prob=0.9, avg_logprob=-2.0,
                                          compression_ratio=1.0, words=[])]
            return iter(segs), types.SimpleNamespace(language="en")
    tr = S.Transcriber("base")
    tr._model = FakeModel()
    out = tr.transcribe(np.zeros(16000 * 5, np.float32), offset=100.0)
    assert [w["w"] for w in out.words] == ["hello", "world"] and abs(out.words[0]["s"] - 100.5) < 1e-6
    assert out.language == "en" and out.text == "hello world"
    long = tr.transcribe_chunks(np.zeros(16000 * 25, np.float32), chunk_s=10, overlap_s=2, log_every=False)
    assert len(long.words) >= 2


def test_transcriber_fails_soft_once(monkeypatch, capsys):
    import sys, types
    from streamclip import speech as S
    calls = {"n": 0}

    class Boom:
        def __init__(self, *a, **k):
            calls["n"] += 1
            raise OSError("403 Forbidden")

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = Boom
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    tr = S.Transcriber("base")
    x = np.zeros(16000 * 3, np.float32)
    for _ in range(4):
        t = tr.transcribe(x, offset=10.0)
        assert not t.words and not t.segments
    assert calls["n"] == 1 and tr.failed and not tr.available

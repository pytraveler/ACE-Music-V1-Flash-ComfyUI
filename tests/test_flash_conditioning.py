"""Vocal language selection and flow integration without CUDA or model files."""

from types import SimpleNamespace

import pytest

from ace_music_flash import conditioning
from ace_music_flash.backends.sampling import midpoint


def test_dit_budget_follows_the_selected_caption_but_lm_sees_the_same_plan(monkeypatch):
    from ace_music_flash import planning

    prompts = []
    long_caption = "x" * 520
    plan = "caption: dry"
    monkeypatch.setattr(planning, "plan_data", lambda value: {"caption": "dry"})

    def lm_encode(text, **kwargs):
        prompts.append(text)
        return SimpleNamespace(ids=[1])

    def dit_encode(text, **kwargs):
        return SimpleNamespace(ids=list(text))

    tokenizer = SimpleNamespace(lm=SimpleNamespace(encode=lm_encode), dit=SimpleNamespace(encode=dit_encode))
    clip = SimpleNamespace(tokenize=lambda *a, **k: {"tokenizer": tokenizer, "chat": "chat"},
                           cond_stage_model=SimpleNamespace(lm=SimpleNamespace(
                               initial_state=SimpleNamespace(num_embeddings=8192))))
    planning.check_tokens(clip, long_caption, "", 20, "", plan)
    with pytest.raises(ValueError, match="Shorten caption"):
        planning.check_tokens(clip, long_caption, "", 20, "", plan, "input")
    assert prompts[0] == prompts[1] and plan in prompts[0]


def test_language_does_not_override_an_explicit_plan_or_instrumental(monkeypatch):
    monkeypatch.setattr(conditioning, "_identifier", lambda: pytest.fail("unnecessary classifier load"))
    assert conditioning.dit_language(" ru, en ", "[Verse]\nSong") == "ru"
    assert conditioning.dit_language("en", "[Intro]\n[Solo]") == "zxx"
    assert conditioning.dit_language(None, "") == "zxx"


@pytest.mark.parametrize("language", [None, "", "unknown", "Und", "N/A", "zxx", "null", "None", "auto"])
def test_missing_language_is_inferred_from_words_without_tags(monkeypatch, language):
    seen = []

    def classify(words):
        seen.append(words)
        return "ru", 1.0

    monkeypatch.setattr(conditioning, "_identifier", lambda: SimpleNamespace(classify=classify))
    assert conditioning.dit_language(language, "[Verse 1]\nlyrics\n[Chorus]") == "ru"
    assert seen == ["lyrics"]


def test_classifier_understands_russian():
    pytest.importorskip("py3langid")
    words = "\u042d\u0442\u043e \u0431\u044b\u043b\u043e \u0441\u043d\u043e\u043c"
    assert conditioning.dit_language(None, "[Verse]\n" + words) == "ru"


class Scalar(float):
    shape = (1,)

    def new_ones(self, size):
        assert size == 1
        return 1.0


class Grid(list):
    def tolist(self):
        return list(self)


def test_midpoint_uses_two_velocity_evaluations_per_interval():
    calls, progress = [], []

    def model(state, t, *, factor):
        calls.append(t)
        return state - t * state * factor

    result = midpoint(model, Scalar(1), Grid([1, 0.5, 0.5, 0]), {"factor": 1}, progress.append)
    assert result == pytest.approx((1 - 0.5 + 0.5 ** 2 / 2) ** 2)
    assert calls == [1, 0.75, 0.5, 0.25]
    assert [step["sigma"] for step in progress] == [1, 0.5]

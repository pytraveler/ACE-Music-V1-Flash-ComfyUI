"""Reopen an exported score and bind edits to the exact file that produced them."""

import pytest

from ace_music_flash import edits, load_abc, notation, save_song, score_files


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "input"
    root.mkdir()
    monkeypatch.setattr(score_files, "input_folder", lambda: str(root))
    return root


def test_load_exported_score(folder):
    score = notation.blank(4, 117) + "\n"
    files, _ = save_song.companions("", score, None, True, False, False, False)
    (folder / "test.abc").write_bytes(files["abc"])
    (folder / "other.ABC").write_bytes(b"x")
    (folder / "song.mid").write_bytes(b"x")
    node = load_abc.LoadAbc()
    assert node.INPUT_TYPES()["required"]["abc"][0] == ["other.ABC", "test.abc"]
    assert node.RETURN_NAMES == ("score_abc",) and node.RETURN_TYPES == ("STRING",)
    assert node.VALIDATE_INPUTS("test.abc [input]") is True
    out = node.load("test.abc")
    assert out["result"] == (score,)
    assert out["ui"][edits.SCORE_UI] == [score]
    assert out["ui"]["aceflash_abc_file"] == ["test.abc"]


def test_changed_file_ignores_stale_edit_and_reset_restores_original(folder, monkeypatch):
    notes = []
    monkeypatch.setattr(load_abc, "announce", lambda node, messages: notes.extend(messages))
    path = folder / "test.abc"
    score = notation.blank(8, 117)
    path.write_bytes(score.replace("\n", "\r\n").encode("utf-8-sig"))
    node = load_abc.LoadAbc()
    before = node.IS_CHANGED(path.name)
    ui = node.load(path.name)["ui"]
    assert ui[edits.SCORE_UI] == [score]
    edited = notation.blank(8, 122)
    override = edits.attach(edited, ui[edits.WORDS_UI][0])
    assert node.load(path.name, override)["result"] == (edited.strip(),)
    assert node.load(path.name, "")["result"] == (score,)
    replacement = notation.blank(4, 135)
    path.write_bytes(replacement.encode())
    assert node.IS_CHANGED(path.name) != before
    assert node.load(path.name, override)["result"] == (replacement,)
    assert notes == [("warn", load_abc.OTHER_FILE)]
    assert node.load(path.name, edited)["result"] == (edited.strip(),)


@pytest.mark.parametrize("filename", ["", "../out.abc", r"..\out.abc", "//server/share/test.abc",
                                      "missing.abc", "song.txt", "a\x00.abc"])
def test_input_only(folder, filename):
    (folder.parent / "out.abc").write_text(notation.blank(2, 95))
    (folder / "song.txt").write_text("K:C")
    reason = load_abc.LoadAbc.VALIDATE_INPUTS(filename)
    assert isinstance(reason, str) and str(folder) not in reason
    with pytest.raises(ValueError):
        load_abc.LoadAbc().load(filename)


@pytest.mark.parametrize("content,reason", [(b"", "nonempty"), (b"\xff", "UTF-8"), (b"K:C\0", "nonempty"),
                                             (b"not a score", "K:"), (b"K:C\n" + b"x" * notation.LONGEST, "exceeds")])
def test_bad_files(folder, content, reason):
    (folder / "bad.abc").write_bytes(content)
    with pytest.raises(ValueError, match=reason):
        load_abc.LoadAbc().load("bad.abc")

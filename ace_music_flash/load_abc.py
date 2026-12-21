"""Pass an ABC file to Flash without a MIDI conversion or a trip through the piano roll."""

import logging
import re

from . import edits, notation, score_files
from .constants import CATEGORY
from .progress import announce, refuse

NO_FILE = "Choose an ABC file from ComfyUI's input folder or drop a .abc file on the node."
UNREADABLE = "Could not read the ABC file. See the ComfyUI console for details."
OTHER_FILE = "The score edit belongs to a different file. Using the selected ABC file instead."
TOO_LONG = f"The ABC score exceeds {notation.LONGEST} characters."
EXTENSIONS = (".abc",)
LOG = logging.getLogger(__name__)


def path_of(name):
    return score_files.input_path(name, score_files.input_folder, EXTENSIONS, "an ABC", NO_FILE)


def read_abc(name):
    """Bound the read before decoding. The editor supports a subset of the ABC accepted by Flash."""
    with open(path_of(name), "rb") as file:
        data = file.read(4 * notation.LONGEST + 4)
    if len(data) > 4 * notation.LONGEST + 3:
        raise ValueError(TOO_LONG)
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as error:
        raise ValueError("Save the ABC file as UTF-8 and try again.") from error
    if len(text) > notation.LONGEST:
        raise ValueError(TOO_LONG)
    if not text.strip() or "\0" in text:
        raise ValueError("Choose a nonempty ABC text file.")
    if not re.search(r"(?m)^[ \t]*K:", text):
        raise ValueError("Missing the K: key field. Choose an ABC score exported by ACE Flash.")
    return text, edits.file_mark(data)


class LoadAbc:
    CATEGORY = CATEGORY
    FUNCTION = "load"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("score_abc",)
    DESCRIPTION = (
        "Load an ABC score from Save Song or the score editor. Connect score_abc to Generate Song "
        "or Render Plan. Run once to edit notes here without changing the file."
    )

    @classmethod
    def INPUT_TYPES(cls):
        files = score_files.choices(score_files.input_folder, EXTENSIONS)
        return {
            "required": {"abc": (files, {"tooltip": NO_FILE})},
            "optional": {"score_abc": ("STRING", {"multiline": True, "default": "", "tooltip":
                "The edited score. Reset score restores the original file on the next run."})},
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, abc, **_inputs):
        try:
            return read_abc(abc)[1]
        except (OSError, ValueError):
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, abc, **_inputs):
        try:
            path_of(abc)
        except ValueError as error:
            return str(error)
        except OSError:
            LOG.exception("Cannot access the ABC file")
            return UNREADABLE
        return True

    def load(self, abc, score_abc="", unique_id=None):
        try:
            text, mark = read_abc(abc)
        except ValueError as error:
            refuse(unique_id, str(error))
        except OSError:
            LOG.exception("Cannot read the ABC file")
            refuse(unique_id, UNREADABLE)
        original = edits.read(text)
        source = original.score if original.words else text
        edit = edits.read(score_abc)
        result = source
        if edit.score:
            if edit.words in (None, mark):
                result = edit.score
            else:
                announce(unique_id, [("warn", OTHER_FILE)])
        ui = {edits.SCORE_UI: [source], edits.WORDS_UI: [mark], "aceflash_abc_file": [abc]}
        return {"ui": ui, "result": (result,)}

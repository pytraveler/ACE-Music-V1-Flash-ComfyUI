"""Shared input-folder rules for the MIDI and ABC loaders."""

import os

from . import paths

INPUT_ANNOTATION = " [input]"
OUTSIDE = "'{}' is not a file in ComfyUI's input folder: the node reads a name there, not a path"


def input_folder() -> str:
    """ComfyUI's input folder; a ValueError outside ComfyUI, where there is none."""
    folder_paths = paths._folder_paths()
    if folder_paths is None:
        raise ValueError("there is no ComfyUI input folder to read scores from")
    return folder_paths.get_input_directory()


def choices(folder, extensions) -> list:
    """The scores at the top of the input folder, in the order a person reads them."""
    try:
        root = folder()
        names = os.listdir(root)
    except (OSError, ValueError):
        return []
    return sorted((name for name in names
                   if name.lower().endswith(extensions) and os.path.isfile(os.path.join(root, name))),
                  key=str.lower)


def _plain_name(name: str) -> bool:
    """Whether a name stays below the folder it is joined to, told from the text alone.

    Asked before the name is joined or resolved: on Windows resolving a
    ``\\\\host\\share`` name already reaches out to that host, and a name that
    is a whole path, a drive or a climb out of the folder is not a file in it
    whatever is at the end.
    """
    if "\x00" in name or os.path.isabs(name) or paths.is_network_path(name) or os.path.splitdrive(name)[0]:
        return False
    if name.startswith(("/", "\\")) or (os.name == "nt" and ":" in name):
        return False
    return all(part not in ("", ".", "..") for part in name.replace("\\", "/").split("/"))


def input_path(name, folder, extensions, kind, no_file) -> str:
    """Where a chosen file is; a ValueError says why it cannot be the file read.

    Only the input folder is read: a name that is a path of its own or climbs
    out of it is refused before anything on disk is asked, and a name that
    resolves outside it -- a link leading elsewhere -- is refused after. The
    ' [input]' that ComfyUI appends to some uploaded names is taken off. No
    message names a folder of this machine: they reach the browser too.
    """
    name = str(name or "").strip()
    if name.endswith(INPUT_ANNOTATION):
        name = name[:-len(INPUT_ANNOTATION)]
    if not name:
        raise ValueError(no_file)
    if not name.lower().endswith(extensions):
        raise ValueError("'{}' is not {} file: the node reads {}".format(name, kind, ", ".join(extensions)))
    if not _plain_name(name):
        raise ValueError(OUTSIDE.format(name))
    root = os.path.realpath(folder())
    path = os.path.realpath(os.path.join(root, name))
    try:
        inside = os.path.commonpath([root, path]) == root
    except ValueError:
        inside = False
    if not inside:
        raise ValueError(OUTSIDE.format(name))
    if not os.path.isfile(path):
        raise ValueError("'{}' is not in ComfyUI's input folder".format(name))
    return path

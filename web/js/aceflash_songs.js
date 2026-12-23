import { api } from "../../scripts/api.js";
import { ask, confirmed, element, frame, installStyle } from "./aceflash_controls.js";
import { AUDIO_EDITS, describeAudioEdit, renderedSpan, spanText } from "./aceflash_editlist.js";
import * as roll from "./aceflash_roll.js";

const ROUTE = "/ace-flash/songs";
const STYLE_ID = "aceflash-songs-style";
const SVG = "http://www.w3.org/2000/svg";
const DOT = " \u00b7 ";
const WIDE = 1000;
const TWICE = 400;
const NOTE_LETTERS = 2000;

const HELD =
    "Open a song without running its generator. Double-click a row to open it at once. "
    + "Use the arrow to see its edits, or the pencil to add a note.";
const EMPTY =
    "Run Edit Track with an audio input, or generate a song with save_song enabled.";

const NO_MATCH = "No song here says that.";

const JOINED =
    "Opening a saved song switches off the audio input. Turn it back on to edit the connected song.";

const OPEN = "Open this song";
const OPEN_JOINED = "Switch 'audio' off and open";

const VOICE_ONLY = "voice only";

const VOICE_WHY = "This recording contains the separated vocals.";
const NO_BARS = "no score";
const NO_BARS_WHY = "This recording has no score. Select seconds to edit it.";

const ON_THE_NODE = "on this node now";

const FOLDED = "The edits made of this song, oldest first. The bar is the song, and the stretch "
    + "the edit changed is marked on it.";

const OPEN_IT = "Show the edits made of this song";
const SHUT_IT = "Fold the edits away";

const NOTE_NEW = "Add a note";
const NOTE_AGAIN = "Edit note";
const NOTE_ASK = "Add a note";
const NOTE_WHY =
    "Search includes these notes.";

const DROP_ONE = "Delete this edit";
const DROP_ALL = "Delete this song and all its edits";
const DROP_WHAT = "The audio, score and notes will be deleted from Saved songs. This cannot be undone.";

export async function request(action, id, fields = {}) {
    const {ok, payload} = await ask(ROUTE, {action, id, ...fields});
    if (!ok || !payload.ok) throw Error(payload.error || "Cannot access Saved songs.");
    return payload;
}

export function soundUrl(id) {
    return id ? api.apiURL("/ace-flash/sound?id=" + encodeURIComponent(id)) : "";
}

export function credit() {
    const link = element("a", "", "ACE Music");
    link.href = "https://acemusic.ai";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.style.color = "#83cfff";
    return link;
}

function when(used) {
    const at = new Date(Number(used || 0) * 1000);
    if (!Number.isFinite(at.getTime())) return "";
    const day = at.toLocaleDateString(undefined, { day: "numeric", month: "short" });
    const hour = at.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
    return day + " " + hour;
}

function born(row) {
    return Number(row.created) || Number(row.used) || 0;
}

function size(bytes) {
    const held = Number(bytes) || 0;
    if (held >= (1 << 30)) return (held / (1 << 30)).toFixed(1) + " GB";
    if (held >= (1 << 20)) return Math.round(held / (1 << 20)) + " MB";
    return Math.round(held / 1024) + " KB";
}

function words(row) {
    const lines = String(row.lyrics || "").split("\n")
        .map((line) => line.trim())
        .filter((line) => line && !(line.startsWith("[") && line.endsWith("]")));
    if (!lines.length) return "no words";
    return lines.slice(0, 3).join(" / ") + (lines.length > 3 || row.whole === false ? " ..." : "");
}

function facts(row) {
    const bits = [row.origin, roll.clock(row.seconds)];
    if (row.seed != null) bits.push("seed " + row.seed);
    if (row.size) bits.push(size(row.size));
    return bits.join(DOT);
}

function what(row) {
    if (row.service_mode) {
        const cut = row.fork_seconds;
        return "acemusic " + row.service_mode + (cut == null ? "" : " from " + cut.toFixed(2) + " s");
    }
    const marks = Array.isArray(row.edit) ? row.edit : [];
    if (!marks.length) return row.origin;
    return marks.map((mark) => {
        const at = Array.isArray(mark.at) ? mark.at : [0, 0];
        if (mark.op === "cut") return "Cut " + spanText(...at, true);
        if (AUDIO_EDITS.includes(mark.op)) return describeAudioEdit(mark.op, at, mark.db);
        return mark.op;
    }).join(", ");
}

function shape(tag, cls) {
    const drawn = document.createElementNS(SVG, tag);
    drawn.setAttribute("class", cls);
    return drawn;
}

function envelope(values) {
    const step = WIDE / values.length;
    const top = [];
    const under = [];
    for (let index = 0; index < values.length; index += 1) {
        const half = Math.max(0.5, (Number(values[index]) / 255) * 49);
        const x = (index * step).toFixed(2);
        top.push(x + " " + (50 - half).toFixed(2));
        under.push(x + " " + (50 + half).toFixed(2));
    }
    under.reverse();
    return "M " + top.join(" L ") + " L " + under.join(" L ") + " Z";
}

function band(mark, seconds) {
    const at = Array.isArray(mark.at) ? mark.at : null;
    if (!at || !seconds) return null;
    const from = Math.max(0, Math.min(WIDE, (Number(at[0]) / seconds) * WIDE));
    const to = Math.max(from, Math.min(WIDE, (Number(at[1]) / seconds) * WIDE));
    const cut = mark.op === "cut";
    const drawn = shape("rect", cut ? "aceflash-s-seam" : "aceflash-s-span");
    drawn.setAttribute("x", (cut ? Math.max(0, from - 2) : from).toFixed(2));
    drawn.setAttribute("y", "0");
    drawn.setAttribute("width", (cut ? 4 : Math.max(3, to - from)).toFixed(2));
    drawn.setAttribute("height", "100");
    return drawn;
}

function picture(row) {
    const box = shape("svg", "aceflash-s-strip");
    box.setAttribute("viewBox", "0 0 " + WIDE + " 100");
    box.setAttribute("preserveAspectRatio", "none");
    const seconds = Number(row.seconds) || 0;
    const edits = (row.edit || []).map(mark => ({op: mark.op, start: mark.at[0], end: mark.at[1]}));
    for (const mark of edits) {
        const drawn = band({op: mark.op, at: renderedSpan(mark, edits)}, seconds);
        if (drawn) box.appendChild(drawn);
    }
    const peaks = row.peaks || [];
    const body = row.body || [];
    if (!peaks.length) {
        const flat = shape("rect", "aceflash-s-flat");
        flat.setAttribute("x", "0");
        flat.setAttribute("y", "49");
        flat.setAttribute("width", String(WIDE));
        flat.setAttribute("height", "2");
        box.appendChild(flat);
        return box;
    }
    const outer = shape("path", "aceflash-s-peaksline");
    outer.setAttribute("d", envelope(peaks));
    box.appendChild(outer);
    if (body.length) {
        const inner = shape("path", "aceflash-s-bodyline");
        inner.setAttribute("d", envelope(body));
        box.appendChild(inner);
    }
    return box;
}

function badges(row, chosen) {
    const said = [];
    if (row.key === chosen) said.push([ON_THE_NODE, "aceflash-s-mark", ""]);
    if (row.voice) said.push([VOICE_ONLY, "aceflash-s-warn-mark", VOICE_WHY]);
    else if (!row.bars) said.push([NO_BARS, "aceflash-s-mark", NO_BARS_WHY]);
    return said.map(([text, cls, why]) => {
        const tag = element("span", cls, text);
        if (why) tag.title = why;
        return tag;
    });
}

function matches(row, wanted) {
    if (!wanted) return true;
    const hay = [row.key, row.style, row.lyrics, row.origin, String(row.seed ?? ""), row.note, what(row)]
        .join(" ").toLowerCase();
    return wanted.split(/\s+/).every((word) => hay.includes(word));
}

function iconButton(text, title, onClick) {
    const button = element("button", "aceflash-s-icon", text);
    button.title = title;
    button.addEventListener("click", (event) => {
        event.stopPropagation();
        onClick();
    });
    return button;
}

function families(shown) {
    const held = new Map();
    const order = [];
    for (const row of shown) {
        const id = row.root || row.key;
        let line = held.get(id);
        if (!line) {
            line = { id, head: null, kids: [], used: 0 };
            held.set(id, line);
            order.push(line);
        }
        if (row.key === id) line.head = row;
        else line.kids.push(row);
        line.used = Math.max(line.used, Number(row.used) || 0);
    }
    for (const line of order) {
        line.kids.sort((one, two) => born(one) - born(two));
        if (!line.head) line.head = line.kids.shift() || null;
    }
    order.sort((one, two) => two.used - one.used);
    return order.filter((line) => line.head);
}

export function openSongs(node, chosen, joined, onPick, onDrop, service = false) {
    installStyle(STYLE_ID, STYLE);
    const player = new Audio();
    const made = frame({size: "songs", onClose: () => { player.pause(); player.removeAttribute("src"); }});
    const panel = made.panel;
    panel.classList.add("aceflash-songs");

    panel.appendChild(element("h3", "aceflash-s-title", "Saved songs"));
    const help = element("div", "aceflash-s-note");
    panel.appendChild(help);
    if (joined) panel.appendChild(element("div", "aceflash-s-warn", JOINED));

    const find = document.createElement("input");
    find.type = "text";
    find.className = "aceflash-s-find";
    find.placeholder = "Find by caption, words, seed, note or where it came from";
    panel.appendChild(find);

    const keepRow = element("div", "aceflash-s-keep");
    const keepSaid = element("span", "aceflash-s-dim", "");
    const sweep = element("button", "", "Clear playback cache");
    sweep.title = "Remove cached previews from memory. All recordings remain in Saved songs.";
    keepRow.appendChild(keepSaid);
    const select = element("button", "", "Select");
    select.disabled = true;
    const all = element("button", "", "Select all shown");
    const remove = element("button", "aceflash-s-delete", "Delete selected");
    all.hidden = remove.hidden = true;
    keepRow.append(all, remove, select);
    keepRow.appendChild(sweep);
    panel.appendChild(keepRow);

    const listBox = element("div", "aceflash-s-list");
    panel.appendChild(listBox);

    const foot = element("div", "aceflash-s-foot");
    foot.appendChild(credit());
    const said = element("div", "aceflash-s-said", "Reading the songs...");
    const open = element("button", "aceflash-go", joined ? OPEN_JOINED : OPEN);
    const close = element("button", "", "Close");
    open.disabled = true;
    if (joined) open.title = JOINED;
    open.addEventListener("click", () => take());
    close.addEventListener("click", () => made.close());
    foot.appendChild(said);
    foot.appendChild(open);
    foot.appendChild(close);
    panel.appendChild(foot);

    let rows = [];
    let picked = chosen || "";
    let mine = joined ? "" : (chosen || "");
    let unfolded = "";
    let trouble = "";
    let keeping = {};
    let writing = "";
    let busy = false;
    let struck = { key: "", at: 0 };
    let selecting = false;
    const checked = new Set();
    const boxes = new Map();

    function toggleSelection() {
        selecting = !selecting;
        struck = { key:"", at:0 };
        checked.clear();
        draw();
    }

    function mark(row, kids, enabled) {
        const box = element("input", "aceflash-s-check");
        box.type = "checkbox";
        box.disabled = busy || !enabled;
        box.title = !enabled ? "Clear the search to select this whole song."
            : kids.length ? "Select this song and all its edits" : "Select this recording";
        box.setAttribute("aria-label", box.title + " " + (row.note || row.style) + " " + when(born(row)));
        boxes.set(row.key, {box, kids});
        box.onclick = event => event.stopPropagation();
        box.onchange = () => {
            for (const item of [row, ...kids]) {
                if (box.checked) checked.add(item.key);
                else checked.delete(item.key);
            }
            if (!box.checked) checked.delete(row.root);
            paintSelection();
        };
        return box;
    }

    function paintSelection() {
        let count = 0;
        for (const [key, {box, kids}] of boxes) {
            if (!box.disabled) count++;
            box.checked = checked.has(key);
            box.indeterminate = !box.checked && kids.some(kid => checked.has(kid.key));
        }
        select.textContent = selecting ? "Cancel" : "Select";
        select.disabled = busy || !rows.length;
        sweep.hidden = selecting;
        all.hidden = remove.hidden = !selecting;
        all.disabled = busy || !count;
        all.textContent = checked.size && checked.size === count ? "Clear selection" : "Select all shown";
        remove.disabled = busy || !checked.size;
        const bytes = rows.reduce((sum, row) => sum + (checked.has(row.key) ? row.size : 0), 0);
        remove.textContent = checked.size ? "Delete selected (" + checked.size + DOT + size(bytes) + ")" : "Delete selected";
    }

    function tell(shown) {
        const row = shown.find((one) => one.key === picked);
        said.classList.toggle("aceflash-s-failed", Boolean(trouble));
        if (trouble) {
            said.textContent = trouble;
        } else if (busy) {
            said.textContent = "Working...";
        } else if (service && row && !row.service_mode) {
            said.textContent = "Local edits and imports have no acemusic session.";
        } else if (row?.voice) {
            said.textContent = VOICE_WHY;
        } else if (shown.length !== rows.length) {
            said.textContent = shown.length + " of " + rows.length + " shown";
        } else {
            said.textContent = rows.length === 1 ? "1 song remembered"
                : rows.length + " songs remembered";
        }
    }

    function openable(row) {
        return Boolean(row) && (!service || row.service_mode) && !busy && !selecting
            && matches(row, find.value.trim().toLowerCase());
    }

    function take() {
        const row = rows.find((one) => one.key === picked);
        if (!openable(row)) return;
        made.close();
        onPick(row);
    }

    function pick(row) {
        picked = row.key;
        open.disabled = !openable(row);
        draw();
    }

    function struckTwice(row) {
        const now = Date.now();
        const again = struck.key === row.key && now - struck.at < TWICE;
        struck = { key: row.key, at: again ? 0 : now };
        if (!again) return false;
        picked = row.key;
        take();
        return true;
    }

    function noteBox(row) {
        const box = document.createElement("input");
        box.type = "text";
        box.className = "aceflash-s-notebox";
        box.value = row.note || "";
        box.maxLength = NOTE_LETTERS;
        box.placeholder = NOTE_ASK;
        let over = false;
        const end = (keepIt) => {
            if (over) return;
            over = true;
            const typed = box.value;
            setTimeout(() => {
                if (keepIt) writeNote(row, typed);
                else {
                    writing = "";
                    draw();
                }
            }, 0);
        };
        box.addEventListener("click", (event) => event.stopPropagation());
        box.addEventListener("keydown", (event) => {
            event.stopPropagation();
            if (event.key === "Enter") end(true);
            else if (event.key === "Escape") end(false);
        });
        box.addEventListener("blur", () => end(true));
        return box;
    }

    function noted(row) {
        if (writing === row.key) return noteBox(row);
        if (!row.note) return null;
        const tag = element("span", "aceflash-s-said-note", row.note);
        tag.title = NOTE_WHY;
        return tag;
    }

    function acts(row, whole, canDelete = true) {
        const box = element("span", "aceflash-s-acts");
        const playing = !player.paused && player.dataset.key === row.key;
        const listen = iconButton(playing ? "\u25a0" : "\u25b6", playing ? "Stop" : "Play", async () => {
            player.pause();
            if (!playing) {
                player.src = soundUrl(row.key);
                player.dataset.key = row.key;
                try { await player.play(); }
                catch (error) { trouble = "Playback failed. " + error.message; }
            }
            draw();
        });
        box.appendChild(listen);
        if (selecting) return box;
        const pencil = iconButton("\u270e", row.note ? NOTE_AGAIN : NOTE_NEW, () => {
            writing = row.key;
            draw();
        });
        box.appendChild(pencil);
        const bin = iconButton("\u2715", whole ? DROP_ALL : DROP_ONE, () => erase(row, whole));
        if (!canDelete) {
            bin.disabled = true;
            bin.title = "Clear the search before deleting the whole song.";
        }
        bin.classList.add("aceflash-s-bin");
        box.appendChild(bin);
        return box;
    }

    function headRow(line, shownKids, forced, matched) {
        const row = line.head;
        const box = element("div", "aceflash-s-row" + (!selecting && row.key === picked ? " aceflash-s-picked" : ""));
        const head = element("div", "aceflash-s-head");
        const complete = matched && shownKids.length === line.kids.length;
        if (selecting) {
            head.appendChild(mark(row, shownKids, complete));
        } else if (shownKids.length) {
            const turn = element("button", "aceflash-s-turn",
                forced || unfolded === line.id ? "\u25be" : "\u25b8");
            turn.title = forced || unfolded === line.id ? SHUT_IT : OPEN_IT;
            turn.addEventListener("click", (event) => {
                event.stopPropagation();
                unfolded = unfolded === line.id ? "" : line.id;
                draw();
            });
            head.appendChild(turn);
        }
        head.appendChild(element("span", "aceflash-s-when", when(born(row))));
        const word = noted(row);
        if (word) head.appendChild(word);
        for (const tag of badges(row, mine)) head.appendChild(tag);
        if (shownKids.length) {
            head.appendChild(element("span", "aceflash-s-count", shownKids.length === 1
                ? "1 edit" : shownKids.length + " edits"));
        }
        head.appendChild(acts(row, true, complete));
        box.appendChild(head);
        box.appendChild(element("div", "aceflash-s-style", row.style || "no style given"));
        const sung = element("div", "aceflash-s-words", words(row));
        sung.title = row.lyrics || "";
        box.appendChild(sung);
        box.appendChild(element("div", "aceflash-s-facts", facts(row)));
        box.addEventListener("click", () => {
            if (selecting) return boxes.get(row.key).box.click();
            if (struckTwice(row)) return;
            unfolded = line.id;
            pick(row);
        });
        return box;
    }

    function kidRow(row) {
        const box = element("div", "aceflash-s-kid" + (!selecting && row.key === picked ? " aceflash-s-picked" : ""));
        const head = element("div", "aceflash-s-head");
        if (selecting) head.appendChild(mark(row, [], true));
        head.appendChild(element("span", "aceflash-s-when", when(born(row))));
        head.appendChild(element("span", "aceflash-s-did", what(row)));
        const word = noted(row);
        if (word) head.appendChild(word);
        head.appendChild(element("span", "aceflash-s-long", roll.clock(row.seconds || 0)));
        for (const tag of badges(row, mine)) head.appendChild(tag);
        head.appendChild(acts(row, false));
        box.appendChild(head);
        box.appendChild(picture(row));
        box.addEventListener("click", () => {
            if (selecting) return boxes.get(row.key).box.click();
            if (struckTwice(row)) return;
            pick(row);
        });
        return box;
    }

    function draw() {
        listBox.replaceChildren();
        boxes.clear();
        help.textContent = selecting
            ? "Select edits individually or a whole song with all its edits. Changing the search clears the selection."
            : service ? "Choose an acemusic recording for a retake or cover." : HELD;
        find.disabled = busy;
        listBox.inert = busy;
        close.disabled = busy;
        const wanted = find.value.trim().toLowerCase();
        const shown = rows.filter((row) => matches(row, wanted));
        if (!rows.length) {
            listBox.appendChild(element("div", "aceflash-s-empty", EMPTY));
        } else if (!shown.length) {
            listBox.appendChild(element("div", "aceflash-s-empty", NO_MATCH));
        }
        open.disabled = !openable(shown.find(row => row.key === picked));
        const visible = new Set(shown);
        for (const line of families(rows)) {
            const matched = visible.has(line.head);
            const kids = matched && !selecting ? line.kids : line.kids.filter(row => visible.has(row));
            if (!matched && !kids.length) continue;
            const group = element("div", "aceflash-s-family");
            group.appendChild(headRow(line, kids, Boolean(wanted), matched));
            if (kids.length && (selecting || wanted || unfolded === line.id)) {
                const under = element("div", "aceflash-s-kids");
                under.title = FOLDED;
                for (const row of kids) under.appendChild(kidRow(row));
                group.appendChild(under);
            }
            listBox.appendChild(group);
        }
        paintKeep();
        paintSelection();
        tell(shown);
        if (writing) {
            const box = listBox.querySelector(".aceflash-s-notebox");
            if (box) {
                box.focus();
                box.select();
            }
        }
    }

    function paintKeep() {
        const used = rows.reduce((sum, row) => sum + row.size, 0);
        keepSaid.textContent = "Library " + size(used) + " of " + size(keeping.limit)
            + DOT + "Playback cache " + size(keeping.cache);
        sweep.disabled = busy || !keeping.cache;
    }

    async function writeNote(row, text) {
        writing = "";
        const was = row.note || "";
        const wanted = String(text || "").trim().slice(0, NOTE_LETTERS);
        row.note = wanted;
        draw();
        if (wanted === was) return;
        try {
            await request("note", row.key, {note: wanted});
            return;
        } catch (error) {
            row.note = was;
            trouble = "The note could not be written: " + (error?.message || error);
        }
        draw();
    }

    async function erase(row, whole) {
        const line = families(rows).find((one) => one.head.key === row.key);
        const kids = whole && line ? line.kids.length : 0;
        const asked = whole
            ? "Delete this song" + (kids ? " and the " + kids + (kids === 1 ? " edit" : " edits")
                + " made of it" : "") + "?"
            : "Delete this edit?";
        const said = (whole ? row.style || "no style given" : what(row)) + "\n\n" + DROP_WHAT;
        await eraseRows(whole ? [row, ...line.kids] : [row], asked, said);
    }

    async function eraseRows(items, title, message) {
        if (busy || !items.length) return;
        const ids = items.map(item => item.key);
        const total = size(items.reduce((sum, row) => sum + row.size, 0));
        const detail = items.length + (items.length === 1 ? " recording" : " recordings") + DOT + total;
        if (!(await confirmed(detail + "\n\n" + message, { title, ok: "Delete", danger: true }))) return;
        busy = true;
        draw();
        let failed = "";
        const before = rows;
        try {
            if (ids.includes(player.dataset.key)) player.pause();
            display(await request("delete_many", null, {ids}));
            selecting = false;
        } catch (error) {
            failed = "Delete failed: " + (error?.message || error);
            await load();
        }
        checked.clear();
        const left = new Set(rows.map(s => s.key));
        const gone = before.filter(s => !left.has(s.key)).map(s => s.key);
        busy = false;
        if (!rows.length) selecting = false;
        if (failed) trouble = failed;
        if (gone.includes(picked)) picked = "";
        if (gone.includes(mine)) mine = "";
        if (gone.length) onDrop?.(gone);
        open.disabled = !openable(rows.find((one) => one.key === picked));
        draw();
    }

    function display(updated) {
        keeping = updated;
        rows = keeping.songs.map(s => ({
            ...s, key:s.id, root:s.family, used:s.created, voice:s.vocals, style:s.caption || s.origin,
        }));
        trouble = "";
    }

    async function load() {
        try {
            display(await request("list"));
        } catch (error) {
            trouble = error.message;
        }
    }

    player.onplaying = async () => {
        try {
            keeping = await request("usage");
            if (panel.isConnected) paintKeep();
        } catch (error) {
            console.warn("[ACE Flash] Cannot refresh playback cache usage", error);
        }
    };
    player.onended = () => { if (panel.isConnected && !writing) draw(); };
    sweep.addEventListener("click", async () => {
        busy = true;
        draw();
        try { keeping = await request("clear"); }
        catch (error) { trouble = error.message; }
        busy = false;
        draw();
    });
    select.onclick = toggleSelection;
    all.onclick = () => {
        const keys = [...boxes].filter(([, entry]) => !entry.box.disabled).map(([key]) => key);
        if (checked.size === keys.length) checked.clear();
        else for (const key of keys) checked.add(key);
        paintSelection();
    };
    remove.onclick = () => eraseRows(rows.filter(row => checked.has(row.key)),
        "Delete selected recordings?", DROP_WHAT);
    find.addEventListener("input", () => {
        checked.clear();
        draw();
    });
    find.addEventListener("keydown", (event) => {
        if (event.key === "Enter") take();
    });
    made.handle.onEscape = () => {
        if (busy) return;
        if (selecting) return toggleSelection();
        if (!writing) {
            made.close();
            return;
        }
        writing = "";
        draw();
    };

    (async () => {
        await load();
        const held = rows.find((row) => row.key === picked);
        unfolded = held ? (held.root || held.key) : "";
        open.disabled = Boolean(trouble) || !openable(held);
        draw();
        listBox.querySelector(".aceflash-s-picked")?.scrollIntoView({ block: "nearest" });
        find.focus();
    })();

    return made;
}

const STYLE = `
.aceflash-panel.aceflash-songs { width: min(980px, 96vw); height: min(84vh, 820px); gap: 8px; }
.aceflash-s-title { margin: 0; font-size: 15px; font-weight: 600; }
.aceflash-s-note, .aceflash-s-facts, .aceflash-s-words, .aceflash-s-empty, .aceflash-s-said, .aceflash-s-dim {
    color: var(--descrip-text, #999); font-size: 12px; }
.aceflash-s-note { line-height: 1.45; }
.aceflash-s-warn { color: #E0A33E; font-size: 12px; line-height: 1.45; }
.aceflash-s-find { box-sizing: border-box; width: 100%; font: inherit; font-size: 13px;
    padding: 5px 8px; border-radius: 6px; color: var(--input-text, #ddd);
    background: var(--comfy-input-bg, #2b2b2b); border: 1px solid var(--border-color, #4e4e4e); }
.aceflash-s-keep { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 12px; }
.aceflash-s-check { flex: 0 0 auto; margin: 0; cursor: pointer; accent-color: #3B7DD8; }
.aceflash-s-keeplabel { display: flex; gap: 6px; align-items: center; cursor: pointer; }
.aceflash-s-keeplabel input { accent-color: #3B7DD8; margin: 0; }
.aceflash-s-keep .aceflash-s-dim { flex: 1 1 auto; min-width: 0; }
.aceflash-s-list { flex: 1 1 auto; min-height: 0; overflow: auto; display: flex;
    flex-direction: column; gap: 6px; padding-right: 4px; }
.aceflash-s-family { display: flex; flex-direction: column; gap: 3px; }
.aceflash-s-row { padding: 7px 9px; border-radius: 7px; cursor: pointer;
    border: 1px solid var(--border-color, #4e4e4e); background: var(--comfy-input-bg, #2b2b2b); }
.aceflash-s-row:hover, .aceflash-s-kid:hover { background: var(--comfy-menu-bg, #353535); }
.aceflash-s-picked { border-color: #3B7DD8; background: rgba(59, 125, 216, 0.24);
    box-shadow: inset 4px 0 0 #3B7DD8; }
.aceflash-s-picked:hover { background: rgba(59, 125, 216, 0.3); }
.aceflash-s-row:has(.aceflash-s-check:checked), .aceflash-s-kid:has(.aceflash-s-check:checked) {
    background: rgba(59, 125, 216, 0.16); border-color: #3B7DD8; }
.aceflash-s-barred { opacity: 0.6; }
.aceflash-s-kids { display: flex; flex-direction: column; gap: 3px;
    margin: 0 0 2px 22px; border-left: 1px solid var(--border-color, #4e4e4e); padding-left: 8px; }
.aceflash-s-kid { padding: 5px 8px; border-radius: 6px; cursor: pointer;
    border: 1px solid transparent; background: rgba(255, 255, 255, 0.03); }
.aceflash-s-head { display: flex; gap: 8px; align-items: center; font-size: 12px; }
.aceflash-s-when { flex: 0 0 auto; font-variant-numeric: tabular-nums;
    color: var(--descrip-text, #999); }
.aceflash-s-did { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis;
    white-space: nowrap; color: var(--input-text, #ddd); }
.aceflash-s-long { flex: 0 0 auto; font-variant-numeric: tabular-nums;
    color: var(--descrip-text, #999); }
.aceflash-s-row .aceflash-s-when { flex: 1 1 auto; }
.aceflash-s-style { margin-top: 2px; font-size: 13px; font-weight: 600; overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap; }
.aceflash-s-mark, .aceflash-s-count { flex: 0 0 auto; font-size: 11px;
    color: var(--descrip-text, #999); border: 1px solid var(--border-color, #4e4e4e);
    border-radius: 5px; padding: 0 5px; }
.aceflash-s-swap-mark { flex: 0 0 auto; font-size: 11px; color: #A9D3F0; border: 1px solid #3B7DD8;
    border-radius: 5px; padding: 0 5px; background: rgba(59, 125, 216, 0.12); cursor: help; }
.aceflash-s-warn-mark { flex: 0 0 auto; font-size: 11px; color: #E0A33E; border: 1px solid #E0A33E;
    border-radius: 5px; padding: 0 5px; }
.aceflash-s-said-note { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis;
    white-space: nowrap; font-size: 11px; color: #D8C98A; border: 1px solid #8a7a3a;
    border-radius: 5px; padding: 0 5px; background: rgba(216, 201, 138, 0.1); }
.aceflash-s-notebox { flex: 1 1 140px; min-width: 90px; font: inherit; font-size: 11px;
    padding: 1px 5px; border-radius: 5px; color: var(--input-text, #ddd);
    background: var(--comfy-input-bg, #2b2b2b); border: 1px solid #3B7DD8; }
.aceflash-s-acts { flex: 0 0 auto; display: flex; gap: 4px; opacity: 0; pointer-events: none; }
.aceflash-s-row:hover .aceflash-s-acts, .aceflash-s-kid:hover .aceflash-s-acts,
.aceflash-s-picked .aceflash-s-acts { opacity: 1; pointer-events: auto; }
.aceflash-s-turn { flex: 0 0 auto; font: inherit; font-size: 11px; line-height: 1; padding: 1px 4px;
    border-radius: 4px; cursor: pointer; color: var(--input-text, #ddd);
    background: transparent; border: 1px solid var(--border-color, #4e4e4e); }
.aceflash-s-facts { margin-top: 2px; }
.aceflash-s-words { margin-top: 3px; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2;
    -webkit-box-orient: vertical; line-height: 1.35; max-height: 2.7em; }
.aceflash-s-strip { display: block; width: 100%; height: 22px; margin-top: 4px; }
.aceflash-s-peaksline { fill: rgba(150, 175, 205, 0.45); }
.aceflash-s-bodyline { fill: rgba(190, 210, 235, 0.75); }
.aceflash-s-flat { fill: rgba(150, 175, 205, 0.35); }
.aceflash-s-span { fill: rgba(59, 125, 216, 0.38); }
.aceflash-s-seam { fill: rgba(224, 163, 62, 0.75); }
.aceflash-s-empty { padding: 14px 4px; line-height: 1.5; }
.aceflash-s-foot { display: flex; gap: 8px; align-items: center; }
.aceflash-s-said { flex: 1 1 auto; min-width: 0; }
.aceflash-s-failed { color: #E06C4E; }
.aceflash-songs button { font: inherit; font-size: 12px; padding: 4px 10px; border-radius: 6px;
    cursor: pointer; color: var(--input-text, #ddd); background: var(--comfy-input-bg, #2b2b2b);
    border: 1px solid var(--border-color, #4e4e4e); }
.aceflash-songs button:hover { background: var(--comfy-menu-bg, #353535); }
.aceflash-songs button.aceflash-go { background: #3B7DD8; border-color: #3B7DD8; color: #fff; }
.aceflash-songs button.aceflash-s-icon { font-size: 11px; line-height: 1; padding: 2px 6px;
    border-radius: 4px; background: transparent; }
.aceflash-songs button.aceflash-s-bin:hover { background: #7A2F27; border-color: #E06C4E; color: #fff; }
.aceflash-songs button.aceflash-s-delete:not(:disabled) { color: #fff; background: #923D33; border-color: #E06C4E; }
.aceflash-songs button[disabled] { opacity: 0.45; cursor: not-allowed; }
`;

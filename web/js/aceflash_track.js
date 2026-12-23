import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { buttonRow, confirmed, element, frame, installStyle, panelWidget, setWidgetValue,
    showWidget, sourceOf, widgetNamed } from "./aceflash_controls.js";
import { MODES, localEdit, takeLabel } from "./aceflash_retakes.js";
import * as list from "./aceflash_editlist.js";
import * as roll from "./aceflash_roll.js";
import { credit, openSongs, request, soundUrl } from "./aceflash_songs.js";

const NODE = "AceFlashEditTrack";
const EDITS = "edits";
const TAKES = "takes";
const SONG = "song_key";
const AUDIO_IN = "audio";
const USE_AUDIO = "use_audio";
const TRACK_UI = "ace_track";
const SUMMARY = "aceflash_track_summary";
const BUTTONS = "aceflash_track_buttons";
const STYLE_ID = "aceflash-track-style";

const EDIT_LABEL = "Edit track\u2026";
const EDIT_TOOLTIP = "Select, play and edit the recording. Render runs this node alone.";
const SONGS_LABEL = "Saved songs\u2026";
const SONGS_TOOLTIP = "Open a local song and bypass the audio input until you switch it back on.";
const RESET_LABEL = "Reset track";
const RESET_TOOLTIP = "Clear this node's edit list. The original and saved takes stay in the library.";

const SWITCH_BOX = 14;
const SWITCH_GAP = 12;
const SWITCH_REACH = 3;
const SWITCH_INSET = 22;
const SWITCH_ON = "#4A9D5B";
const SWITCH_OFF = "#2B2B2B";
const SWITCH_EDGE = "#6A6A6A";
const SWITCH_TICK = "#FFFFFF";
const SWITCH_DIM = 0.35;

const AUDIO_OFF = "'audio' off";

const SUMMARY_H = 50;
const STRIP_H = 20;
const RULER_H = 16;
const WAVE_LEAST = 90;
const WORDS_KEY = "aceflash.track.words";
const WORDS_W = 230;
const WORDS_LEAST = 120;
const LEFT_LEAST = 360;
const MIN_BAR_PX = 6;
const MIN_BEAT_PX = 8;
const BAR_NUMBER_PX = 30;
const DRAG_PX = 3;
const GRAB_PX = 5;
const RUN_UP_SECONDS = 3.0;
const STUCK_MS = 3500;
const SOUND_ROUTE = "/ace-flash/sound";
const PLAYERS_KEPT = 5;
const ZOOM_STEP = 1.25;
const SHORTEST_VIEW = 2.0;
const TIME_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300];
const LABEL_PX = 56;

const SECTION_COLORS = [
    ["pre", "#9B7FD1"], ["intro", "#8C96A3"], ["verse", "#4E98C4"], ["chorus", "#D19A3F"],
    ["hook", "#D9774B"], ["bridge", "#4FA37A"], ["outro", "#7C8FA6"], ["solo", "#C98B5B"],
    ["inter", "#5FA3A3"], ["inst", "#5FA3A3"],
];

const SKIN = {
    back: "#243035",
    wave: "#5C8FA8",
    body: "#9FD2EE",
    bar: "#35464E",
    beat: "#2C3A41",
    seam: "#5E7885",
    strip: "#1C2529",
    ruler: "#1C2529",
    rulerText: "#AFC3CC",
    rulerTick: "#3B4A51",
    pick: "rgba(59, 125, 216, 0.30)",
    pickEdge: "#7FB2F0",
    made: "rgba(240, 176, 88, 0.16)",
    madeEdge: "#F0B058",
    stale: "rgba(190, 190, 190, 0.10)",
    staleEdge: "#8B949B",
    playhead: "#F5A623",
    sung: "rgba(255, 255, 255, 0.35)",
    said: "rgba(126, 211, 148, 0.20)",
    saidEdge: "#7ED394",
};

function keptWordsWidth() {
    try {
        const kept = Number(window.localStorage.getItem(WORDS_KEY));
        return kept > 0 ? kept : WORDS_W;
    } catch (error) {
        void error;
        return WORDS_W;
    }
}

function keepWordsWidth(width) {
    try {
        window.localStorage.setItem(WORDS_KEY, String(Math.round(width)));
    } catch (error) {
        void error;
    }
}

function typing(target) {
    const tag = target && target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT"
        || Boolean(target && target.isContentEditable);
}

function hint(scored) {
    return "Drag across the wave to select. Drag either edge to adjust. "
        + (scored ? "Alt selects beats. Turn off Snap to grid for exact times. Click a section to select it. " : "")
        + "Wheel zooms, Shift + wheel scrolls, Space plays or stops. Escape clears the selection or closes the window.";
}

const SOUND_BAD = "The song could not be played: ";

const STUCK_SAID =
    "The browser has the song open but no sound is coming out of it. Press Play again, or "
    + "Render to write the file afresh.";

const SOUND_FAULTS = {
    1: "the browser gave up on the file",
    2: "the file did not come through",
    3: "the sound could not be decoded",
    4: "the browser will not play a file of this kind",
};

const SONGS_HERE = "Open a saved recording in this editor. Each song starts with its own empty edit list.";

const NOT_DRAWN = "Connect audio and press Render, or open a recording from Saved songs.";
const NO_SCORE_HERE = "No score. Select a time range to edit this recording.";

function isTrack(node) {
    return node?.type === NODE || node?.comfyClass === NODE;
}

function nodeSong(node) {
    const value = widgetNamed(node, SONG)?.value;
    return typeof value === "string" ? value.trim() : "";
}

function audioOn(node) {
    return widgetNamed(node, USE_AUDIO)?.value !== false;
}

function audioJoined(node) {
    return audioOn(node) && Boolean(sourceOf(node, AUDIO_IN));
}

function vueNodes() {
    try {
        return Boolean(app.extensionManager?.setting?.get?.("Comfy.VueNodes.Enabled"));
    } catch (error) {
        return false;
    }
}

function switchAt(node, ctx) {
    const index = (node.inputs || []).findIndex((input) => input.name === AUDIO_IN);
    if (index < 0 || typeof node.getConnectionPos !== "function") return null;
    const spot = new Float32Array(2);
    node.getConnectionPos(true, index, spot);
    if (ctx) {
        const input = node.inputs[index];
        ctx.save();
        ctx.font = (window.LiteGraph?.NODE_TEXT_SIZE ?? 14) + "px Arial";
        node.__aceflashSwitchLabel = ctx.measureText(
            String(input.label || input.localized_name || input.name || "")).width;
        ctx.restore();
    }
    const wide = node.__aceflashSwitchLabel ?? 40;
    return {
        x: Math.min(spot[0] - node.pos[0] + 10 + wide + SWITCH_GAP + SWITCH_BOX / 2,
                    node.size[0] - SWITCH_INSET),
        y: spot[1] - node.pos[1],
        joined: node.inputs[index].link !== null && node.inputs[index].link !== undefined,
    };
}

function drawSwitch(node, ctx) {
    const at = switchAt(node, ctx);
    if (!at) return;
    const on = audioOn(node);
    const x = at.x - SWITCH_BOX / 2;
    const y = at.y - SWITCH_BOX / 2;
    const r = 3;
    ctx.save();
    ctx.globalAlpha = at.joined ? 1.0 : SWITCH_DIM;
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + SWITCH_BOX, y, x + SWITCH_BOX, y + SWITCH_BOX, r);
    ctx.arcTo(x + SWITCH_BOX, y + SWITCH_BOX, x, y + SWITCH_BOX, r);
    ctx.arcTo(x, y + SWITCH_BOX, x, y, r);
    ctx.arcTo(x, y, x + SWITCH_BOX, y, r);
    ctx.closePath();
    ctx.fillStyle = on ? SWITCH_ON : SWITCH_OFF;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = SWITCH_EDGE;
    ctx.stroke();
    if (on) {
        ctx.strokeStyle = SWITCH_TICK;
        ctx.lineWidth = 2;
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(x + SWITCH_BOX * 0.24, y + SWITCH_BOX * 0.52);
        ctx.lineTo(x + SWITCH_BOX * 0.43, y + SWITCH_BOX * 0.72);
        ctx.lineTo(x + SWITCH_BOX * 0.78, y + SWITCH_BOX * 0.28);
        ctx.stroke();
    }
    ctx.restore();
}

function onSwitch(node, pos) {
    const at = switchAt(node, null);
    if (!at || !pos) return false;
    const reach = SWITCH_BOX / 2 + SWITCH_REACH;
    return Math.abs(pos[0] - at.x) <= reach && Math.abs(pos[1] - at.y) <= reach;
}

function toggleAudio(node) {
    setWidgetValue(node, USE_AUDIO, !audioOn(node));
    paintSummary(node);
    node.__aceflashTrackWindow?.refresh();
}

function chooseSong(node) {
    openSongs(node, nodeSong(node), audioJoined(node), async (row) => {
        if (row.key === nodeSong(node)) {
            setWidgetValue(node, USE_AUDIO, false);
            if (!node.__aceflashTrackDrawn) openPicked(node);
            paintSummary(node);
            return;
        }
        const { edits } = nodeList(node);
        if (edits.length && !(await confirmed("This node has " + edits.length
            + (edits.length === 1 ? " edit" : " edits")
            + " of the song it is on now. Opening another song throws them away.",
            { title: "Open another song?", ok: "Open it", cancel: "Stay on this one",
              danger: true }))) return;
        setWidgetValue(node, USE_AUDIO, false);
        setWidgetValue(node, "align_lyrics", false);
        setWidgetValue(node, SONG, row.key);
        node.__aceflashSongSaid = (row.style || "no style given") + " \u00b7 "
            + roll.clock(row.seconds || 0);
        writeList(node, []);
        node.__aceflashTrackDrawn = null;
        paintSummary(node);
        node.__aceflashTrackWindow?.arrived();
        openPicked(node);
    }, (gone) => {
        if (!gone.includes(nodeSong(node))) {
            const plan = nodeList(node);
            if (gone.includes(plan.take)) writeList(node, plan.edits);
            const drawn = node.__aceflashTrackDrawn;
            if (gone.includes(drawn?.take?.id)) {
                forgetTake(node);
            } else if (drawn?.takes?.some(t => gone.includes(t.id))) {
                drawn.takes = drawn.takes.filter(t => !gone.includes(t.id));
                if (gone.includes(drawn.best)) drawn.best = null;
                node.__aceflashTrackWindow?.paintTakes();
            }
            return;
        }
        setWidgetValue(node, SONG, "");
        node.__aceflashSongSaid = "";
        writeList(node, []);
        node.__aceflashTrackDrawn = null;
        paintSummary(node);
        node.__aceflashTrackWindow?.arrived();
    });
}

function runAlone(node) {
    return app.queuePrompt(0, 1, { queueNodeIds: [String(node.id)] });
}

function drawAlone(node) {
    node.__aceflashTrackDrawing = true;
    paintSummary(node);
    const done = () => {
        api.removeEventListener("execution_error", done);
        api.removeEventListener("execution_interrupted", done);
        api.removeEventListener("execution_success", done);
        node.__aceflashTrackDrawing = false;
        paintSummary(node);
    };
    api.addEventListener("execution_error", done);
    api.addEventListener("execution_interrupted", done);
    api.addEventListener("execution_success", done);
    runAlone(node).catch((error) => {
        console.warn("[ACE Flash] this song could not be opened:", error);
        done();
    });
}

function openPicked(node) {
    if (!nodeSong(node) || audioJoined(node) || node.__aceflashTrackDrawing) return;
    const plan = nodeList(node);
    if (plan.edits.length) {
        loadTrack(node, nodeSong(node), plan.take || nodeSong(node));
        return;
    }
    const shown = node.__aceflashTrackWindow;
    if (shown) {
        shown.render();
        return;
    }
    drawAlone(node);
}

function sameEdits(left, right) {
    return left.length === right.length && left.every((entry, i) =>
        Object.keys(entry).length === Object.keys(right[i]).length &&
        Object.keys(entry).every(k => right[i][k] === entry[k]));
}

function nodeText(node) {
    const value = widgetNamed(node, EDITS)?.value;
    return typeof value === "string" ? value : "";
}

function nodeList(node) {
    return list.readEdits(nodeText(node));
}

function writeList(node, edits) {
    setWidgetValue(node, EDITS, edits.length ? list.writeEdits(edits, listSong(node)) : "");
}

function listSong(node) {
    const drawn = node.__aceflashTrackDrawn?.was;
    return typeof drawn === "string" && drawn ? drawn : nodeList(node).song || "";
}

function sectionColor(name) {
    const lower = String(name || "").toLowerCase();
    const found = SECTION_COLORS.find(([word]) => lower.includes(word));
    return found ? found[1] : "#9A9A9A";
}

async function loadTrack(node, source, output, takes = []) {
    const token = {};
    node.__aceflashLoading = token;
    try {
        const { song } = await request("open", source);
        const take = source !== output ? (await request("open", output)).song : null;
        if (node.__aceflashLoading !== token || nodeSong(node) !== source) return;
        for (const record of [song,take].filter(Boolean)) {
            record.grid = list.gridFor(record);
            record.pickupGrid = list.gridFor(record,true);
        }
        const pending = nodeList(node);
        const first = pending.edits[0];
        if (take && pending.song === source && first?.op === "words" && first.start == null) {
            const {start, end} = take.operations[0] || {};
            const resolved = [{...first, start, end}, ...pending.edits.slice(1)];
            if (sameEdits(resolved, take.operations)) writeList(node, resolved);
        }
        node.__aceflashTrackDrawn = {
            was: source, song, take, best:output, takes, seconds: (take || song).seconds, grid:list.gridFor(take || song),
        };
        node.__aceflashTrackWindow?.arrived();
    } catch (error) {
        if (node.__aceflashLoading !== token) return;
        node.__aceflashSongSaid = error.message;
        node.__aceflashTrackWindow?.setStatus(error.message, true);
    } finally {
        if (node.__aceflashLoading === token) {
            node.__aceflashLoading = null;
            paintSummary(node);
            node.__aceflashTrackWindow?.paintButtons();
        }
    }
}

function growNode(node) {
    try {
        const wanted = node.computeSize?.()?.[1];
        if (wanted && node.size && node.size[1] < wanted) node.setSize?.([node.size[0], wanted]);
    } catch (error) {
        console.warn("[ACE Flash] the track summary could not resize its node:", error);
    }
}

function paintSummary(node) {
    const holder = node.__aceflashTrackSummary;
    if (!holder) return;
    holder.replaceChildren();
    const drawn = node.__aceflashTrackDrawn;
    const { edits, error } = nodeList(node);
    const line = (className, text) => holder.appendChild(element("div", className, text));
    if (error) {
        line("aceflash-t-warn", error);
    } else if (!edits.length) {
        line("aceflash-t-dim", "No edits. The audio passes through unchanged.");
    } else {
        const last = list.describeEdit(edits[edits.length - 1], edits.length - 1);
        line("", edits.length + (edits.length === 1 ? " edit, " : " edits, last: ")
            + last.slice(last.indexOf(". ") + 2));
    }
    const chosen = nodeSong(node);
    const off = !audioOn(node) && Boolean(sourceOf(node, AUDIO_IN)) ? ", " + AUDIO_OFF : "";
    if (drawn) {
        const bars = list.barCount(drawn.grid);
        line("aceflash-t-dim", roll.clock(drawn.seconds) + " long"
            + (bars ? ", " + bars + " bars" : ", no score")
            + off);
    } else if (chosen) {
        line("aceflash-t-dim", "Saved song: " + (node.__aceflashSongSaid || chosen.slice(0, 8))
            + (node.__aceflashTrackDrawing ? ". Opening it now\u2026" : ". Press Render to open it.")
            + (off ? " (" + AUDIO_OFF + ")" : ""));
    } else if (off) {
        line("aceflash-t-dim", AUDIO_OFF + ": press 'Saved songs...' and pick one to edit.");
    } else {
        line("aceflash-t-dim", "Open a saved song or connect audio and press Render.");
    }
    node.setDirtyCanvas?.(true, true);
}

function forgetTake(node) {
    const {was, song} = node.__aceflashTrackDrawn;
    node.__aceflashTrackDrawn = {was, song, grid: song.grid, seconds: song.seconds};
    node.__aceflashTrackWindow?.arrived();
    paintSummary(node);
}

async function resetTrack(node) {
    const { edits } = nodeList(node);
    if (edits.length && !(await confirmed("The original recording and rendered takes stay in Saved songs.",
        { title: "Throw away " + edits.length + (edits.length === 1 ? " edit" : " edits")
                 + " on this node?", ok: "Throw them away", danger: true }))) return;
    writeList(node, []);
    if (node.__aceflashTrackDrawn?.take) return forgetTake(node);
    paintSummary(node);
    node.__aceflashTrackWindow?.refresh();
}

function openTrack(node) {
    if (node.__aceflashTrackWindow) return;
    node.__aceflashTrackWindow = new TrackWindow(node);
    if (!node.__aceflashTrackDrawn && !audioJoined(node) && nodeSong(node)) openPicked(node);
}

class TrackWindow {
    constructor(node) {
        this.node = node;
        this.payload = node.__aceflashTrackDrawn || null;
        this.selection = null;
        this.playhead = 0;
        this.drag = null;
        this.view = null;
        this.working = false;
        this.queueingWorkflow = false;
        this.ownRun = false;
        this.isClosed = false;
        this.width = 0;
        this.height = 0;
        this.ratio = 1;
        this.sound = null;
        this.player = null;
        this.players = new Map();
        this.timer = null;
        this.asked = 0;
        this.stuck = false;
        this.until = null;
        this.loop = null;
        this.trailing = false;
        this.soundSaid = false;
        this.hover = null;
        this.promptId = null;
        this.others = new Set();
        this.progress = 0;
        this.said = "";
        installStyle(STYLE_ID, STYLE);
        this.build();
        this.onRunEnd = (event) => this.finished(event);
        api.addEventListener("execution_error", this.onRunEnd);
        api.addEventListener("execution_interrupted", this.onRunEnd);
        api.addEventListener("execution_success", this.onRunEnd);
        this.onProgress = (event) => this.progressed(event);
        this.onProgressText = (event) => this.progressSaid(event);
        api.addEventListener("progress_state", this.onProgress);
        api.addEventListener("progress_text", this.onProgressText);
        this.arrived();
    }

    build() {
        const { panel, close, handle } = frame({ sticky: true, size: "track", onClose: () => this.closed() });
        panel.classList.add("aceflash-track");
        this.panel = panel;
        this.close = close;
        panel.appendChild(element("h3", "", "Track \u2014 "
            + (this.node.title || "ACE Flash Edit Track")));
        panel.appendChild(element("p", "aceflash-t-sub",
            "Render runs this node alone. Choose As it was to compare. "
            + "Apply & Run sends the chosen take through the whole workflow."));

        const top = element("div", "aceflash-t-bar");
        this.playButton = element("button", "", "Play");
        this.playButton.title = "Play the song from the start of the selection (Space).";
        this.playButton.addEventListener("click", () => this.togglePlay());
        top.appendChild(this.playButton);
        this.playPickButton = element("button", "", "Play selected");
        this.playPickButton.title = "Play the selected stretch and stop at the end of it.";
        this.playPickButton.addEventListener("click", () => this.playPick());
        top.appendChild(this.playPickButton);
        this.loopButton = element("button", "", "Loop selected");
        this.loopButton.title = "Repeat the selected stretch. Click again to stop.";
        this.loopButton.setAttribute("aria-pressed", "false");
        this.loopButton.addEventListener("click", () => this.loopPick());
        top.appendChild(this.loopButton);
        this.seamButtons = ["Loop start", "Loop end"].map((text, edge) => {
            const button = element("button", "", text);
            button.title = "Repeat 8 seconds around the " + (edge ? "end" : "start")
                + " of the last rendered edit. Switch takes to compare. Click again to stop.";
            button.setAttribute("aria-pressed", "false");
            button.onclick = () => this.loopSeam(edge);
            top.appendChild(button);
            return button;
        });
        this.exportButton = element("button", "", "Export selected");
        this.exportButton.title = "Download the selected part of the track as a WAV.";
        this.exportButton.addEventListener("click", () => this.exportPick());
        top.appendChild(this.exportButton);
        this.timeLabel = element("span", "aceflash-t-facts", "0:00 / 0:00");
        top.appendChild(this.timeLabel);
        this.fitButton = element("button", "", "Fit");
        this.fitButton.title = "Show the whole song again.";
        this.fitButton.addEventListener("click", () => {
            this.view = null;
            this.draw();
            this.paintButtons();
        });
        top.appendChild(this.fitButton);
        this.songsButton = element("button", "", SONGS_LABEL);
        this.songsButton.title = SONGS_HERE;
        this.songsButton.addEventListener("click", () => chooseSong(this.node));
        top.appendChild(this.songsButton);
        top.appendChild(element("span", "aceflash-t-grow"));
        this.placeLabel = element("span", "aceflash-t-facts", "");
        top.appendChild(this.placeLabel);
        this.renderButton = element("button", "aceflash-t-go", "Render");
        this.renderButton.title = "Run this node alone, with the edits listed below. The song it "
            + "hands on and the track drawn here both come from that run.";
        this.renderButton.addEventListener("click", () => this.render());
        top.appendChild(this.renderButton);
        panel.appendChild(top);

        this.progressBox = element("div", "aceflash-t-run");
        const trough = element("div", "aceflash-t-progress");
        this.fill = element("div", "aceflash-t-fill");
        trough.appendChild(this.fill);
        this.progressBox.appendChild(trough);
        this.progressLabel = element("span", "aceflash-t-facts", "");
        this.progressBox.appendChild(this.progressLabel);
        this.cancelButton = element("button", "aceflash-t-small", "Cancel");
        this.cancelButton.title = "Stop this render. Saved recordings stay in the library.";
        this.cancelButton.addEventListener("click", () => this.cancel());
        this.progressBox.appendChild(this.cancelButton);
        this.progressBox.hidden = true;
        panel.appendChild(this.progressBox);

        const body = element("div", "aceflash-t-body");
        const left = element("div", "aceflash-t-left");
        this.box = element("div", "aceflash-t-canvas");
        this.canvas = document.createElement("canvas");
        this.box.appendChild(this.canvas);
        this.empty = element("div", "aceflash-t-empty");
        this.box.appendChild(this.empty);
        left.appendChild(this.box);

        this.slider = element("input", "aceflash-t-slide");
        this.slider.type = "range";
        this.slider.min = "0";
        this.slider.max = "1000";
        this.slider.value = "0";
        this.slider.title = "Slide along the song.";
        this.slider.addEventListener("input", () => this.slid());
        left.appendChild(this.slider);

        const chosen = element("div", "aceflash-t-bar aceflash-t-picks");
        this.pickLabel = element("span", "aceflash-t-pick", "Nothing selected");
        chosen.appendChild(this.pickLabel);
        this.clearButton = element("button", "aceflash-t-small", "Clear");
        this.clearButton.title = "Forget the selection (Escape).";
        this.clearButton.addEventListener("click", () => this.clearPick());
        chosen.appendChild(this.clearButton);
        const snapLabel = element("label", "aceflash-t-knob");
        this.snap = element("input");
        this.snap.type = "checkbox";
        this.snap.checked = true;
        this.snap.addEventListener("change", () => this.paintButtons());
        snapLabel.append(this.snap, document.createTextNode("Snap to grid"));
        this.snapLabel = snapLabel;
        chosen.appendChild(snapLabel);
        this.pickup = this.choice(chosen, "Include pickup");
        this.snapWords = this.choice(chosen, "Snap to lyrics");
        this.snapWords.onchange = () => { if (this.snapWords.checked) this.snap.checked = false; };
        this.snap.onchange = () => { if (this.snap.checked) this.snapWords.checked = false; };
        this.pickup.onchange = () => { this.paintButtons(); this.draw(); };
        chosen.appendChild(element("span", "aceflash-t-grow"));
        this.cutButton = element("button", "", "Cut");
        this.cutButton.title = "Remove the selection from the recording.";
        this.cutButton.addEventListener("click", () => this.addAudioEdit("cut"));
        chosen.appendChild(this.cutButton);
        this.audioButton = element("button", "", "Audio\u2026");
        this.audioButton.setAttribute("aria-expanded", "false");
        this.audioButton.addEventListener("click", () => this.showAudioTools(this.audioTools.hidden));
        chosen.appendChild(this.audioButton);
        this.undoButton = element("button", "", "Undo last edit");
        this.undoButton.title = "Remove the last edit. Saved recordings stay in the library.";
        this.undoButton.addEventListener("click", () => this.undo());
        chosen.appendChild(this.undoButton);
        left.appendChild(chosen);
        left.appendChild(this.buildAudioTools());
        const tools = element("div", "aceflash-t-bar aceflash-t-actions");
        this.actions = new Map();
        for (const [op, name, hint] of MODES) {
            const button = element("button", "", name);
            button.onclick = () => op === "words" ? this.openWords() : localEdit(this, op);
            this.actions.set(op, {button, hint});
            tools.append(button);
        }
        const number = (name, value, min, max) => {
            const label = element("label", "aceflash-t-knob", name);
            const input = element("input");
            Object.assign(input, {type:"number", required:true, min, max, value});
            label.append(input);
            tools.append(label);
            return input;
        };
        this.seed = number("Seed", nodeList(this.node).edits[0]?.seed ?? 7, 0, Number.MAX_SAFE_INTEGER);
        this.seed.onchange = () => {
            const {edits} = nodeList(this.node);
            if (!this.seed.checkValidity() || edits[0]?.seed == null) return;
            edits[0].seed = this.seed.valueAsNumber;
            this.change(edits);
        };
        this.takes = number("Takes", widgetNamed(this.node, TAKES)?.value || 1, 1, 4);
        this.takes.onchange = () => {
            if (this.takes.checkValidity()) setWidgetValue(this.node, TAKES, this.takes.valueAsNumber);
        };
        this.lowerRender = this.renderButton.cloneNode(true);
        this.lowerRender.onclick = () => this.render();
        tools.append(element("span", "aceflash-t-grow"), this.lowerRender);
        left.appendChild(tools);
        this.takesRow = element("div", "aceflash-t-takes");
        left.appendChild(this.takesRow);
        body.appendChild(left);
        this.split = element("div", "aceflash-t-split");
        this.split.title = "Drag to give the words more room or less. A double click puts it back.";
        this.split.addEventListener("pointerdown", (event) => this.splitDown(event));
        this.split.addEventListener("dblclick", () => this.wordsWidth(WORDS_W, true));
        body.appendChild(this.split);
        this.words = element("div", "aceflash-t-words");
        body.appendChild(this.words);
        panel.appendChild(body);
        this.wordsWidth(keptWordsWidth(), false);

        this.status = element("div", "aceflash-t-status");
        panel.appendChild(this.status);
        this.listBox = element("div", "aceflash-t-list");
        panel.appendChild(this.listBox);
        this.hint = element("p", "aceflash-t-hint");
        panel.appendChild(this.hint);

        const foot = element("div", "aceflash-t-foot");
        foot.appendChild(credit());
        foot.appendChild(element("span", "aceflash-t-grow"));
        this.applyButton = element("button", "aceflash-t-go", "Apply & Run");
        this.applyButton.title = "Run the whole workflow once, including Save Audio and all other active outputs.";
        this.applyButton.addEventListener("click", () => this.applyAndRun());
        foot.appendChild(this.applyButton);
        const done = element("button", "", "Close");
        done.title = "Close the editor without running the workflow.";
        done.addEventListener("click", () => this.close());
        foot.appendChild(done);
        panel.appendChild(foot);

        this.canvas.addEventListener("pointerdown", (event) => this.pointerDown(event));
        this.canvas.addEventListener("pointermove", (event) => this.pointerMove(event));
        this.canvas.addEventListener("pointerup", (event) => this.pointerUp(event));
        this.canvas.addEventListener("pointercancel", () => {
            this.drag = null;
        });
        this.canvas.addEventListener("pointerleave", () => {
            this.hover = null;
            this.placeLabel.textContent = "";
            this.markWords();
        });
        this.canvas.addEventListener("wheel", (event) => this.wheeled(event), { passive: false });
        panel.addEventListener("keydown", (event) => {
            if (event.key !== " " && event.code !== "Space") return;
            if (typing(event.target) || event.target === this.loopButton || this.seamButtons.includes(event.target)
                || event.target === this.exportButton) return;
            event.preventDefault();
            this.togglePlay();
        });
        handle.onEscape = () => {
            if (this.draft) return this.cancelWords();
            if (!this.audioTools.hidden) {
                this.showAudioTools(false);
                return;
            }
            if (this.sound) {
                this.stopSound();
                return;
            }
            if (this.soundSaid) {
                this.hushSound();
                return;
            }
            if (this.selection) {
                this.clearPick();
                return;
            }
            this.close();
        };
        panel.tabIndex = -1;
        this.observer = new ResizeObserver(() => this.resize());
        this.observer.observe(this.box);
        setTimeout(() => this.resize(), 0);
    }

    buildAudioTools() {
        this.audioTools = element("form", "aceflash-t-bar");
        this.audioTools.hidden = true;
        const label = element("label", "aceflash-t-knob", "Gain (dB)");
        this.gainInput = element("input", "aceflash-t-level");
        this.gainInput.type = "number";
        [this.gainInput.min, this.gainInput.max] = list.GAIN_DB.map(String);
        this.gainInput.step = "0.1";
        this.gainInput.value = "-3";
        this.gainInput.required = true;
        label.appendChild(this.gainInput);
        const gain = element("button", "", "Add gain");
        gain.type = "submit";
        this.audioTools.addEventListener("submit", (event) => {
            event.preventDefault();
            this.addAudioEdit("gain", this.gainInput.valueAsNumber);
        });
        const mute = element("button", "", "Add mute");
        mute.type = "button";
        mute.addEventListener("click", () => this.addAudioEdit("mute"));
        this.audioTools.append(label, gain, mute);
        for (const [op, name, title] of [
            ["fade_in", "Fade in", "Bring the selection up from silence."],
            ["fade_out", "Fade out", "Bring the selection down to silence."],
            ["normalize_peak", "Normalize peak",
                "Set the highest sample in the selection to " + list.NORMALIZE_PEAK_DB + " dBFS."],
        ]) {
            const button = element("button", "", name);
            button.type = "button";
            button.title = title;
            button.addEventListener("click", () => this.addAudioEdit(op));
            this.audioTools.appendChild(button);
        }
        return this.audioTools;
    }

    showAudioTools(open) {
        this.audioTools.hidden = !open;
        this.audioButton.setAttribute("aria-expanded", String(open));
        if (open) this.gainInput.focus();
    }

    wordsWidth(width, keep) {
        const room = this.words.parentElement?.getBoundingClientRect().width || 0;
        const most = room > 0 ? Math.max(WORDS_LEAST, room - LEFT_LEAST) : Infinity;
        const fitted = Math.round(Math.max(WORDS_LEAST, Math.min(most, width)));
        this.words.style.flexBasis = fitted + "px";
        if (keep) keepWordsWidth(fitted);
    }

    splitDown(event) {
        if (event.button !== 0) return;
        event.preventDefault();
        const grip = this.split;
        const start = event.clientX;
        const from = this.words.getBoundingClientRect().width;
        try {
            grip.setPointerCapture(event.pointerId);
        } catch (error) {
            void error;
        }
        grip.classList.add("aceflash-t-splitting");
        const move = (moved) => this.wordsWidth(from - (moved.clientX - start), false);
        const end = () => {
            grip.removeEventListener("pointermove", move);
            grip.removeEventListener("pointerup", end);
            grip.removeEventListener("pointercancel", end);
            grip.removeEventListener("lostpointercapture", end);
            grip.classList.remove("aceflash-t-splitting");
            this.wordsWidth(this.words.getBoundingClientRect().width, true);
        };
        grip.addEventListener("pointermove", move);
        grip.addEventListener("pointerup", end);
        grip.addEventListener("pointercancel", end);
        grip.addEventListener("lostpointercapture", end);
    }

    closed() {
        this.isClosed = true;
        this.dropSound();
        this.observer?.disconnect();
        api.removeEventListener("execution_error", this.onRunEnd);
        api.removeEventListener("execution_interrupted", this.onRunEnd);
        api.removeEventListener("execution_success", this.onRunEnd);
        api.removeEventListener("progress_state", this.onProgress);
        api.removeEventListener("progress_text", this.onProgressText);
        if (this.node.__aceflashTrackWindow === this) this.node.__aceflashTrackWindow = null;
    }

    setStatus(text, bad = false) {
        this.soundSaid = false;
        this.status.textContent = text || "";
        this.status.classList.toggle("aceflash-t-bad", Boolean(bad));
    }

    saySound(text, bad = false) {
        this.setStatus(text, bad);
        this.soundSaid = Boolean(text);
    }

    hushSound() {
        if (!this.soundSaid) return;
        this.setStatus("");
    }

    choice(row, text) {
        const label = element("label", "aceflash-t-knob");
        const box = element("input");
        box.type = "checkbox";
        label.append(box, document.createTextNode(text));
        row.appendChild(label);
        return box;
    }

    arrived() {
        this.dropSound();
        this.payload = this.node.__aceflashTrackDrawn;
        this.setStatus(this.payload && !this.payload.grid ? NO_SCORE_HERE : "");
        this.showTake(Boolean(this.payload?.take));
    }

    showTake(edited, compare = false) {
        const next = edited ? this.payload.take : this.payload?.song;
        const sameTimeline = compare && this.current.seconds === next.seconds
            && (this.edited === edited || !this.payload.take.operations.some(
                item => item.op === "cut" || list.STRUCTURAL.includes(item.op)));
        const playing = compare && this.sound;
        const at = playing ? (playing.__aceflashWanted ?? playing.currentTime) : this.playhead;
        const { loop, until, trailing } = this;
        this.takeRequest = null;
        this.stopSound();
        this.draft = null;
        this.edited = edited;
        this.current = next;
        this.playhead = compare && at < this.total() ? at : 0;
        if (!sameTimeline) this.selection = this.view = null;
        this.drag = this.hover = null;
        this.over = null;
        this.words.hidden = this.split.hidden = !this.current?.lyrics && !this.current?.words.length;
        this.hint.textContent = hint(this.hasScore());
        this.showAudioTools(false);
        this.snapLabel.hidden = !this.hasScore();
        this.pickup.parentElement.hidden = !this.hasScore();
        this.snapWords.parentElement.hidden = !this.current?.words.length;
        this.paintWords();
        this.refresh();
        if (playing) {
            const seam = loop?.edge != null ? this.seam(loop.edge) : null;
            if (seam) {
                this.playSong(seam.anchor + (at - loop.anchor), null, seam);
            } else {
                this.playSong(this.playhead, sameTimeline ? until : null, sameTimeline ? loop : null);
            }
            this.trailing = trailing;
        }
    }

    grid() {
        if (!this.current) return null;
        return this.pickup.checked ? this.current.pickupGrid : this.current.grid;
    }

    wave() {
        return this.current || {};
    }

    total() {
        return this.current?.seconds || 0;
    }

    songEntry() {
        return this.current?.id;
    }

    hasScore() {
        return Boolean(this.current?.bars.length);
    }

    openWords() {
        if (this.draft) return this.wordArea.focus();
        const lines = list.lyricLines(this.current.lyrics, this.current.words);
        const first = lines.findIndex(row => row.cues.some(c =>
            this.selection && c.from < this.selection.to && c.to > this.selection.from));
        if (first >= 0) return this.pickLine(first);
        this.words.querySelector(".aceflash-t-word[role=button]")?.focus();
        this.setStatus("Click a lyric line on the right. Shift-click to extend the phrase.");
    }

    pickLine(index, extend = false) {
        const button = this.actions.get("words").button;
        if (button.disabled) return this.setStatus(button.title, true);
        const lines = this.current.lyrics.replace(/\r\n?/g, "\n").split("\n");
        const old = extend && this.draft;
        const first = old ? Math.min(index, old.first) : index;
        const stop = old ? Math.max(index + 1, old.stop) : index + 1;
        const selected = lines.slice(first, stop);
        if (selected.some(line => line.trim().startsWith("[") || !line.trim())) {
            return this.setStatus("Select neighbouring lines in one section.", true);
        }
        if (old) selected.splice(old.first - first, old.stop - old.first, ...this.wordArea.value.split("\n"));
        this.over = null;
        this.draw();
        this.draft = {lines, first, stop, text:selected.join("\n")};
        this.showAudioTools(false);
        this.paintWords();
        this.paintButtons();
        this.wordArea.focus();
        this.wordArea.setSelectionRange(this.wordArea.value.length, this.wordArea.value.length);
    }

    cancelWords() {
        this.draft = null;
        this.paintWords();
        this.paintButtons();
        this.setStatus("");
    }

    wordBox() {
        const box = element("div", "aceflash-t-wordbox");
        const area = this.wordArea = element("textarea");
        area.setAttribute("aria-label", "New words");
        area.value = this.draft.text;
        area.rows = Math.max(2, this.draft.stop - this.draft.first + 1);
        area.onkeydown = event => {
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                this.addWords();
            }
        };
        const actions = element("div", "aceflash-t-bar");
        const add = element("button", "aceflash-t-go", "Add edit");
        add.onclick = () => this.addWords();
        const cancel = element("button", "", "Cancel");
        cancel.onclick = () => this.cancelWords();
        actions.append(add, cancel);
        this.wordTiming = element("div", "aceflash-t-dim");
        box.append(area, actions, this.wordTiming);
        const draft = this.draft;
        if (this.payload.song.can_reuse && draft.stop === draft.first + 1) {
            const row = element("div", "aceflash-t-bar");
            const reuse = this.choice(row, "Reuse first word from this recording");
            reuse.checked = draft.reuse ?? true;
            row.title = "Try the original vocal before Flash. May download Mel-Band RoFormer, Qwen3-ASR and the aligner. Set Takes to 2 to compare.";
            const words = text => text.toLowerCase().split(/\s+/).map(w => w.replace(/[^\p{L}\p{N}']/gu, "")).filter(Boolean);
            const before = words(draft.lines[draft.first]);
            const update = () => {
                const after = words(area.value);
                row.hidden = before.length < 2 || after.length !== before.length + 1
                    || !before.every((w, i) => after[i + 1] === w);
                draft.reuse = row.hidden ? undefined : reuse.checked;
            };
            reuse.onchange = update;
            area.addEventListener("input", update);
            update();
            box.append(row);
        }
        return box;
    }

    addWords() {
        const {lines, first, stop} = this.draft;
        const replacement = this.wordArea.value.trim().split("\n");
        if (replacement.length !== stop - first || replacement.some(l => !/[\p{L}\p{N}]/u.test(l) || l.trim().startsWith("["))) {
            this.setStatus("Keep the same number of sung lines and a similar rhythm.", true);
            return false;
        }
        const updated = [...lines.slice(0, first), ...replacement, ...lines.slice(stop)].join("\n");
        if (updated.trim() === lines.join("\n").trim()) {
            this.setStatus("Change the words first.", true);
            return false;
        }
        if (this.selection && this.selection.to - this.selection.from < 0.8) {
            this.setStatus("Select the whole phrase or click Clear to use automatic line timing.", true);
            return false;
        }
        if (!localEdit(this, "words", updated)) return false;
        this.draft = null;
        this.paintWords();
        this.paintButtons();
        return true;
    }

    paintWords() {
        this.words.replaceChildren(element("div", "aceflash-t-wordhead", "Words"));
        this.cues = [];
        this.marked = null;
        const text = this.current?.lyrics || "";
        const timed = this.current?.words || [];
        if (!text && !timed.length) {
            this.words.appendChild(element("div", "aceflash-t-dim", "No lyrics saved."));
            return;
        }
        const rows = list.lyricLines(text.replace(/\r\n?/g, "\n") || timed.map(t => t[2]).join("\n"), timed);
        const writable = this.current.local_edit && !!text && !this.edited;
        if (writable || timed.length) {
            this.words.appendChild(element("div", "aceflash-t-dim", writable
                ? "Click a line to edit. Shift-click to extend. Alt-click to select a timed word."
                : this.edited && this.current.local_edit ? "Use take as source to edit its lyrics."
                : "Timing is approximate. Click a highlighted word to select it."));
        }
        let section = 0;
        const sections = this.grid()?.sections || [];
        const measured = this.current.bars?.some(bar => bar[5]?.length)
            ? list.timedSections(rows, this.current.grid) : null;
        for (const [index, {line, tag, cues}] of rows.entries()) {
            if (measured && (tag || !line.trim())) continue;
            const block = measured?.get(index);
            if (block) {
                const title = block.name.charAt(0).toUpperCase() + block.name.slice(1);
                const heading = element("div", "aceflash-t-tag aceflash-t-writable", "[" + title + "]");
                heading.onclick = () => this.select(list.selectBars(this.grid(), block.bar, block.bar + block.bars));
                this.words.appendChild(heading);
            }
            if (this.draft && index >= this.draft.first && index < this.draft.stop) {
                if (index === this.draft.first) this.words.append(this.wordBox());
                continue;
            }
            const row = element("div", tag ? "aceflash-t-tag" : "aceflash-t-word");
            this.words.appendChild(row);
            if (tag) {
                const name = line.trim().slice(1).toLowerCase();
                const i = sections.findIndex((s, j) => j >= section && name.startsWith(s.name.toLowerCase()));
                if (i !== -1) {
                    const {bar, bars} = sections[i];
                    row.classList.add("aceflash-t-writable");
                    row.onclick = () => this.select(list.selectBars(this.grid(), bar, bar + bars));
                    section = i + 1;
                }
            }
            if (writable && !tag && line.trim()) {
                row.classList.add("aceflash-t-writable");
                row.tabIndex = 0;
                row.setAttribute("role", "button");
                row.onclick = event => this.pickLine(index, event.shiftKey);
                row.onkeydown = event => {
                    if (event.key === "Enter") this.pickLine(index, event.shiftKey);
                };
            }
            let at = 0;
            for (const {from, to, start, end} of cues) {
                const span = element("span", "aceflash-t-writable", line.slice(start, end));
                span.title = list.spanText(from, to, true);
                span.onclick = event => {
                    if (writable && !event.altKey) return;
                    event.stopPropagation();
                    this.select(list.selectSeconds(from, to));
                };
                span.onmouseenter = () => { this.over = [from, to]; this.draw(); };
                span.onmouseleave = () => { this.over = null; this.draw(); };
                row.append(line.slice(at, start), span);
                this.cues.push({span, from, to});
                at = end;
            }
            row.append(line.slice(at));
        }
    }

    markWords() {
        const at = this.hover ?? this.playhead;
        const cue = this.cues?.find(c => c.from <= at && c.to > at);
        if (this.marked === cue) return;
        this.marked?.span.classList.remove("aceflash-t-now");
        this.marked = cue;
        cue?.span.classList.add("aceflash-t-now");
        if (cue && this.sound && this.hover == null) cue.span.scrollIntoView({block:"nearest"});
    }

    async switchTake(candidate) {
        if (this.working || this.queueingWorkflow) return;
        const state = this.payload;
        const token = this.takeRequest = {};
        this.paintButtons();
        try {
            let song = state.take;
            if (candidate && candidate.id !== song.id) {
                ({song} = await request("open", candidate.id));
                song.grid = list.gridFor(song);
                song.pickupGrid = list.gridFor(song, true);
            }
            if (this.sound && this.takeRequest === token && !this.isClosed) {
                const next = this.sounder(soundUrl(candidate ? song.id : state.song.id));
                if (next.readyState < 2) await this.waitForSound(next);
            }
            if (this.isClosed || this.payload !== state || this.takeRequest !== token || this.working) return;
            state.take = song;
            this.showTake(Boolean(candidate), true);
        } catch (error) {
            if (!this.isClosed && this.takeRequest === token) this.setStatus(error.message, true);
        } finally {
            if (this.takeRequest === token && !this.isClosed) {
                this.takeRequest = null;
                this.paintButtons();
                this.paintTakes();
            }
        }
    }

    paintTakes() {
        this.takesRow.replaceChildren();
        if (!this.payload?.take) return;
        const candidates = (this.payload.takes || []).filter(t => t.seed != null);
        const versions = candidates.length ? candidates : [{id:this.payload.take.id}];
        for (const candidate of [null, ...versions]) {
            const edited = Boolean(candidate);
            const label = element("label", "aceflash-t-take" + (edited ? "" : " aceflash-t-was"));
            const radio = element("input");
            radio.type = "radio";
            radio.checked = edited ? candidate.id === this.current.id : !this.edited;
            radio.name = "aceflash-take-" + this.node.id;
            radio.disabled = this.working || this.queueingWorkflow;
            radio.onchange = () => this.switchTake(candidate);
            const text = !edited ? "As it was" : candidate.seed == null
                ? "Last render" : takeLabel(candidate, this.payload.best);
            label.append(radio, element("span","aceflash-t-takename",text),
                element("span","aceflash-t-dim",roll.clock((edited ? this.payload.take : this.payload.song).seconds)));
            this.takesRow.append(label);
        }
        if (!this.edited) return;
        const use = element("button", "aceflash-t-small", "Use take as source");
        use.disabled = this.working || this.queueingWorkflow;
        use.title = "Send this take to the audio output on the next run. Keep the original in Saved songs.";
        use.onclick = () => {
            if (this.takeRequest) return;
            const {edits} = nodeList(this.node);
            const done = this.current.operations;
            if (!sameEdits(edits.slice(0, done.length), done)) {
                return this.setStatus("Render the updated list before choosing a take.", true);
            }
            const song = this.current;
            const pending = list.remainingEdits(edits, done, song.rate);
            if (!pending) {
                return this.setStatus("A pending edit falls inside a cut. Remove it or render before switching takes.", true);
            }
            setWidgetValue(this.node, USE_AUDIO, false);
            setWidgetValue(this.node, SONG, song.id);
            setWidgetValue(this.node, "align_lyrics", false);
            this.node.__aceflashTrackDrawn = {was:song.id, song, grid:song.grid, seconds:song.seconds};
            writeList(this.node, pending);
            this.arrived();
            paintSummary(this.node);
            this.setStatus("Take selected. Run to send it through the audio output.");
        };
        this.takesRow.append(use);
    }

    finished(event) {
        const id = event?.detail?.prompt_id;
        if (id && ((this.promptId && id !== this.promptId)
            || (!this.promptId && this.others.has(id)))) return;
        if (this.isClosed) {
            this.working = false;
            return;
        }
        this.setWorking(false);
    }

    setWorking(on) {
        this.working = Boolean(on);
        if (!this.working) {
            this.ownRun = false;
            this.progress = 0;
            this.said = "";
        }
        this.renderButton.textContent = this.working ? "Rendering\u2026" : "Render";
        this.paintButtons();
        this.paintTakes();
        this.paintList();
        this.paintProgress();
    }

    progressed(event) {
        const id = event.detail?.prompt_id;
        const mine = (event.detail?.nodes || {})[String(this.node.id)];
        if (!mine) {
            if (id && this.working && !this.promptId) this.others.add(id);
            return;
        }
        if (id) this.promptId = id;
        if (mine.state === "running" && !this.working) this.setWorking(true);
        this.progress = Number(mine.max) ? Number(mine.value) / Number(mine.max) : 0;
        this.paintProgress();
    }

    progressSaid(event) {
        if (String(event.detail?.nodeId) !== String(this.node.id)) return;
        this.said = String(event.detail?.text || "");
        this.paintProgress();
    }

    paintProgress() {
        this.progressBox.hidden = !this.working;
        this.cancelButton.disabled = !this.ownRun || !this.promptId;
        this.fill.style.width = Math.round(Math.max(0, Math.min(1, this.progress)) * 100) + "%";
        this.progressLabel.textContent = this.said || "Running";
    }

    async cancel() {
        try {
            if (!this.ownRun || !this.promptId) return;
            const response = await api.fetchApi("/interrupt", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({prompt_id: this.promptId}),
            });
            if (!response.ok) throw Error(response.statusText);
            this.setStatus("Asked to stop this render.");
        } catch (error) {
            this.setStatus("The run could not be stopped: " + (error?.message || error), true);
        }
    }

    clearPick() {
        if (!this.selection) return;
        this.selection = null;
        this.showAudioTools(false);
        this.paintButtons();
        this.draw();
        this.setStatus("Nothing selected.");
    }

    refresh() {
        this.paintButtons();
        this.paintTakes();
        this.paintList();
        this.draw();
    }

    paintButtons() {
        this.empty.hidden = Boolean(this.current);
        this.empty.textContent = this.current ? "" : NOT_DRAWN;
        this.playButton.disabled = !this.current;
        this.fitButton.disabled = !this.view;
        this.slider.disabled = !this.view;
        this.clearButton.disabled = !this.selection;
        this.playPickButton.disabled = this.exportButton.disabled = !this.selection;
        this.paintLoops();
        this.pickLabel.textContent = this.selection
            ? list.describeSelection(this.selection, !this.snap.checked || !this.hasScore()) : "Nothing selected";
        const {edits, error} = nodeList(this.node);
        const waiting = !sameEdits(edits, this.payload?.take?.operations || []);
        this.renderButton.disabled = this.working || this.queueingWorkflow || !!this.takeRequest
            || (!nodeSong(this.node) && !audioJoined(this.node));
        this.applyButton.disabled = this.renderButton.disabled || !!error || !!this.node.__aceflashLoading;
        this.renderButton.classList.toggle("aceflash-t-wait", waiting);
        this.undoButton.disabled = this.working || !edits.length;
        this.cutButton.disabled = this.audioButton.disabled = !this.selection || this.working || !!error;
        const changedGrid = list.STRUCTURAL.includes(edits[0]?.op);
        this.cutButton.disabled ||= changedGrid;
        this.audioButton.disabled ||= changedGrid;
        const whole = Number.isInteger(this.selection?.first) && !this.pickup.checked && this.current?.score_abc;
        const reason = !this.current ? "Open a song first."
            : this.edited ? "Use take as source before editing it."
            : edits.length ? "Render or remove pending edits first." : "";
        for (const [op, {button, hint}] of this.actions) {
            const length = this.selection?.to - this.selection?.from;
            const why = reason || (this.draft && op !== "words" ? "Finish editing words first."
                : op === "replace_word" ? (length >= 0.8 && length <= 15 ? "" : "Select one sung line (0.8 to 15 s).")
                : !this.current.local_edit ? "Requires a local full mix with music codes and a plan."
                : op === "words" ? (this.current?.lyrics?.trim() ? "" : "No lyrics saved.")
                : op === "continue" ? ""
                : op === "retake" ? (this.selection ? "" : "Select audio first.")
                : whole ? "" : "Select whole bars without pickup.");
            button.disabled = this.working || !!error || !!why;
            button.title = why || hint;
        }
        this.seed.disabled = this.takes.disabled = this.working;
        this.lowerRender.disabled = this.renderButton.disabled;
        this.lowerRender.textContent = this.renderButton.textContent;
        this.lowerRender.classList.toggle("aceflash-t-wait", waiting);
        if (this.draft) {
            this.cutButton.disabled = this.audioButton.disabled = true;
            this.wordTiming.textContent = this.selection
                ? "Use selection " + list.describeSelection(this.selection, true) + ". Clear for auto timing."
                : "Auto timing uses ForcedAligner (may download 1.71 GiB). Or select the full phrase on the wave.";
        }
        this.songsButton.disabled = this.working;
        if (error) this.setStatus(error, true);
    }

    paintList() {
        this.listBox.replaceChildren();
        const { edits } = nodeList(this.node);
        edits.forEach((edit, index) => {
            const row = element("div", "aceflash-t-edit");
            const label = element("span", "aceflash-t-grow", list.describeEdit(edit, index));
            row.appendChild(label);
            const action = (name, fn, disabled = false) => {
                const b = element("button", "aceflash-t-small", name);
                b.disabled = disabled || this.working;
                b.onclick = fn;
                row.appendChild(b);
            };
            if (edit.start != null) action("Select", () => {
                this.showTake(false);
                this.select(list.selectSeconds(edit.start, edit.end));
            });
            if (!Object.hasOwn(list.LOCAL, edit.op)) action("Replace", () => {
                if (!this.selection) return this.setStatus("Select a replacement interval first.", true);
                this.addAudioEdit(edit.op, edit.db, index);
            });
            action("Up", () => {
                edits.splice(index - 1, 0, edits.splice(index, 1)[0]);
                this.change(edits);
            }, !index || Object.hasOwn(list.LOCAL, edits[index - 1]?.op));
            action("Remove", () => this.change(edits.filter((_,i) => i !== index)));
            this.listBox.appendChild(row);
        });
    }

    undo() {
        this.change(nodeList(this.node).edits.slice(0,-1));
    }

    change(edits) {
        writeList(this.node, edits);
        paintSummary(this.node);
        this.selection = null;
        this.showAudioTools(false);
        if (!edits.length && this.payload?.take) return forgetTake(this.node);
        this.refresh();
        this.setStatus(edits.length ? "Press Render to hear the updated track." : "No pending edits.");
    }

    addAudioEdit(op, db, index = null) {
        if (!this.selection || this.working) return;
        const {edits, error} = nodeList(this.node);
        if (error) return this.setStatus(error, true);
        if (index === null && edits.length >= 128) return this.setStatus("Use up to 128 edits.", true);
        const [start,end] = list.sourceSpan(this.selection, this.edited ? this.current.operations : []);
        const item = { op, start, end, db: db ?? (op === "normalize_peak" ? list.NORMALIZE_PEAK_DB : 0) };
        if (index === null) edits.push(item);
        else edits[index] = item;
        const cuts = edits.filter(e => e.op === "cut").sort((a,b) => a.start-b.start);
        if (cuts.some((cut,i) => i && cut.start < cuts[i-1].end)) {
            return this.setStatus("These cuts overlap. Select As it was and replace the earlier cut.", true);
        }
        if (cuts.reduce((n,c) => n + c.end - c.start, 0) >= this.payload.song.seconds) {
            return this.setStatus("Leave some of the recording after the cut.", true);
        }
        this.change(edits);
    }

    madeSpan() {
        const { edits } = nodeList(this.node);
        const last = edits.at(-1);
        if (last?.start == null) return null;
        const take = this.payload?.take;
        if (edits.length === 1 && take && sameEdits(edits, take.operations || [])) {
            const report = this.payload.takes?.find(row => row.id === take.id);
            if (Number.isFinite(report?.word_start) && report.word_end > report.word_start) {
                return [report.word_start, report.word_end];
            }
        }
        return list.renderedSpan(last, this.edited ? this.current.operations : []);
    }

    resize() {
        if (this.isClosed) return;
        const rect = this.box.getBoundingClientRect();
        this.ratio = window.devicePixelRatio || 1;
        this.width = Math.max(200, Math.round(rect.width));
        this.height = Math.max(WAVE_LEAST, Math.round(rect.height));
        this.canvas.width = Math.round(this.width * this.ratio);
        this.canvas.height = Math.round(this.height * this.ratio);
        this.canvas.style.width = this.width + "px";
        this.canvas.style.height = this.height + "px";
        this.draw();
    }

    shown() {
        const total = this.total();
        if (!this.view) return { from: 0, span: total || 1 };
        const span = Math.min(total, Math.max(SHORTEST_VIEW, this.view.span));
        const from = Math.max(0, Math.min(total - span, this.view.from));
        return { from, span };
    }

    xOf(second) {
        const view = this.shown();
        return ((second - view.from) / view.span) * this.width;
    }

    atX(x) {
        const view = this.shown();
        return view.from + (x / Math.max(1, this.width)) * view.span;
    }

    slid() {
        this.trailing = false;
        const view = this.shown();
        const room = Math.max(0, this.total() - view.span);
        this.view = { from: (Number(this.slider.value) / 1000) * room, span: view.span };
        this.draw();
    }

    wheeled(event) {
        if (!this.payload) return;
        event.preventDefault();
        this.trailing = false;
        const total = this.total();
        const view = this.shown();
        if (event.shiftKey) {
            this.view = view.span >= total ? null
                : { from: view.from + view.span * 0.15 * Math.sign(event.deltaY || 1),
                    span: view.span };
            this.draw();
            this.paintButtons();
            return;
        }
        const at = this.atX(event.offsetX);
        const span = Math.min(total, Math.max(SHORTEST_VIEW,
            view.span * (event.deltaY > 0 ? ZOOM_STEP : 1 / ZOOM_STEP)));
        if (span >= total) this.view = null;
        else this.view = { from: at - ((at - view.from) / view.span) * span, span };
        this.draw();
        this.paintButtons();
    }

    pointerDown(event) {
        if (!this.payload || event.button !== 0) return;
        this.canvas.setPointerCapture?.(event.pointerId);
        const at = this.atX(event.offsetX);
        if (event.offsetY < STRIP_H && this.hasScore()) {
            const section = list.sectionAt(this.grid(), at);
            if (section) this.select(list.selectBars(this.grid(), section.bar, section.bar + section.bars));
            return;
        }
        const edge = this.edgeAt(event.offsetX);
        if (edge) {
            this.drag = { from: edge === "from" ? this.selection.to : this.selection.from,
                x: event.offsetX, moved: true, alt: roll.modifiersOf(event).alt };
            return;
        }
        this.drag = { from: at, x: event.offsetX, moved: false, alt: roll.modifiersOf(event).alt };
    }

    edgeAt(x) {
        if (!this.selection) return null;
        const left = Math.abs(x - this.xOf(this.selection.from));
        const right = Math.abs(x - this.xOf(this.selection.to));
        if (Math.min(left, right) > GRAB_PX) return null;
        return left <= right ? "from" : "to";
    }

    pointerMove(event) {
        if (!this.payload) return;
        const at = this.atX(event.offsetX);
        this.placeLabel.textContent = this.placeText(at);
        this.hover = at;
        this.markWords();
        if (!this.drag) {
            this.canvas.style.cursor = event.offsetY < STRIP_H && this.hasScore() ? "pointer"
                : (this.edgeAt(event.offsetX) ? "ew-resize" : "");
            return;
        }
        if (Math.abs(event.offsetX - this.drag.x) > DRAG_PX) this.drag.moved = true;
        if (!this.drag.moved) return;
        this.drag.alt = roll.modifiersOf(event).alt;
        this.select(this.selectionBetween(this.drag.from, at, this.drag.alt), true);
    }

    pointerUp(event) {
        this.canvas.releasePointerCapture?.(event.pointerId);
        const drag = this.drag;
        this.drag = null;
        if (!drag) return;
        if (!drag.moved) {
            this.playhead = Math.max(0, Math.min(this.total(), drag.from));
            if (this.loop) {
                this.stopSound();
            } else if (this.sound) {
                this.until = null;
                this.disarmStop();
                this.seekTo(this.playhead);
            }
            this.draw();
            return;
        }
        this.select(this.selectionBetween(drag.from, this.atX(event.offsetX), drag.alt));
    }

    selectionBetween(from, to, alt) {
        const clamp = (second) => Math.max(0, Math.min(this.total(), second));
        if (this.snapWords.checked && this.current.words.length) {
            const beats = [0,...this.current.words.flatMap(([a,b]) => [a,b]),this.total()];
            return list.selectionBetween({beats},clamp(from),clamp(to),true);
        }
        return list.selectionBetween(this.snap.checked ? this.grid() : null,
            clamp(from), clamp(to), alt);
    }

    placeText(second) {
        const grid = this.grid();
        const where = roll.clock(second);
        if (!this.hasScore()) return where;
        const section = list.sectionAt(grid, second);
        const named = !section ? "" : (second >= section.end - 0.001
            ? ", after " + section.name : ", " + section.name);
        return "bar " + (list.barAt(grid, second) + 1) + named + ", " + where;
    }

    select(selection, dragging = false) {
        this.selection = selection;
        this.paintButtons();
        if (!dragging && selection) {
            this.setStatus("Selected " + list.describeSelection(selection, true) + ".");
        }
        this.draw();
    }

    draw() {
        if (this.isClosed || !this.canvas || this.canvas.hidden) return;
        const c = this.canvas.getContext("2d");
        if (!c) return;
        c.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
        c.clearRect(0, 0, this.width, this.height);
        c.fillStyle = SKIN.back;
        c.fillRect(0, 0, this.width, this.height);
        const top = STRIP_H;
        const tall = Math.max(20, this.height - STRIP_H - RULER_H);
        this.drawWave(c, top, tall);
        this.drawLines(c, top, tall);
        this.drawMade(c, top, tall);
        this.drawSaid(c, top, tall);
        this.drawPick(c, top, tall);
        this.drawStrip(c);
        this.drawNumbers(c, top);
        this.drawRuler(c, this.height - RULER_H);
        this.drawHead(c);
        this.timeLabel.textContent = roll.clock(this.playhead) + " / " + roll.clock(this.total());
        this.markWords();
        const view = this.shown();
        const room = Math.max(0, this.total() - view.span);
        this.slider.value = String(room > 0 ? Math.round((view.from / room) * 1000) : 0);
    }

    drawWave(c, top, tall) {
        const drawn = this.wave();
        const peaks = drawn.peaks || [];
        const body = drawn.rms || [];
        const total = this.total();
        if (!peaks.length || total <= 0) return;
        const middle = top + tall / 2;
        const half = tall / 2 - 2;
        for (let x = 0; x < this.width; x += 1) {
            const from = this.atX(x);
            const to = this.atX(x + 1);
            if (to <= 0 || from >= total) continue;
            const low = Math.max(0, Math.floor((from / total) * peaks.length));
            const high = Math.min(peaks.length,
                Math.max(low + 1, Math.ceil((to / total) * peaks.length)));
            let loudest = 0;
            let inside = 0;
            for (let index = low; index < high; index += 1) {
                if (peaks[index] > loudest) loudest = peaks[index];
                if ((body[index] || 0) > inside) inside = body[index];
            }
            c.fillStyle = SKIN.wave;
            const size = Math.max(1, loudest * half);
            c.fillRect(x, middle - size, 1, size * 2);
            if (!inside) continue;
            c.fillStyle = SKIN.body;
            const core = Math.max(1, inside * half);
            c.fillRect(x, middle - core, 1, core * 2);
        }
    }

    barPixels() {
        const bars = this.grid()?.bars || [];
        if (bars.length < 2) return 0;
        const view = this.shown();
        const inside = bars.filter((second) => second >= view.from
            && second <= view.from + view.span);
        if (inside.length < 2) return this.width;
        return this.width / (inside.length - 1);
    }

    drawLines(c, top, tall) {
        const grid = this.grid();
        if (!grid) return;
        const barPx = this.barPixels();
        if (barPx >= MIN_BEAT_PX * 2) {
            c.fillStyle = SKIN.beat;
            for (const beat of grid.beats || []) {
                const x = Math.round(this.xOf(beat));
                if (x >= 0 && x <= this.width) c.fillRect(x, top, 1, tall);
            }
        }
        if (!barPx || barPx >= MIN_BAR_PX) {
            c.fillStyle = SKIN.bar;
            for (const bar of grid.bars || []) {
                const x = Math.round(this.xOf(bar));
                if (x >= 0 && x <= this.width) c.fillRect(x, top, 1, tall);
            }
        }
        c.fillStyle = SKIN.seam;
        for (const section of grid.sections || []) {
            const x = Math.round(this.xOf(section.start));
            if (x >= 0 && x <= this.width) c.fillRect(x, top, 1, tall);
        }
    }

    drawMade(c, top, tall) {
        const made = this.madeSpan();
        if (!made) return;
        const x0 = this.xOf(made[0]);
        const x1 = this.xOf(made[1]);
        const fill = this.edited ? SKIN.made : SKIN.stale;
        const edge = this.edited ? SKIN.madeEdge : SKIN.staleEdge;
        if (x1 > x0) {
            c.fillStyle = fill;
            c.fillRect(x0, top, x1 - x0, tall);
        }
        c.fillStyle = edge;
        c.fillRect(Math.round(x0), top, 1, tall);
        if (x1 > x0) c.fillRect(Math.round(x1), top, 1, tall);
    }

    drawSaid(c, top, tall) {
        const said = this.over;
        if (!said) return;
        const x0 = this.xOf(said[0]);
        const x1 = this.xOf(said[1]);
        c.fillStyle = SKIN.said;
        c.fillRect(x0, top, Math.max(1, x1 - x0), tall);
        c.fillStyle = SKIN.saidEdge;
        c.fillRect(Math.round(x0), top, 1, tall);
        c.fillRect(Math.round(x1) - 1, top, 1, tall);
    }

    drawPick(c, top, tall) {
        if (!this.selection) return;
        const x0 = this.xOf(this.selection.from);
        const x1 = this.xOf(this.selection.to);
        c.fillStyle = SKIN.pick;
        c.fillRect(x0, top, Math.max(1, x1 - x0), tall);
        c.fillStyle = SKIN.pickEdge;
        c.fillRect(Math.round(x0), top, 1, tall);
        c.fillRect(Math.round(x1) - 1, top, 1, tall);
    }

    drawStrip(c) {
        c.fillStyle = SKIN.strip;
        c.fillRect(0, 0, this.width, STRIP_H);
        c.font = "11px system-ui, sans-serif";
        c.textBaseline = "middle";
        const grid = this.grid();
        const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
        if (!sections.length) {
            c.fillStyle = SKIN.rulerText;
            c.fillText("no score, so no bars: select seconds", 6, STRIP_H / 2);
            return;
        }
        const tall = STRIP_H - 2;
        for (let index = 0; index < sections.length; index += 1) {
            const section = sections[index];
            const next = sections[index + 1];
            const stop = next ? next.start : Math.max(section.end, this.total());
            const x0 = Math.round(this.xOf(section.start));
            const x1 = Math.round(this.xOf(stop));
            if (x1 < 0 || x0 > this.width) continue;
            const own = Math.max(x0, Math.min(x1, Math.round(this.xOf(section.end))));
            c.fillStyle = sectionColor(section.name);
            c.globalAlpha = 0.55;
            c.fillRect(x0, 0, Math.max(1, own - x0), tall);
            if (x1 > own) {
                c.globalAlpha = 0.20;
                c.fillRect(own, 0, x1 - own, tall);
            }
            c.globalAlpha = 1;
            if (index && x0 > 0 && x0 <= this.width) {
                c.fillStyle = SKIN.strip;
                c.fillRect(x0 - 1, 0, 1, tall);
            }
            if (section.sung !== null && section.sung !== undefined
                && section.sung > section.start + 0.01) {
                c.fillStyle = SKIN.sung;
                c.fillRect(Math.round(this.xOf(section.sung)), tall / 2, 1, tall / 2);
            }
            const from = Math.max(x0, 0);
            if (Math.min(x1, this.width) - from > 26) {
                c.save();
                c.beginPath();
                c.rect(from + 3, 0, Math.max(1, Math.min(x1, this.width) - from - 6), tall);
                c.clip();
                c.fillStyle = "#fff";
                c.fillText(section.name, from + 5, STRIP_H / 2 - 1);
                c.restore();
            }
        }
    }

    drawNumbers(c, top) {
        const bars = this.grid()?.bars || [];
        const barPx = this.barPixels();
        if (bars.length < 2 || barPx < MIN_BAR_PX) return;
        const every = Math.max(1, Math.ceil(BAR_NUMBER_PX / barPx));
        c.font = "10px system-ui, sans-serif";
        c.textBaseline = "top";
        c.fillStyle = SKIN.rulerText;
        for (let index = 0; index < bars.length - 1; index += 1) {
            if (index % every) continue;
            const x = Math.round(this.xOf(bars[index]));
            if (x < -10 || x > this.width) continue;
            c.fillText(String(index + 1), x + 2, top + 2);
        }
    }

    drawRuler(c, top) {
        c.fillStyle = SKIN.ruler;
        c.fillRect(0, top, this.width, RULER_H);
        const view = this.shown();
        const perSecond = this.width / view.span;
        const step = TIME_STEPS.find((seconds) => seconds * perSecond >= LABEL_PX)
            || TIME_STEPS[TIME_STEPS.length - 1];
        c.font = "10px system-ui, sans-serif";
        c.textBaseline = "middle";
        for (let second = Math.ceil(view.from / step) * step; second <= view.from + view.span;
            second += step) {
            const x = Math.round(this.xOf(second));
            c.fillStyle = SKIN.rulerTick;
            c.fillRect(x, top, 1, 4);
            const said = roll.clock(second);
            if (x + 3 + c.measureText(said).width > this.width) continue;
            c.fillStyle = SKIN.rulerText;
            c.fillText(said, x + 3, top + RULER_H / 2);
        }
    }

    drawHead(c) {
        const x = Math.round(this.xOf(this.playhead));
        if (x < 0 || x > this.width) return;
        c.fillStyle = SKIN.playhead;
        c.fillRect(x, 0, 1, this.height - RULER_H);
    }

    togglePlay() {
        if (this.sound) {
            this.stopSound();
            return;
        }
        this.playSong(this.startAt());
    }

    startAt() {
        if (this.playhead > 0.05 && this.playhead < this.total() - 0.1) return this.playhead;
        if (this.selection) return this.selection.from;
        const made = this.madeSpan();
        return made ? Math.max(0, made[0] - RUN_UP_SECONDS) : 0;
    }

    waitForSound(sound) {
        return new Promise((resolve, reject) => {
            const done = () => {
                clearTimeout(timer);
                sound.removeEventListener("loadeddata", done);
                sound.removeEventListener("error", done);
                if (sound.error) reject(Error("Could not load this take."));
                else resolve();
            };
            const timer = setTimeout(done, STUCK_MS);
            sound.addEventListener("loadeddata", done);
            sound.addEventListener("error", done);
        });
    }

    sounder(url) {
        const had = this.players.get(url);
        if (had) return had;
        const sound = new Audio();
        sound.preload = "auto";
        sound.__aceflashWanted = null;
        sound.addEventListener("loadedmetadata", () => this.seekWanted(sound));
        sound.addEventListener("playing", () => this.started(sound));
        sound.addEventListener("timeupdate", () => this.ticked(sound));
        sound.addEventListener("ended", () => {
            if (this.sound === sound && sound.ended && !this.stopAtEnd()) this.stopSound();
        });
        sound.addEventListener("error", () => this.soundFailed(sound));
        sound.src = url;
        sound.load();
        this.players.set(url, sound);
        for (const old of [...this.players.keys()]) {
            if (this.players.size <= PLAYERS_KEPT || old === url) break;
            if (this.players.get(old) === this.player) continue;
            this.release(this.players.get(old));
            this.players.delete(old);
        }
        return sound;
    }

    release(sound) {
        if (!sound) return;
        sound.pause();
        sound.removeAttribute("src");
        sound.load();
    }

    started(sound) {
        if (this.player !== sound) return;
        this.hushSound();
        this.armStop();
    }

    ticked(sound) {
        if (this.player !== sound || !this.sound) return;
        this.playhead = sound.currentTime;
        if (this.stopAtEnd()) return;
        this.keepUp();
        this.draw();
    }

    stopAtEnd() {
        const sound = this.player;
        if (this.until === null || !this.sound || !sound) return false;
        if (sound.seeking) return false;
        if (sound.__aceflashWanted !== null && sound.__aceflashWanted !== undefined) return false;
        if (sound.currentTime < this.until && !(this.loop && sound.ended)) return false;
        if (this.loop) {
            const trailing = this.trailing;
            this.playSong(this.loop.from, null, this.loop);
            this.trailing = trailing;
            return true;
        }
        const end = this.until;
        this.stopSound();
        this.playhead = end;
        this.draw();
        return true;
    }

    armStop() {
        this.disarmStop();
        if (this.until === null || !this.sound || !this.player) return;
        const rate = this.player.playbackRate || 1;
        const at = this.player.currentTime;
        const left = (this.until - at) / (rate > 0 ? rate : 1);
        this.timer = setTimeout(() => {
            this.timer = null;
            if (!this.stopAtEnd() && this.loop && this.player.currentTime > at) this.armStop();
        }, Math.max(10, left * 1000));
    }

    disarmStop() {
        if (this.timer === null) return;
        clearTimeout(this.timer);
        this.timer = null;
    }

    stopSound() {
        this.asked += 1;
        this.disarmStop();
        this.sound = null;
        this.until = null;
        this.loop = null;
        this.stuck = false;
        if (this.player) {
            this.player.pause();
            this.player.__aceflashWanted = null;
        }
        if (this.playButton) this.playButton.textContent = "Play";
        this.paintLoops();
    }

    dropSound() {
        this.stopSound();
        for (const sound of this.players.values()) this.release(sound);
        this.players.clear();
        this.player = null;
    }

    seekTo(second) {
        const sound = this.player;
        if (!sound) return;
        const tail = this.total() - (this.loop ? 0 : 0.05);
        const at = Math.max(0, Math.min(tail, second || 0));
        if (sound.__aceflashWanted !== null && sound.__aceflashWanted !== undefined) {
            sound.__aceflashWanted = at;
            return;
        }
        sound.currentTime = at;
        this.armStop();
    }

    seekWanted(sound) {
        const at = sound.__aceflashWanted;
        if (at === null || at === undefined) return;
        sound.__aceflashWanted = null;
        const loop = this.sound === sound ? this.loop : null;
        const duration = Number.isFinite(sound.duration) ? sound.duration : Infinity;
        let to = Math.min(at, Math.max(0, duration - (loop ? 0 : 0.05)));
        if (loop) {
            this.until = Math.min(this.until, duration);
            if (this.until <= loop.from) {
                this.stopSound();
                return;
            }
            if (to >= this.until) to = loop.from;
        }
        if (loop || Math.abs(sound.currentTime - to) > 0.05) sound.currentTime = to;
        if (this.player === sound) this.armStop();
    }

    soundFailed(sound) {
        if (this.isClosed || !this.sound || this.player !== sound) return;
        const code = sound.error?.code;
        const why = SOUND_FAULTS[code] || "the browser gave no reason";
        this.stopSound();
        this.saySound(SOUND_BAD + why + ".", true);
    }

    playPick() {
        if (!this.selection) return;
        this.playSong(this.selection.from, this.selection.to);
    }

    seam(edge) {
        const take = this.payload?.take;
        if (!take) return null;
        const report = this.payload.takes?.find(row => row.id === take.id);
        return list.seamLoop(this.payload.song, take, report, this.edited, edge);
    }

    paintLoops() {
        if (!this.loopButton) return;
        const selected = this.loop && this.loop.edge == null;
        this.loopButton.disabled = !this.selection && !selected;
        this.loopButton.setAttribute("aria-pressed", String(Boolean(selected)));
        this.seamButtons.forEach((button, edge) => {
            button.disabled = !this.seam(edge);
            button.setAttribute("aria-pressed", String(this.loop?.edge === edge));
        });
    }

    loopSeam(edge) {
        if (this.loop?.edge === edge) return this.stopSound();
        const seam = this.seam(edge);
        if (seam) this.playSong(seam.from, null, seam);
    }

    loopPick() {
        if (this.loop && this.loop.edge == null) {
            this.stopSound();
        } else if (this.selection) {
            this.playSong(this.selection.from, null, this.selection);
        }
    }

    async exportPick() {
        if (this.exportButton.disabled) return;
        const query = new URLSearchParams({
            id: this.songEntry(),
            start: String(this.selection.from),
            end: String(this.selection.to),
        });
        const route = SOUND_ROUTE + "/selection?" + query.toString();
        const name = "ACE-" + this.songEntry().slice(0, 10) + ".wav";
        try {
            const response = await api.fetchApi(route);
            if (!response.ok) throw Error((await response.json()).error || response.statusText);
            const link = document.createElement("a");
            link.href = URL.createObjectURL(await response.blob());
            link.download = name;
            document.body.appendChild(link);
            link.click();
            link.remove();
            setTimeout(() => URL.revokeObjectURL(link.href), 30000);
        } catch (error) {
            this.setStatus("Cannot export the selection. " + error.message, true);
        }
    }

    playSong(from, until, loop = null) {
        const url = soundUrl(this.songEntry());
        if (!url) {
            this.saySound("This run wrote no sound to play: the song could not be remembered.",
                true);
            return;
        }
        const sound = this.sounder(url);
        const total = this.total();
        const duration = Number.isFinite(sound.duration) ? sound.duration : total;
        const tail = loop ? Math.min(total, duration) : total - 0.05;
        const end = loop ? Math.min(loop.to, tail) : until;
        if (loop && end <= loop.from) {
            this.stopSound();
            return;
        }
        const start = Math.max(0, Math.min(tail, from || 0));
        const at = loop && (start < loop.from || start >= end) ? loop.from : start;
        this.until = typeof end === "number" && end > at ? end : null;
        this.loop = loop;
        this.asked += 1;
        const mine = this.asked;
        if (this.player && this.player !== sound) this.player.pause();
        this.player = sound;
        if (sound.readyState >= 1) {
            sound.__aceflashWanted = null;
            if (loop || Math.abs(sound.currentTime - at) > 0.05) sound.currentTime = at;
        } else {
            sound.__aceflashWanted = at;
        }
        this.playhead = at;
        this.sound = sound;
        this.stuck = false;
        this.trailing = true;
        this.hushSound();
        this.playButton.textContent = "Stop";
        this.paintLoops();
        this.follow(sound, mine);
        this.armStop();
        const going = sound.play();
        if (!going || !going.catch) return;
        going.catch((error) => {
            if (this.isClosed || mine !== this.asked) return;
            if (error && error.name === "AbortError") return;
            this.stopSound();
            this.saySound(SOUND_BAD + (error?.message || error), true);
        });
    }

    keepUp() {
        if (!this.trailing || !this.view) return;
        const view = this.shown();
        if (this.playhead >= view.from && this.playhead <= view.from + view.span) return;
        this.view = { from: Math.max(0, this.playhead - view.span * 0.1), span: view.span };
    }

    follow(sound, mine) {
        let last = -1;
        let since = performance.now();
        let nudged = false;
        const step = () => {
            if (this.isClosed || this.sound !== sound || mine !== this.asked) return;
            const now = sound.currentTime;
            if (this.stopAtEnd()) return;
            if (now !== last) {
                last = now;
                since = performance.now();
                this.stuck = false;
                nudged = false;
                this.playhead = now;
                this.keepUp();
                this.draw();
            } else if (!this.stuck && performance.now() - since > STUCK_MS) {
                if (!nudged && !sound.paused) {
                    nudged = true;
                    since = performance.now();
                    if (sound.__aceflashWanted === null) this.seekTo(now);
                } else {
                    this.stuck = true;
                    this.saySound(STUCK_SAID, true);
                }
            }
            requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    }

    async applyAndRun() {
        if (this.working || this.queueingWorkflow || this.isClosed || this.takeRequest
            || this.node.__aceflashLoading) return;
        if (this.draft) {
            this.setStatus("Add the new words to the list or cancel the change first.", true);
            return;
        }
        const node = this.node;
        const original = nodeSong(node);
        const previous = nodeText(node);
        const { song, edits, error } = nodeList(node);
        if (error || (!original && !audioJoined(node))) {
            this.setStatus(error || NOT_DRAWN, true);
            return;
        }
        const take = this.payload?.take;
        if (take && !sameEdits(edits, take.operations)) {
            this.setStatus("Render the updated list before choosing a take.", true);
            return;
        }
        if (take && !this.edited) {
            this.setStatus("Choose a take or undo the last edit first.", true);
            return;
        }
        if (edits.length && song !== original) {
            this.setStatus("Open the original song for these edits first.", true);
            return;
        }
        const plan = take ? list.writeEdits(edits, song, take.id) : previous;
        this.queueingWorkflow = true;
        this.paintButtons();
        this.paintTakes();
        let switched = false;
        let queued = false;
        try {
            if (original && audioJoined(node)) {
                const choice = await confirmed(
                    "A new seed or an empty cache can change the input song. "
                    + "Turn off audio to use the saved original and keep the cable connected.\n\n"
                    + "Both choices run the whole workflow, including all active outputs.",
                    { title: "Turn off audio before running?", ok: "Turn off & Run",
                      alternative: "Keep on & Run" });
                if (!choice || this.isClosed || this.working) return;
                if (original !== nodeSong(node) || previous !== nodeText(node) || take !== this.payload?.take) {
                    this.setStatus("The track changed. Check it before running.", true);
                    return;
                }
                if (choice === true && audioOn(node)) {
                    switched = true;
                    toggleAudio(node);
                }
            }
            setWidgetValue(node, EDITS, plan);
            queued = await app.queuePrompt(0, 1) !== false;
            if (!this.isClosed) {
                if (queued) this.close();
                else this.setStatus("Check the ComfyUI queue and any workflow errors.", true);
            }
        } catch (error) {
            if (!this.isClosed) this.setStatus("Could not run the workflow: " + (error?.message || error), true);
        } finally {
            if (!queued && nodeSong(node) === original) {
                if (nodeText(node) === plan) setWidgetValue(node, EDITS, previous);
                if (switched && !audioOn(node)) toggleAudio(node);
            }
            this.queueingWorkflow = false;
            if (!this.isClosed) this.refresh();
        }
    }

    async render() {
        if (this.working || this.queueingWorkflow || this.takeRequest) return;
        if (!this.seed.reportValidity() || !this.takes.reportValidity()) return;
        if (this.draft && !this.addWords()) return;
        const { edits, take } = nodeList(this.node);
        const first = edits[0];
        if (first?.op === "words" && first.end - first.start < 0.8) {
            this.setStatus("This edit is too short. Remove it, then click the original lyric line to try again.", true);
            return;
        }
        if (take) writeList(this.node, edits);
        this.stopSound();
        this.promptId = null;
        this.others = new Set();
        this.ownRun = true;
        this.setWorking(true);
        this.setStatus("Rendering this track.");
        try {
            if (await runAlone(this.node) === false) this.finished();
        } catch (error) {
            this.finished();
            this.setStatus("This node could not be queued: " + (error?.message || error), true);
        }
    }
}

const STYLE = `
.aceflash-panel.aceflash-track { width: min(1280px, 97vw); height: auto;
    max-height: calc(100vh - 32px); }
.aceflash-panel.aceflash-local { width:min(580px, 94vw); overflow:auto; }
.aceflash-local form > label { display:grid; grid-template-columns:115px 1fr; margin:9px 0; align-items:center; }
.aceflash-local form :is(input,textarea,select) { background:var(--comfy-input-bg,#2b2b2b);
    color:var(--input-text,#ddd); border:1px solid var(--border-color,#555); border-radius:6px; padding:6px; font:inherit; }
.aceflash-local textarea { min-height:130px; resize:vertical; }
.aceflash-track [hidden] { display: none !important; }
.aceflash-track h3 { font-size: 15px; font-weight: 600; margin: 0; }
.aceflash-track .aceflash-t-sub { font-size: 11px; color: var(--descrip-text, #999); margin: 2px 0 10px; }
.aceflash-track button, .aceflash-track input[type="range"] { box-sizing: border-box; font: inherit;
    font-size: 12px; padding: 4px 9px; border-radius: 6px; color: var(--input-text, #ddd);
    background: var(--comfy-input-bg, #2b2b2b); border: 1px solid var(--border-color, #4e4e4e); }
.aceflash-track button { cursor: pointer; }
.aceflash-track button:hover { background: var(--comfy-menu-bg, #353535); border-color: #6a6a6a; }
.aceflash-track button[aria-pressed="true"],
.aceflash-track button.aceflash-t-go { background: #3B7DD8; border-color: #3B7DD8; color: #fff; }
.aceflash-track button.aceflash-t-wait { box-shadow: 0 0 0 2px rgba(240, 176, 88, 0.85);
    animation: aceflash-t-pulse 1.6s ease-in-out infinite; }
@keyframes aceflash-t-pulse {
    0%, 100% { box-shadow: 0 0 0 1px rgba(240, 176, 88, 0.30); }
    50% { box-shadow: 0 0 0 4px rgba(240, 176, 88, 0.85); }
}
@media (prefers-reduced-motion: reduce) {
    .aceflash-track button.aceflash-t-wait { animation: none; }
}
.aceflash-track button[disabled] { opacity: 0.45; cursor: not-allowed; }
.aceflash-track button.aceflash-t-small { font-size: 11px; padding: 2px 8px; }
.aceflash-t-bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; }
.aceflash-t-picks { margin-top: 5px; }
.aceflash-t-actions input, .aceflash-t-wordbox textarea { font: inherit; color: var(--input-text,#ddd);
    border: 1px solid var(--border-color,#555); border-radius: 6px; background: var(--comfy-input-bg,#2b2b2b);
    padding: 4px; box-sizing: border-box; }
.aceflash-t-actions input { width: 7em; }
.aceflash-t-actions input[max="4"] { width: 4em; }
.aceflash-t-wordbox { margin: 6px 0; }
.aceflash-t-wordbox textarea { width: 100%; min-height: 48px; resize: vertical; font-size: 13px; }
.aceflash-t-actions .aceflash-t-knob { font-size: 12px; }
.aceflash-track .aceflash-t-actions button.aceflash-t-go { margin-top: 0; }
.aceflash-t-knobs { margin-top: -2px; gap: 12px; }
.aceflash-t-knob { display: inline-flex; align-items: center; gap: 6px; }
.aceflash-t-level { width: 5em; }
.aceflash-t-knoblabel { font-size: 12px; color: var(--descrip-text, #999); }
.aceflash-t-grow { flex: 1 1 auto; }
.aceflash-t-facts { font-size: 12px; color: var(--descrip-text, #999); white-space: nowrap; }
.aceflash-t-pick { font-size: 12px; color: var(--input-text, #ddd); white-space: nowrap; }
.aceflash-t-body { flex: 1 1 auto; min-height: 0; max-height: 62vh; display: flex; gap: 10px; }
.aceflash-t-left { overflow: auto; flex: 1 1 auto; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
.aceflash-t-canvas { position: relative; flex: 0 0 auto; min-width: 0;
    height: clamp(150px, 30vh, 300px);
    border: 1px solid var(--border-color, #4e4e4e); border-radius: 6px; overflow: hidden; }
.aceflash-t-canvas canvas { position: absolute; inset: 0; touch-action: none; cursor: text; }
.aceflash-panel.aceflash-track.aceflash-held .aceflash-t-body { max-height: none; }
.aceflash-panel.aceflash-track.aceflash-held .aceflash-t-canvas { flex: 1 1 auto; min-height: clamp(150px, 30vh, 300px); }
.aceflash-t-split { flex: 0 0 10px; margin: 0 -10px; position: relative; cursor: col-resize;
    touch-action: none; user-select: none; }
.aceflash-t-split::after { content: ""; position: absolute; top: 25%; bottom: 25%; left: 4px; width: 2px;
    border-radius: 1px; background: rgba(255, 255, 255, 0.10); }
.aceflash-t-split:hover::after, .aceflash-t-split.aceflash-t-splitting::after { background: #3B7DD8; }
.aceflash-t-empty { position: absolute; inset: 0; display: flex; flex-direction: column; gap: 10px;
    align-items: center; justify-content: center; text-align: center; padding: 14px;
    overflow: auto; font-size: 12px; line-height: 1.5; color: var(--descrip-text, #aaa); }
.aceflash-t-empty div { max-width: 620px; }
.aceflash-t-words { flex: 0 1 230px; min-width: 120px; min-height: 0; overflow: auto; font-size: 11px;
    line-height: 1.5;
    color: var(--descrip-text, #aaa); background: rgba(0, 0, 0, 0.14); border-radius: 6px;
    padding: 6px 10px; border: 1px solid var(--border-color, #4e4e4e); }
.aceflash-t-wordhead { font-size: 12px; font-weight: 600; color: var(--input-text, #ddd);
    margin-bottom: 4px; }
.aceflash-t-tag { color: color-mix(in srgb, var(--input-text, #ddd) 60%, #4795df); margin-top: 6px; border-left: 2px solid transparent;
    padding-left: 4px; border-radius: 3px; }
.aceflash-t-word { overflow-wrap: anywhere; border-left: 2px solid transparent; padding-left: 4px;
    border-radius: 3px; }
.aceflash-t-writable { cursor: pointer; }
.aceflash-t-word .aceflash-t-writable { color: var(--input-text, #ddd); }
.aceflash-t-writable:hover { background: rgba(100, 175, 255, 0.24); }
.aceflash-t-words .aceflash-t-now { background: rgba(240, 176, 88, 0.16); border-left-color: #F0B058;
    color: var(--input-text, #eee); }
.aceflash-t-words .aceflash-t-over { background: rgba(255, 255, 255, 0.05);
    border-left-color: rgba(255, 255, 255, 0.25); }
.aceflash-t-slide { width: 100%; margin: 6px 0 2px; accent-color: #3B7DD8; padding: 0;
    flex: 0 0 auto; }
.aceflash-t-takes { flex: 0 1 auto; min-height: 0; max-height: 30vh; overflow: auto;
    margin-bottom: 4px; }
.aceflash-t-takehead { font-size: 11px; color: var(--descrip-text, #888); margin: 2px 0 4px; }
.aceflash-t-takefoot { margin-top: 6px; }
.aceflash-t-take { display: flex; gap: 10px; align-items: center; font-size: 12px; padding: 3px 4px;
    border-radius: 5px; cursor: pointer; color: var(--input-text, #ddd); user-select: none; }
.aceflash-t-take:hover { background: rgba(255, 255, 255, 0.06); }
.aceflash-track button.aceflash-t-go { margin-top: 5px; font-size: 12px; padding: 3px 14px;
    background: #3B7DD8; border-color: #3B7DD8; color: #fff; }
.aceflash-t-takename { min-width: 54px; }
.aceflash-t-takegap { display: inline-block; width: 13px; }
.aceflash-t-take input { accent-color: #3B7DD8; margin: 0; }
.aceflash-t-was { border-bottom: 1px solid var(--border-color, #4e4e4e); padding-bottom: 5px;
    margin-bottom: 2px; }
.aceflash-t-run { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
.aceflash-t-progress { flex: 1 1 auto; height: 6px; border-radius: 3px; overflow: hidden;
    background: rgba(255, 255, 255, 0.10); }
.aceflash-t-fill { height: 100%; width: 0%; background: #3B7DD8; transition: width 0.2s linear; }
.aceflash-t-dim { color: var(--descrip-text, #999); }
.aceflash-t-warn { color: #E0A45A; }
.aceflash-t-heard { color: #7ED394; }
.aceflash-t-status { font-size: 12px; min-height: 18px; margin: 2px 0;
    color: var(--descrip-text, #aaa); }
.aceflash-t-status.aceflash-t-bad { color: #E08A8A; }
.aceflash-t-list { font-size: 11px; line-height: 1.5; color: var(--descrip-text, #999);
    max-height: 50px; overflow: auto; }
.aceflash-t-list .aceflash-t-last { color: var(--input-text, #ddd); }
.aceflash-t-hint { font-size: 11px; line-height: 1.45; color: var(--descrip-text, #888);
    margin: 4px 0 0; }
.aceflash-t-foot { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
.aceflash-track .aceflash-t-foot > button { margin: 0; font-size: 13px; padding: 6px 14px; }
.aceflash-t-summary { width: 100%; height: 100%; box-sizing: border-box; overflow: hidden;
    padding: 5px 8px; border-radius: 6px; cursor: pointer; font-family: system-ui, sans-serif;
    font-size: 11px; line-height: 16px; color: var(--input-text, #ddd);
    background: var(--comfy-input-bg, #2b2b2b); border: 1px solid var(--border-color, #4e4e4e); }
.aceflash-t-summary:hover { border-color: #3B7DD8; }
.aceflash-t-summary div { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.aceflash-t-edit { display: flex; align-items: center; gap: 5px; padding: 2px 0; }
.aceflash-t-words span.aceflash-t-writable { cursor: pointer; }
.aceflash-t-words span.aceflash-t-writable:hover { text-decoration: underline; }
.aceflash-t-foot a, .aceflash-s-foot a { font-size: 12px; }
.aceflash-t-picks .aceflash-t-knob { font-size: 12px; }
.aceflash-track input.aceflash-t-level { font: inherit; border-radius: 5px; padding: 3px 6px;
    color: var(--input-text, #ddd); background: var(--comfy-input-bg, #2b2b2b);
    border: 1px solid var(--border-color, #4e4e4e); }
`;

function installTrack(node) {
    installStyle(STYLE_ID, STYLE);
    buttonRow(node, BUTTONS, [
        { label: EDIT_LABEL, tooltip: EDIT_TOOLTIP, onClick: () => openTrack(node) },
        { label: SONGS_LABEL, tooltip: SONGS_TOOLTIP, onClick: () => chooseSong(node) },
        { label: RESET_LABEL, tooltip: RESET_TOOLTIP, onClick: () => resetTrack(node) },
    ]);
    const summary = element("div", "aceflash-t-summary");
    summary.title = "Click to open the track";
    summary.addEventListener("click", () => openTrack(node));
    node.__aceflashTrackSummary = summary;
    panelWidget(node, SUMMARY, summary, () => SUMMARY_H);
    showWidget(node, EDITS, false);
    showWidget(node, SONG, false);
    showWidget(node, TAKES, true);
    node.setSize([Math.max(390, node.size[0]),node.computeSize()[1]]);
    showWidget(node, USE_AUDIO, vueNodes());
    paintSummary(node);
    growNode(node);
}

app.registerExtension({
    name: "aceflash.edit_track",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            try {
                installTrack(this);
            } catch (error) {
                console.error("[ACE Flash] the track could not be added to this node:", error);
                showWidget(this, EDITS, true);
            }
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            setTimeout(() => paintSummary(this), 0);
            return result;
        };

        const onDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            const result = onDrawForeground?.apply(this, arguments);
            if (!vueNodes() && !this.flags?.collapsed && ctx) drawSwitch(this, ctx);
            return result;
        };

        const onMouseDown = nodeType.prototype.onMouseDown;
        nodeType.prototype.onMouseDown = function (event, pos) {
            if (!vueNodes() && !this.flags?.collapsed && onSwitch(this, pos)) {
                toggleAudio(this);
                return true;
            }
            return onMouseDown ? onMouseDown.apply(this, arguments) : undefined;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = onConnectionsChange?.apply(this, arguments);
            paintSummary(this);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            const drawn = message?.[TRACK_UI]?.[0];
            if (drawn?.source && drawn.output) {
                setWidgetValue(this, SONG, drawn.source);
                this.__aceflashSongSaid = "";
                const cached = this.__aceflashTrackDrawn;
                if (cached?.was !== drawn.source || cached.take?.id !== drawn.output
                    || nodeList(this).take !== drawn.output) {
                    loadTrack(this, drawn.source, drawn.output, drawn.takes);
                }
            }
            return result;
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this.__aceflashTrackWindow?.close();
            return onRemoved?.apply(this, arguments);
        };
    },
});

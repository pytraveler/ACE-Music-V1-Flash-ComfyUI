import { element, frame, setWidgetValue } from "./aceflash_controls.js";
import { openScoreFor } from "./aceflash_score.js";
import { describeSelection } from "./aceflash_editlist.js";

export const MODES = [
    ["retake", "Retake", "Rewrite the selection. Original audio stays intact on both sides."],
    ["words", "New words", "Click a lyric line on the right. Shift-click to extend."],
    ["notes", "Notes", "Change notes in the selected bars in the piano roll."],
    ["style", "Style", "Change the sound or lead voice. New melody keeps the original rhythm."],
    ["break", "Break", "Insert an instrumental break before the selection. Uses Mel-Band RoFormer, which may download."],
    ["move", "Move", "Select whole sections. Enter the bar before which to put them, or the bar count plus one for the end."],
    ["continue", "Go on", "Add lines at the end or leave blank for music. A partial final bar continues without an ABC guide."],
];

export function localEdit(track, op, lyrics) {
    const song = track.payload.song;
    const selection = track.selection;
    const item = {op};
    if (selection) Object.assign(item, {start:selection.from, end:selection.to});
    if (op !== "move") {
        if (!track.seed.reportValidity() || !track.takes.reportValidity()) return false;
        item.seed = track.seed.valueAsNumber;
    }
    const apply = () => {
        if (track.working || track.payload?.song !== song) return false;
        setWidgetValue(track.node, "takes", op === "move" ? 1 : track.takes.valueAsNumber);
        track.change([item]);
        return true;
    };
    if (op === "words") {
        item.lyrics = lyrics;
        return apply();
    }
    if (op === "retake") return apply();
    if (op === "notes") {
        return openScoreFor(song.score_abc, {title:"ACE Flash Edit Track", focus:selection, lyrics:song.lyrics,
            apply:abc => { item.abc = abc; apply(); }});
    }
    const [, name, hint] = MODES.find(v => v[0] === op);
    const { panel, close } = frame({});
    panel.classList.add("aceflash-track", "aceflash-local");
    panel.append(element("h3", "", name + " - " + (op === "continue" ? "End of recording" : describeSelection(selection))),
        element("p", "aceflash-t-dim", hint));
    const form = element("form");
    panel.append(form);
    const field = (label, input) => {
        const row = element("label");
        row.append(element("span", "", label), input);
        form.append(row);
        return input;
    };
    const number = (label, value, min, max) => {
        const box = field(label, element("input"));
        Object.assign(box, {type:"number", required:true, min, max, value});
        return box;
    };
    const combo = (label, choices) => {
        const box = field(label, element("select"));
        for (const [value, name] of choices) box.add(new Option(name, value));
        return box;
    };
    let read;
    if (op === "style") {
        const caption = field("Caption", element("textarea"));
        caption.value = song.caption || "";
        caption.required = true;
        const voice = combo("Vocals", [["caption", "From caption"], ["female", "Female vocals"], ["male", "Male vocals"]]);
        const octave = combo("Vocal octave", [["0", "Voice where it is"], ["-1", "An octave down"], ["1", "An octave up"]]);
        const tip = element("p", "aceflash-t-dim");
        voice.onchange = () => {
            const cue = voice.value === "caption" ? "The caption guides the singer."
                : voice.selectedOptions[0].text + " will override common vocal tags at render time. The singer can vary.";
            tip.textContent = cue + " The octave shifts only vocal notes in the score.";
        };
        voice.onchange();
        form.append(tip);
        const melody = combo("Melody", [["same", "Same notes"], ["new", "New melody"]]);
        const repeat = combo("Sections", [["once", "This selection"], ["all", "All repeats with the same name and length"]]);
        const adapters = combo("LoRA", [["inherit", "From source"], ["options", "From Options input"], ["off", "Off"]]);
        read = () => {
            Object.assign(item, {caption:caption.value, melody:melody.value, adapters:adapters.value});
            if (voice.value !== "caption") item.voice = voice.value;
            if (octave.value !== "0") item.octave = Number(octave.value);
            if (repeat.value === "all") item.repeat = true;
        };
    } else if (op === "break") {
        const bars = number("Bars", 2, 1, 16);
        read = () => { item.bars = bars.valueAsNumber; };
    } else if (op === "move") {
        const before = number("Before bar", 1, 1, song.bars.length + 1);
        read = () => { item.before = before.valueAsNumber; };
    } else {
        const lines = field("Extra lyrics", element("textarea"));
        const seconds = number("Extra seconds", 12, 1, 120);
        read = () => Object.assign(item, {start:0, end:song.seconds, lyrics:lines.value, seconds:seconds.valueAsNumber});
    }
    const buttons = element("div", "aceflash-t-foot");
    const back = element("button", "", "Cancel");
    back.type = "button";
    back.onclick = close;
    const add = element("button", "aceflash-t-go", "Add edit");
    buttons.append(element("span","aceflash-t-grow"), back, add);
    form.append(buttons);
    form.onsubmit = (event) => {
        event.preventDefault();
        read();
        close();
        apply();
    };
    form.elements[0].focus();
}

export function takeLabel(take, best) {
    const parts = [take.id === best ? "Suggested" : "Take", "seed " + take.seed,
        "join " + take.gap_db + " dB"];
    for (const name of ["notes","words"]) {
        if (take[name] != null) parts.push(name + " " + Math.round(100 * take[name]) + "%");
    }
    if (take.vocal_notes != null && take.notes == null) parts.push(take.vocal_notes + " vocal notes");
    if (take.bpm) parts.push(take.bpm + " BPM");
    if (take.confirmed === false) {
        parts.push("ASR could not confirm the new words.");
    }
    if (take.heard) parts.push(take.heard);
    return parts.join(" \u00b7 ");
}

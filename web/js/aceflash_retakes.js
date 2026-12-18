import { element, frame, setWidgetValue } from "./aceflash_controls.js";
import { openScoreFor } from "./aceflash_score.js";
import { describeSelection, lyricLines } from "./aceflash_editlist.js";

export const MODES = [
    ["retake", "Retake", "Rewrite the selection. Original audio stays intact on both sides."],
    ["words", "New words", "Click a lyric line on the right. Shift-click to extend."],
    ["replace_word", "Replace word", "Experimental. Select one sung line (0.8 to 15 s), including the surrounding words. Works on imported audio."],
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
        if (track.draft?.reuse != null) item.reuse = track.draft.reuse;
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
    panel.append(element("h3", "", name + " - " + (op === "continue" ? "End of recording" : describeSelection(selection, op === "replace_word"))),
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
    if (op === "replace_word") {
        const before = field("Original line", element("input"));
        const after = field("New line", element("input"));
        const caption = field("Style (optional)", element("input"));
        const rows = lyricLines(song.lyrics || "", song.words || []).filter(row =>
            row.cues.some(c => c.from < item.end && c.to > item.start));
        if (rows.length === 1) before.value = after.value = rows[0].line.trim();
        before.required = after.required = true;
        before.maxLength = after.maxLength = caption.maxLength = 1024;
        before.placeholder = "What the singer sings now";
        after.placeholder = "Repeat this line changing one word";
        caption.value = (song.caption || "").replace(/\s+/g, " ").slice(0, 1024);
        caption.placeholder = "Language and style, e.g. Russian ska rock";
        const context = field("Nearby lyrics (optional)", element("textarea"));
        context.maxLength = 4096;
        context.placeholder = "Include the original line once, with the lines sung before and after it.";
        if (before.value && song.seconds <= 30 && song.lyrics.length <= 4096 &&
            song.lyrics.split(/\r?\n/).filter(v => v === before.value).length === 1) context.value = song.lyrics;
        const score = combo("Melody", [["yes", "Follow score (SheetSage2)"], ["no", "Without score"]]);
        const lead = number("Lead-in (ms)", 400, 0, 600);
        form.append(element("p", "aceflash-t-dim", "Reduce lead-in if the previous word changes. The first run may download Flash encoders (1.73 GiB), Qwen3 ForcedAligner and the optional score model."));
        const tokens = text => text.toLowerCase().split(/\s+/).map(w => w.replace(/[^\p{L}\p{N}']/gu, "")).filter(Boolean);
        before.oninput = after.oninput = context.oninput = () => {
            after.setCustomValidity("");
            context.setCustomValidity("");
        };
        read = () => {
            const a = tokens(before.value), b = tokens(after.value);
            if (a.length < 2 || a.length > 64 || a.length !== b.length || a.filter((v, i) => v !== b[i]).length !== 1) {
                after.setCustomValidity("Change one word and keep the rest of the line the same.");
                after.reportValidity();
                return false;
            }
            Object.assign(item, {before:before.value.trim(), after:after.value.trim(), caption:caption.value.trim(),
                score:score.value === "yes", lead_ms:lead.valueAsNumber});
            if (context.value.trim()) {
                if (context.value.trim().split("\n").filter(v => v === item.before).length !== 1) {
                    context.setCustomValidity("Include the original line exactly once, on its own line.");
                    context.reportValidity();
                    return false;
                }
                item.context = context.value.trim();
            }
        };
    } else if (op === "style") {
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
        if (read() === false) return;
        close();
        apply();
    };
    form.elements[0].focus();
}

export function takeLabel(take, best) {
    const check = take.confirmed === false;
    const parts = [check ? "Check words" : take.id === best ? "Suggested" : "Take"];
    if (take.reused_from != null) parts.push("Voice from " + take.reused_from.toFixed(2) + " s");
    else parts.push("seed " + take.seed, "join " + take.gap_db + " dB");
    if (take.word_start != null) {
        parts.push(take.word_start.toFixed(2) + " to " + take.word_end.toFixed(2) + " s");
        if (!take.donor_timed) parts.push("Source timing only");
    }
    for (const name of ["notes","words"]) {
        if (check && name === "words") continue;
        if (take[name] != null) parts.push(name + " " + Math.round(100 * take[name]) + "%");
    }
    if (take.vocal_notes != null && take.notes == null) parts.push(take.vocal_notes + " vocal notes");
    if (take.bpm) parts.push(take.bpm + " BPM");
    if (check) {
        parts.push(take.old_words === 1 ? "ASR heard the original words." : "ASR could not confirm the new words.");
    }
    if (take.heard) parts.push(take.heard);
    return parts.join(" \u00b7 ");
}

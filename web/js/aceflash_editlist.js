import { clock } from "./aceflash_roll.js";
export const GAIN_DB = [-24, 12];

export const NORMALIZE_PEAK_DB = -1;

export function barCount(grid) {
    const lines = grid && Array.isArray(grid.bars) ? grid.bars : [];
    return Math.max(0, lines.length - 1);
}

export function lineAt(grid, bar) {
    const lines = grid && Array.isArray(grid.bars) ? grid.bars : [];
    if (!lines.length) return 0;
    const at = Math.max(0, Math.min(lines.length - 1, Math.round(bar)));
    return lines[at];
}

export function nearestIn(values, second) {
    let best = -1;
    let gap = Infinity;
    for (let index = 0; index < values.length; index += 1) {
        const away = Math.abs(values[index] - second);
        if (away < gap) {
            gap = away;
            best = index;
        }
    }
    return best;
}

export function barAt(grid, second) {
    const lines = grid && Array.isArray(grid.bars) ? grid.bars : [];
    let found = 0;
    for (let index = 0; index < lines.length - 1; index += 1) {
        if (lines[index] <= second) found = index;
    }
    return found;
}

export function snapped(grid, second, toBeats) {
    if (!grid) return { second, bar: null };
    const lines = toBeats ? grid.beats || [] : grid.bars || [];
    const at = nearestIn(lines, second);
    if (at < 0) return { second, bar: null };
    return { second: lines[at], bar: toBeats ? null : at };
}

export function selectSeconds(from, to) {
    return { from: Math.min(from, to), to: Math.max(from, to), first: null, stop: null };
}

export function selectBars(grid, first, stop) {
    const count = barCount(grid);
    if (!count) return null;
    const low = Math.max(0, Math.min(count - 1, Math.min(first, stop)));
    const high = Math.max(low + 1, Math.min(count, Math.max(first, stop)));
    return { from: lineAt(grid, low), to: lineAt(grid, high), first: low, stop: high };
}

export function selectionBetween(grid, from, to, toBeats) {
    if (!grid || toBeats) {
        const low = snapped(grid, Math.min(from, to), true);
        const high = snapped(grid, Math.max(from, to), true);
        if (low.second === high.second) return null;
        return selectSeconds(low.second, high.second);
    }
    const low = snapped(grid, Math.min(from, to), false);
    const high = snapped(grid, Math.max(from, to), false);
    return selectBars(grid, low.bar, high.bar === low.bar ? low.bar + 1 : high.bar);
}

export function sectionsBetween(grid, from, to) {
    const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
    return sections.filter((section) => section.end > from + 0.001 && section.start < to - 0.001);
}

export function sectionAt(grid, second) {
    const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
    let found = null;
    for (const section of sections) {
        if (section.start <= second) found = section;
    }
    return found || sections[0] || null;
}

export function spanText(from, to, precise = false) {
    const time = (second) => {
        if (!precise) return clock(second);
        const milliseconds = Math.max(0, Math.round(second * 1000));
        return clock(milliseconds / 1000) + "." + String(milliseconds % 1000).padStart(3, "0");
    };
    return time(from) + "-" + time(to);
}

export function barsText(first, stop) {
    return stop - first === 1 ? "bar " + (first + 1) : "bars " + (first + 1) + "-" + stop;
}

export function describeSelection(selection, precise = false) {
    if (!selection) return "";
    const when = spanText(selection.from, selection.to, precise);
    if (selection.first === null) return when;
    return barsText(selection.first, selection.stop) + ", " + when;
}

export function describeAudioEdit(op, seconds, db) {
    const at = " at " + spanText(...seconds, true);
    if (op === "mute") return "Mute" + at;
    if (op === "gain") {
        const level = db === null ? "Mute" : "Gain " + (db > 0 ? "+" : "") + db + " dB";
        return level + at;
    }
    if (op === "normalize_peak") return "Normalize peak to " + (db ?? NORMALIZE_PEAK_DB) + " dBFS" + at;
    return (op === "fade_in" ? "Fade in" : "Fade out") + at;
}


export const LOCAL = {retake:"Retake", words:"New words", replace_word:"Replace word", notes:"Notes", style:"Style",
    continue:"Go on", break:"Break", move:"Move"};
export const STRUCTURAL = ["move", "continue", "break"];

export const AUDIO_EDITS = ["gain", "mute", "fade_in", "fade_out", "normalize_peak"];

export function describeEdit(item, index) {
    if (Object.hasOwn(LOCAL, item.op)) {
        let name = LOCAL[item.op];
        if (item.op === "replace_word") name += item.score ? " with score" : " without score";
        if (item.op === "style") {
            if (item.voice === "female" || item.voice === "male") name += ", " + item.voice + " vocals";
            if (item.octave) name += item.octave < 0 ? ", octave down" : ", octave up";
        }
        const at = item.op === "continue" ? " +" + item.seconds + " s"
            : item.op === "break" ? " +" + item.bars + " bars at " + clock(item.start)
            : item.op === "words" && item.start == null ? " (auto timing)"
            : " " + spanText(item.start, item.end, true);
        return (index + 1) + ". " + name + at + (item.op === "move" ? " before bar " + item.before : " / seed " + item.seed);
    }
    const span = [item.start, item.end];
    const label = item.op === "cut" ? "Cut " + spanText(...span, true)
        : describeAudioEdit(item.op, span, item.db);
    return (index + 1) + ". " + label;
}

export function readEdits(text) {
    if (!text) return { edits: [], song: "" };
    try {
        const { song, items, take } = JSON.parse(text);
        if (typeof song === "string" && Array.isArray(items) && items.every(e =>
            (e?.op === "cut" || Object.hasOwn(LOCAL, e?.op) || AUDIO_EDITS.includes(e?.op)) &&
            ((e.op === "words" && !("start" in e) && !("end" in e)) ||
                (Number.isFinite(e.start) && Number.isFinite(e.end))))) return { song, edits: items, take };
    } catch (error) {
        console.warn("[ACE Flash] Invalid edit list", error);
    }
    return { edits: [], song: "", error: "Cannot read these edits. Reset the track to start again." };
}

export function writeEdits(items, song, take) {
    return JSON.stringify({song, items, take});
}

export function gridFor(record, pickup = false) {
    if (!record.bars.length) return null;
    const bars = record.bars.map(b => b[pickup ? 2 : 0]);
    bars.push(record.seconds);
    const sections = [];
    const beats = [];
    for (let i = 0; i < record.bars.length; i++) {
        const [, label,,, count, measured] = record.bars[i];
        const name = label || "Music";
        if (!i || sections.at(-1).name !== name) {
            sections.push({ name, start:bars[i], bar:i, bars:0 });
        }
        const section = sections.at(-1);
        section.end = bars[i+1];
        section.bars++;
        if (measured?.length) {
            beats.push(...measured);
            continue;
        }
        for (let j = 0; j < (count || 1); j++) {
            beats.push(bars[i] + (bars[i+1] - bars[i]) * j / (count || 1));
        }
    }
    beats.push(record.seconds);
    return { bars, sections, beats };
}

export function sourceSpan(selection, rendered) {
    const cuts = rendered.filter(e => e.op === "cut").sort((a,b) => a.start-b.start);
    const lift = (t, end) => {
        for (const cut of cuts) {
            if (t < cut.start || (end && t === cut.start)) break;
            t += cut.end - cut.start;
        }
        return t;
    };
    return [lift(selection.from, false), lift(selection.to, true)];
}

export function renderedSpan(item, edits) {
    const cuts = edits.filter(e => e.op === "cut");
    const shift = t => t - cuts.reduce((sum,c) => sum + Math.max(0, Math.min(t,c.end)-c.start), 0);
    return [shift(item.start), shift(item.end)];
}

export function seamLoop(song, take, report, edited, edge) {
    const item = take?.operations?.at(-1);
    if (!Number.isFinite(item?.start) || !Number.isFinite(item.end)) return null;
    const total = (edited ? take : song).seconds;
    if (!(total > 0)) return null;
    let span = [item.start, item.end];
    if (item.op === "continue") {
        span = [song.seconds, song.seconds];
    } else if (item.op === "break") {
        span = [item.start, item.start + (edited ? take.seconds - song.seconds : 0)];
    } else if (item.op === "move" && edited) {
        const target = song.bars[item.before - 1]?.[0] ?? song.seconds;
        const length = item.end - item.start;
        const start = target > item.end ? target - length : target;
        span = [start, start + length];
    } else if (item.op === "words" && Number.isFinite(report?.word_start)
               && report.word_end > report.word_start) {
        span = [report.word_start, report.word_end];
    } else if (edited) {
        span = renderedSpan(item, take.operations);
    }
    const anchor = Math.max(0, Math.min(total, span[edge]));
    const from = Math.max(0, Math.min(total - 8, anchor - 4));
    return {edge, anchor, from, to:Math.min(total, from + 8)};
}

export function remainingEdits(edits, done, rate) {
    const pending = edits.slice(done.length);
    const cuts = done.filter(e => e.op === "cut");
    if (!cuts.length || !pending.length) return pending;
    const frame = t => {
        const sample = t * rate;
        const low = Math.floor(sample);
        return sample - low === 0.5 && low % 2 === 0 ? low : Math.round(sample);
    };
    const frames = e => ({op:e.op, start:frame(e.start), end:frame(e.end)});
    const removed = cuts.map(frames);
    const result = [];
    for (const edit of pending) {
        const [start, end] = renderedSpan(frames(edit), removed);
        if (start >= end) return null;
        result.push({...edit, start:start / rate, end:end / rate});
    }
    return result;
}

export function timedSections(rows, grid) {
    const sections = grid?.sections || [];
    if (sections.length < 2 || rows.some(row => !row.tag && row.line.trim() && !row.cues.length)) return null;
    const starts = new Map();
    let active = -1;
    for (const [index, {cues}] of rows.entries()) {
        if (!cues.length) continue;
        const from = cues[0].from;
        const middle = cues[Math.floor(cues.length / 2)];
        const at = Math.max(from + 1.2, (middle.from + middle.to) / 2);
        const next = sections.findLastIndex(section => section.start <= at);
        if (next > active) {
            active = next;
            starts.set(index, sections[next]);
        }
    }
    return starts.size ? starts : null;
}

export function lyricLines(text, timed) {
    const lines = text.split("\n").map(line => ({line, tag: line.trim().startsWith("["), cues: []}));
    const letters = /[\p{L}\p{N}]/gu;
    const offsets = [];
    let plain = "";
    for (const row of lines) {
        if (row.tag) continue;
        for (const match of row.line.toLowerCase().matchAll(letters)) {
            const end = match.index + match[0].length;
            offsets[plain.length] = {row, start: match.index, end};
            plain += match[0];
        }
    }
    let seek = 0;
    for (const [from, to, word] of timed) {
        const part = (word.toLowerCase().match(letters) || []).join("");
        if (!part) continue;
        const pos = plain.indexOf(part, seek);
        if (pos < 0) continue;
        const first = offsets[pos];
        const last = offsets[pos + part.length - [...part].at(-1).length];
        if (!first || first.row !== last?.row) continue;
        first.row.cues.push({from, to, start: first.start, end: last.end});
        seek = pos + part.length;
    }
    return lines;
}

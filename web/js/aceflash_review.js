import { confirmed, element, frame, installStyle, setWidgetValue, warned, widgetNamed } from "./aceflash_controls.js";
import { attachMark, sourceLyrics } from "./aceflash_roll.js";

const STYLE = `
.aceflash-panel.aceflash-review { height: min(740px, calc(100vh - 32px)); container-type: inline-size; }
.aceflash-review .aceflash-title { padding-right: 36px; }
.aceflash-review .aceflash-card { margin: 0; min-height: 0; overflow: auto; }
.aceflash-review-grid { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) 260px;
    grid-template-rows: minmax(0, 1fr); gap: 12px; }
.aceflash-review-body { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 15px; line-height: 1.95; }
.aceflash-review-tag { font-size: 13px; font-weight: 600; }
.aceflash-review-bar { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center;
    font-size: 12px; margin: 0 0 12px; }
.aceflash-review .high { --flag: #e78378; }
.aceflash-review .medium { --flag: #e6b151; }
.aceflash-review .low { --flag: #68aee7; }
.aceflash-review .changed { --flag: #54b693; }
.aceflash-review-dot::before { content: ''; display: inline-block; width: 9px; height: 9px;
    margin-right: 6px; border-radius: 50%; background: var(--flag); }
.aceflash-review button.aceflash-review-word { padding: 0 3px; margin: 0; font: inherit; line-height: 1.5;
    color: inherit; border: 0; border-radius: 4px; background: color-mix(in srgb, var(--flag) 20%, transparent);
    box-shadow: inset 0 -2px var(--flag); overflow-wrap: anywhere; }
.aceflash-review-word[aria-pressed=true], .aceflash-review-word:hover { outline: 1px solid var(--flag); }
.aceflash-review-nav { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.aceflash-review-current { font-size: 19px; font-weight: 600; margin: 15px 0 4px; overflow-wrap: anywhere; }
.aceflash-review-options { display: grid; gap: 6px; margin-top: 14px; }
.aceflash-review-options button { font-size: 14px; text-align: left; padding: 7px 10px; overflow-wrap: anywhere; }
.aceflash-review-options button[aria-pressed=true] { border-color: #4a93ee; background: #3b7dd829; }
.aceflash-review-options button[aria-pressed=true]::after { content: '\\2713'; float: right; }
.aceflash-review-options .aceflash-review-own { min-width: 0; flex: 1 1 100%; padding: 7px 10px; }
.aceflash-review .aceflash-foot { flex-wrap: wrap; }
.aceflash-review .aceflash-hint { font-size: 12px; }
.aceflash-review .aceflash-foot .aceflash-hint { flex: 1; }
@container (max-width: 630px) {
    .aceflash-review-grid { grid-template-columns: 1fr; grid-template-rows: minmax(0, 1fr) minmax(0, 40%); }
    .aceflash-review-current { font-size: 15px; margin: 4px 0 0; }
    .aceflash-review-options { display: flex; flex-wrap: wrap; margin-top: 6px; }
    .aceflash-review-options button { flex: 1 1 auto; padding: 4px 8px; }
}
`;

const wire = (node) => node.inputs?.find(i => i.name === "lyrics")?.link ?? null;

export function restoreReview(data) {
    if (data?.link !== null || typeof data.text !== "string" || typeof data.track !== "string"
        || !Array.isArray(data.items) || !Array.isArray(data.saved) || data.items.length !== data.saved.length
        || !data.saved.every(v => typeof v === "string")
        || !data.items.every(item => Number.isInteger(item?.start) && Number.isInteger(item.end)
            && item.end > item.start && typeof item.word === "string"
            && ["high", "medium", "low"].includes(item.confidence)
            && Array.isArray(item.choices) && item.choices.every(v => typeof v === "string"))) return null;
    return { ...data };
}

export function receiveReview(node, message) {
    const data = message?.aceflash_lyrics_review?.[0];
    node.__aceflashReview = data && node.__aceflashTrack ? {
        ...data, track: node.__aceflashTrack, link: wire(node), saved: data.items.map(item => item.word),
    } : null;
}

function button(text, action) {
    const made = element("button", "", text);
    made.type = "button";
    made.onclick = action;
    return made;
}

export function openReview(node, tagColor) {
    const review = node.__aceflashReview;
    if (!review) {
        return warned("Turn on lyrics_auto_recognition and run Transcribe on a recording with vocals.",
            { title: "No lyrics to review yet" });
    }
    const { items, track, text } = review;
    const letters = Array.from(text);
    const parts = [];
    let cursor = 0;
    for (const { start, end, word } of items) {
        if (start < cursor || letters.slice(start, end).join("") !== word) {
            return warned("These suggestions do not match the lyrics. Run Transcribe again.");
        }
        parts.push(letters.slice(cursor, start).join(""));
        cursor = end;
    }
    parts.push(letters.slice(cursor).join(""));
    const join = values => parts.map((part, i) => part + (values[i] ?? "")).join("");
    const source = () => sourceLyrics(node, widgetNamed(node, "lyrics")?.value);
    const wired = review.link !== null;
    if (!wired && source().shown === text) review.saved = items.map(item => item.word);
    const original = join(review.saved);
    const stale = () => node.__aceflashReview !== review || node.__aceflashTrack !== track
        || wire(node) !== review.link || (!wired && source().shown !== original);
    const outdated = () => warned("The lyrics or recording changed. Run Transcribe again for a new review.",
        { title: "Suggestions are out of date" });
    if (stale()) return outdated();

    installStyle("aceflash-review-style", STYLE);
    const { panel, handle, close } = frame({ sticky: true, size: "review" });
    panel.classList.add("aceflash-review");
    panel.setAttribute("aria-label", "Review lyrics");
    panel.append(element("h3", "aceflash-title", "Review lyrics \u2014 " + (node.title || "ACE Flash Transcribe")),
        element("p", "aceflash-sub", "Choose a highlighted word to see alternatives. Only Apply changes the node."));
    const legend = element("div", "aceflash-review-bar");
    legend.append(element("span", "aceflash-hint", "Model confidence that a word is wrong"));
    for (const [level, label] of [["high", "High"], ["medium", "Medium"], ["low", "Low"], ["changed", "Changed"]]) {
        legend.append(element("span", "aceflash-review-dot " + level, label));
    }
    const grid = element("div", "aceflash-review-grid");
    const body = element("div", "aceflash-card aceflash-review-body");
    const side = element("div", "aceflash-card");
    const foot = element("div", "aceflash-foot");
    const status = element("span", "aceflash-hint");
    status.setAttribute("role", "status");
    const apply = button(wired ? "Disconnect & Apply" : "Apply", save);
    apply.className = "aceflash-go";
    const values = [...review.saved];
    const dirty = () => values.some((v, i) => v !== review.saved[i]);
    const undo = button("Reset changes", () => {
        values.splice(0, values.length, ...review.saved);
        refresh();
    });
    handle.onEscape = cancel;
    foot.append(status, undo, button("Cancel", cancel), apply);
    grid.append(body, side);
    panel.append(legend, grid, foot);
    const marks = [];
    let index = 0;
    for (const [i, part] of parts.entries()) {
        for (const fragment of part.split(/(\[[^\]\n]*\])/)) {
            if (!fragment.startsWith("[") || !fragment.endsWith("]")) {
                body.append(fragment);
                continue;
            }
            const tag = element("span", "aceflash-review-tag", fragment);
            tag.style.color = tagColor(fragment.slice(1, -1).split(" ")[0]);
            body.append(tag);
        }
        if (i === items.length) break;
        const mark = button(values[i], () => select(i));
        marks.push(mark);
        body.append(mark);
    }
    const nav = element("div", "aceflash-review-nav");
    const position = element("span", "aceflash-hint");
    const prev = button("\u2190", () => select(index - 1));
    const next = button("\u2192", () => select(index + 1));
    prev.setAttribute("aria-label", "Previous word");
    next.setAttribute("aria-label", "Next word");
    nav.append(prev, position, next);
    const details = element("div");
    if (items.length) side.append(nav, details);
    if (review.incomplete || !items.length) {
        side.append(element("p", "aceflash-hint", review.incomplete
            ? "The model could not finish this review. Some words may be unchecked."
            : "The model suggested no replacements. You can still change any line in Edit lyrics."));
    }
    if (wired) side.append(element("p", "aceflash-hint",
        "Applying your choices disconnects the lyrics input and keeps this text on Transcribe."));
    refresh();
    marks[0]?.scrollIntoView({ block: "nearest" });
    panel.focus({ preventScroll: true });

    function select(i) {
        index = i;
        refresh();
        marks[index].scrollIntoView({ block: "nearest" });
    }

    function paintWords() {
        const count = values.filter((v, i) => v !== items[i].word).length;
        status.textContent = count + " changed";
        undo.disabled = apply.disabled = !dirty();
        if (!items.length) return;
        marks.forEach((mark, i) => {
            const item = items[i];
            mark.textContent = values[i];
            mark.className = "aceflash-review-word " + (values[i] === item.word ? item.confidence : "changed");
            mark.title = item.confidence + " confidence of a mishearing";
            mark.setAttribute("aria-pressed", String(i === index));
        });
    }

    function refresh() {
        paintWords();
        if (!items.length) return;
        const item = items[index];
        position.textContent = "Word " + (index + 1) + " of " + items.length;
        prev.disabled = index === 0;
        next.disabled = index === items.length - 1;
        const options = element("div", "aceflash-review-options");
        details.replaceChildren(element("div", "aceflash-review-current", item.word),
            element("span", "aceflash-hint aceflash-review-dot " + item.confidence,
                item.confidence + " confidence of a mishearing"), options);
        for (const value of [item.word, ...item.choices]) {
            const choice = button(value === item.word ? "Keep \u201c" + value + "\u201d" : value, () => {
                values[index] = value;
                refresh();
                details.querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
            });
            choice.setAttribute("aria-pressed", String(values[index] === value));
            options.append(choice);
        }
        const own = element("input", "aceflash-review-own");
        own.type = "text";
        own.maxLength = 64;
        own.placeholder = "Your own wording";
        own.setAttribute("aria-label", own.placeholder);
        if (values[index] !== item.word && !item.choices.includes(values[index])) own.value = values[index];
        own.oninput = () => {
            values[index] = own.value.trim() || item.word;
            paintWords();
            [item.word, ...item.choices].forEach((word, i) => {
                options.children[i].setAttribute("aria-pressed", String(values[index] === word));
            });
        };
        options.append(own);
    }

    async function cancel() {
        if (!dirty() || await confirmed("Your choices have not been applied.",
            { title: "Discard these changes?", ok: "Discard", cancel: "Keep reviewing", danger: true })) close();
    }

    async function save() {
        if (!dirty()) return;
        if (stale()) return outdated();
        if (wired && !(await confirmed("The source node keeps its text. Transcribe will use your edited copy.",
            { title: "Disconnect the lyrics input?", ok: "Disconnect & Apply" }))) return;
        if (!wired && source().other && !(await confirmed("This replaces the edit saved for another recording.",
            { title: "Replace the saved lyrics?", ok: "Replace" }))) return;
        if (stale() || !widgetNamed(node, "lyrics")) return outdated();
        if (wired) {
            node.disconnectInput(node.inputs.findIndex(i => i.name === "lyrics"));
            if (wire(node) !== null) return warned("Could not disconnect the lyrics input.");
            review.link = null;
        }
        review.saved = [...values];
        setWidgetValue(node, "lyrics", attachMark(join(values), track));
        close();
    }
}

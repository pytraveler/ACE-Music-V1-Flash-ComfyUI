import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { buttonRow, element, panelWidget, setWidgetValue, widgetNamed } from "./aceflash_controls.js";
import { openSongs, request } from "./aceflash_songs.js";

const RATE = 48000;

async function send(token, action, fields = {}) {
    const reply = await api.fetchApi("/ace-flash/stream", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token, action, ...fields }),
    });
    if (!reply.ok) throw Error((await reply.json()).error || "Stream unavailable");
    return reply;
}

// Schedule absolute sample ranges, with at most two seconds queued ahead.
// Once the final WAV is ready the same cursor reads the master, without restarting.
function install(node) {
    let stream, player, timer;
    const label = element("div", "aceflash-stream", "Start acemusic, then run this node.");
    label.style.cssText = "font:12px system-ui;color:var(--input-text,#ddd);overflow:hidden;white-space:nowrap;text-overflow:ellipsis";
    const say = text => { label.title = label.textContent = text; };
    const value = name => widgetNamed(node, name)?.value;

    function choose() {
        openSongs(node, value("song_key"), false, async row => {
            setWidgetValue(node, "song_key", row.key);
            if (value("mode") === "generate") setWidgetValue(node, "mode", "retake audio");
            if (value("mode") === "retake score") {
                try {
                    const { song } = await request("open", row.key);
                    if (value("song_key") !== row.key) return;
                    setWidgetValue(node, "score_abc", song.score_abc || "");
                    say(song.score_abc ? "Trim the ABC after the last bar to keep." : "This session has no score.");
                } catch (error) { say(error.message); }
            } else {
                say("Source " + row.key.slice(0, 8) + "  \u00b7  " + row.seconds.toFixed(2) + " s");
            }
        }, gone => {
            if (gone.includes(value("song_key"))) setWidgetValue(node, "song_key", "");
        }, true);
    }

    function stop() {
        clearTimeout(timer);
        player?.context.close().catch(() => {});
        player = null;
        play.textContent = "Listen";
    }

    async function pump(p) {
        if (p !== player) return;
        const { context } = p;
        const { token, end, status } = stream;
        const start = p.cursor;
        const until = Math.min(end, start + RATE);
        try {
            if (until > start && p.next - context.currentTime < 1) {
                const response = await send(token, "pcm", { start, end: until });
                const raw = new Float32Array(await response.arrayBuffer());
                if (p !== player) return;
                if (raw.length !== 2 * (until - start)) throw Error("Truncated preview");
                const buffer = context.createBuffer(2, until - start, RATE);
                for (let channel = 0; channel < 2; channel++) {
                    const out = buffer.getChannelData(channel);
                    for (let i = 0; i < out.length; i++) out[i] = raw[i * 2 + channel];
                }
                const source = context.createBufferSource();
                source.buffer = buffer;
                source.connect(context.destination);
                const when = Math.max(p.next, context.currentTime + 0.03);
                source.start(when);
                p.next = when + buffer.duration;
                p.cursor = until;
            } else if (status === "complete" && start >= end && context.currentTime >= p.next) {
                stop();
                return;
            }
            timer = setTimeout(() => pump(p), 50);
        } catch (error) {
            if (p === player) {
                stop();
                say(error.message);
            }
        }
    }

    function listen() {
        if (player) return stop();
        if (!stream) return;
        const p = player = { context: new AudioContext(), cursor: 0, next: 0 };
        play.textContent = "Stop listening";
        p.context.resume().then(() => pump(p)).catch(error => {
            if (p === player) { stop(); say(error.message); }
        });
    }

    async function control() {
        pause.disabled = true;
        try {
            await send(stream.token, stream.status === "paused" ? "resume" : "pause");
        } catch (error) { say(error.message); }
    }

    const { buttons: [play, pause] } = buttonRow(node, "aceflash_stream_controls", [
        { label: "Listen", tooltip: "Play from the start as audio arrives.", onClick: listen },
        { label: "Pause", tooltip: "Pause or resume generation of this song.", onClick: control },
        { label: "Saved songs\u2026", tooltip: "Pick the source for a retake or cover.", onClick: choose },
    ]);
    play.disabled = pause.disabled = true;
    panelWidget(node, "aceflash_stream_status", label, () => 20);
    node.__aceStream = message => {
        if (message.token !== stream?.token || message.status === "ended") stop();
        stream = message;
        const { status, stage, end } = stream;
        pause.textContent = status === "paused" ? "Resume" : "Pause";
        pause.disabled = !["running", "paused"].includes(status);
        play.disabled = status === "ended";
        say([status, stage, (end / RATE).toFixed(2) + " s"].filter(Boolean).join(" \u00b7 "));
    };
    node.__aceStop = stop;
}

app.registerExtension({
    name: "aceflash.service",
    setup() {
        api.addEventListener("ace_music_flash.stream", ({detail}) => {
            app.graph?.getNodeById(detail.node)?.__aceStream?.(detail);
        });
    },
    beforeRegisterNodeDef(type, data) {
        if (data.name !== "AceFlashService") return;
        const { onNodeCreated, onRemoved } = type.prototype;
        type.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            install(this);
            return result;
        };
        type.prototype.onRemoved = function () {
            this.__aceStop?.();
            return onRemoved?.apply(this, arguments);
        };
    },
});

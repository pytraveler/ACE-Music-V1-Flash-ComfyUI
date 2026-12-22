import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "aceflash.save",
    loadedGraphNode(node) {
        if (node.type !== "AceFlashSaveSong") return;
        const peaks = node.widgets?.find((widget) => widget.name === "protect_peaks");
        if (peaks && typeof peaks.value !== "boolean") peaks.value = true;
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "AceFlashSaveSong" || !app.widgets?.AUDIO_UI) return;
        const fields = nodeData.input.optional;
        fields.audioUI ??= ["AUDIO_UI", {}];
    },
});

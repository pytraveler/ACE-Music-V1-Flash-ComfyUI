import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "aceflash.save",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "AceFlashSaveSong" || !app.widgets?.AUDIO_UI) return;
        const fields = nodeData.input.optional;
        fields.audioUI ??= ["AUDIO_UI", {}];
    },
});

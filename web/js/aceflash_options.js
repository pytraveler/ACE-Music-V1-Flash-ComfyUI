import { app } from "../../scripts/app.js";
import { buttonRow, setWidgetValue, warned, widgetNamed } from "./aceflash_controls.js";

function applyPreset(node, sampler, steps) {
    const values = { sampler, scheduler: "simple", steps, cfg: 1 };
    const locked = Object.keys(values).filter((name) =>
        !widgetNamed(node, name) || node.inputs?.some((input, slot) => input.name === name &&
            (node.isInputConnected ? node.isInputConnected(slot) : input.link != null)));
    if (locked.length) {
        warned("Set these values upstream or disconnect them before applying a preset: " + locked.join(", "),
               { title: "ACE Flash Options" });
        return;
    }
    node.graph?.beforeChange?.();
    try {
        for (const [name, value] of Object.entries(values)) setWidgetValue(node, name, value);
    } finally {
        node.graph?.afterChange?.();
    }
}

app.registerExtension({
    name: "aceflash.options",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "AceFlashOptions") return;
        const previous = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = previous?.apply(this, arguments);
            if (this.addDOMWidget && !widgetNamed(this, "aceflash_presets")) {
                buttonRow(this, "aceflash_presets", [
                    { label: "Default (AB3)", tooltip: "AB3, 15 steps, simple, CFG 1",
                      onClick: () => applyPreset(this, "ab3", 15) },
                    { label: "ACE (midpoint)", tooltip: "ACE Music app sampler settings. Midpoint, 16 steps, simple, CFG 1",
                      onClick: () => applyPreset(this, "midpoint", 16) },
                ]);
            }
            return result;
        };
    },
});

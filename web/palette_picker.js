import { app } from "../../scripts/app.js";

// AAP-64 palette. Must match palette_data.py.
const AAP_64 = [
    "#060608", "#141013", "#3b1725", "#73172d", "#b4202a", "#df3e23", "#fa6a0a", "#f9a31b",
    "#ffd541", "#fffc40", "#d6f264", "#9cdb43", "#59c135", "#14a02e", "#1a7a3e", "#24523b",
    "#122020", "#143464", "#285cc4", "#249fde", "#20d6c7", "#a6fcdb", "#ffffff", "#fef3c0",
    "#fad6b8", "#f5a097", "#e86a73", "#bc4a9b", "#793a80", "#403353", "#242234", "#221c1a",
    "#322b28", "#71413b", "#bb7547", "#dba463", "#f4d29c", "#dae0ea", "#b3b9d1", "#8b93af",
    "#6d758d", "#4a5462", "#333941", "#422433", "#5b3138", "#8e5252", "#ba756a", "#e9b5a3",
    "#e3e6ff", "#b9bffb", "#849be4", "#588dbe", "#477d85", "#23674e", "#328464", "#5daf8d",
    "#92dcba", "#cdf7e2", "#e4d2aa", "#c7b08b", "#a08662", "#796755", "#5a4e44", "#423934",
];

function isLightColor(hex) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return (r * 299 + g * 587 + b * 114) / 1000 > 140;
}

app.registerExtension({
    name: "PixelGrid.PalettePicker",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "PixelGrid_PalettePicker") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);

            const selectedWidget = this.widgets?.find((w) => w.name === "selected_colors");
            if (selectedWidget) {
                selectedWidget.computeSize = () => [0, -4];
                selectedWidget.hidden = true;
                if (selectedWidget.inputEl) {
                    selectedWidget.inputEl.style.display = "none";
                }
            }

            let selected = new Set();
            try {
                const initial = JSON.parse(selectedWidget?.value || "[]");
                if (Array.isArray(initial)) {
                    selected = new Set(initial.map((c) => String(c).toLowerCase()));
                }
            } catch (e) { /* ignore malformed stored value */ }

            const container = document.createElement("div");
            container.style.cssText = "display:flex;flex-direction:column;gap:4px;padding:2px;";

            const grid = document.createElement("div");
            grid.style.cssText = "display:grid;grid-template-columns:repeat(8,1fr);gap:3px;";

            const counter = document.createElement("div");
            counter.style.cssText = "font-size:11px;text-align:center;opacity:0.8;";

            const swatches = [];

            function updateCounter() {
                counter.textContent = selected.size === 1
                    ? "1 color selected"
                    : selected.size + " colors selected";
            }

            function writeWidget() {
                if (selectedWidget) {
                    selectedWidget.value = JSON.stringify([...selected]);
                }
            }

            function paintSwatch(swatch, color) {
                const isSelected = selected.has(color);
                swatch.style.outline = isSelected
                    ? "2px solid var(--fg-color)"
                    : "1px solid rgba(128,128,128,0.25)";
                swatch.style.outlineOffset = isSelected ? "1px" : "0";

                let check = swatch.querySelector(".palette-check");
                if (isSelected && !check) {
                    check = document.createElement("span");
                    check.className = "palette-check";
                    check.textContent = "✓";
                    const light = isLightColor(color);
                    check.style.cssText =
                        "position:absolute;inset:0;display:flex;align-items:center;" +
                        "justify-content:center;font-size:11px;font-weight:bold;" +
                        "color:" + (light ? "#000" : "#fff") + ";" +
                        "text-shadow:0 0 3px " + (light ? "rgba(255,255,255,0.9)" : "rgba(0,0,0,0.9)") + ";";
                    swatch.appendChild(check);
                } else if (!isSelected && check) {
                    check.remove();
                }
            }

            for (const color of AAP_64) {
                const swatch = document.createElement("div");
                swatch.style.cssText =
                    "position:relative;width:100%;aspect-ratio:1;" +
                    "background:" + color + ";cursor:pointer;border-radius:2px;";
                swatch.title = color;
                paintSwatch(swatch, color);
                swatch.addEventListener("click", () => {
                    if (selected.has(color)) {
                        selected.delete(color);
                    } else {
                        selected.add(color);
                    }
                    paintSwatch(swatch, color);
                    updateCounter();
                    writeWidget();
                });
                swatches.push({ el: swatch, color });
                grid.appendChild(swatch);
            }

            container.appendChild(grid);
            container.appendChild(counter);
            updateCounter();

            this.addDOMWidget("palette_grid", "paletteGrid", container, {
                getValue() {
                    return JSON.stringify([...selected]);
                },
                setValue(v) {
                    try {
                        const arr = JSON.parse(v);
                        selected = new Set(
                            Array.isArray(arr) ? arr.map((c) => String(c).toLowerCase()) : []
                        );
                    } catch (e) {
                        selected = new Set();
                    }
                    for (const { el, color } of swatches) {
                        paintSwatch(el, color);
                    }
                    updateCounter();
                    writeWidget();
                },
            });

            // Restore selection when a workflow is loaded
            const onConfigure = this.onConfigure;
            this.onConfigure = function () {
                const r = onConfigure?.apply(this, arguments);
                const w = this.widgets?.find((x) => x.name === "selected_colors");
                if (w) {
                    try {
                        const arr = JSON.parse(w.value || "[]");
                        selected = new Set(
                            Array.isArray(arr) ? arr.map((c) => String(c).toLowerCase()) : []
                        );
                    } catch (e) {
                        selected = new Set();
                    }
                    for (const { el, color } of swatches) {
                        paintSwatch(el, color);
                    }
                    updateCounter();
                }
                return r;
            };

            writeWidget();

            return result;
        };
    },
});

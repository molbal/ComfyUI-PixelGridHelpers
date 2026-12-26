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

const GRID_COLUMNS = 16;

function isLightColor(hex) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return (r * 299 + g * 587 + b * 114) / 1000 > 140;
}

function darken(hex, factor) {
    const r = Math.floor(parseInt(hex.slice(1, 3), 16) * factor);
    const g = Math.floor(parseInt(hex.slice(3, 5), 16) * factor);
    const b = Math.floor(parseInt(hex.slice(5, 7), 16) * factor);
    return `rgb(${r},${g},${b})`;
}

const STYLE_ID = "pixelgrid-palette-picker-styles";
const CSS = `
.pg-swatch {
    position: relative;
    border: none;
    background: transparent;
    padding: 0;
    cursor: pointer;
    width: 100%;
    aspect-ratio: 1;
    -webkit-tap-highlight-color: transparent;
}
.pg-swatch .pg-shadow {
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    border-radius: 4px;
    background: rgba(0, 0, 0, 0.4);
    filter: blur(2px);
    transform: translateY(2px);
    transition: transform 600ms cubic-bezier(.3, .7, .4, 1);
    will-change: transform;
}
.pg-swatch .pg-edge {
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    border-radius: 4px;
}
.pg-swatch .pg-front {
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    width: 100%; height: 100%;
    border-radius: 4px;
    transform: translateY(-4px);
    transition: transform 600ms cubic-bezier(.3, .7, .4, 1);
    will-change: transform;
}
.pg-swatch:hover .pg-front {
    transform: translateY(-6px);
    transition: transform 250ms cubic-bezier(.3, .7, .4, 1.5);
}
.pg-swatch:hover .pg-shadow {
    transform: translateY(4px);
    transition: transform 250ms cubic-bezier(.3, .7, .4, 1.5);
}
.pg-swatch:active .pg-front {
    transform: translateY(-2px);
    transition: transform 34ms;
}
.pg-swatch:active .pg-shadow {
    transform: translateY(1px);
    transition: transform 34ms;
}
.pg-swatch.pg-selected .pg-front {
    transform: translateY(-2px);
    box-shadow: inset 0 0 0 2px var(--fg-color, #fff);
}
.pg-swatch.pg-selected:hover .pg-front {
    transform: translateY(-4px);
}
.pg-swatch.pg-selected:active .pg-front {
    transform: translateY(-1px);
    transition: transform 34ms;
}
.pg-swatch .pg-check {
    font-size: 10px;
    font-weight: bold;
    line-height: 1;
    pointer-events: none;
    user-select: none;
}
.pg-swatch .pg-tooltip {
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    transform: translateX(-50%) translateY(2px);
    background: var(--comfy-menu-bg, #1a1a1a);
    color: var(--fg-color, #ddd);
    border: 1px solid var(--border-color, #555);
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-family: monospace;
    white-space: nowrap;
    opacity: 0;
    pointer-events: none;
    transition: opacity 120ms ease, transform 120ms ease;
    z-index: 9999;
}
.pg-swatch:hover .pg-tooltip {
    opacity: 1;
    transform: translateX(-50%) translateY(0);
    transition-delay: 400ms;
}
.pg-swatch.pg-tip-below .pg-tooltip {
    bottom: auto;
    top: calc(100% + 8px);
}
.pg-prompt-toggle {
    font-size: 11px;
    cursor: pointer;
    opacity: 0.7;
    padding: 2px 0;
    user-select: none;
    text-align: left;
}
.pg-prompt-toggle:hover {
    opacity: 1;
}
`;

function injectStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = CSS;
    document.head.appendChild(style);
}

app.registerExtension({
    name: "PixelGrid.PalettePicker",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "PixelGrid_PalettePicker") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const node = this;

            injectStyles();

            // Hide the selected_colors widget — it only carries data
            const selectedWidget = node.widgets?.find((w) => w.name === "selected_colors");
            if (selectedWidget) {
                selectedWidget.computeSize = () => [0, -4];
                selectedWidget.hidden = true;
                if (selectedWidget.inputEl) {
                    selectedWidget.inputEl.style.display = "none";
                }
            }

            // Collapse the positive_prompt widget by default, with a toggle
            const promptWidget = node.widgets?.find((w) => w.name === "positive_prompt");
            let promptExpanded = false;
            let promptOriginalComputeSize = null;
            if (promptWidget) {
                promptOriginalComputeSize = promptWidget.computeSize
                    ? promptWidget.computeSize.bind(promptWidget)
                    : null;
            }

            let selected = new Set();
            try {
                const initial = JSON.parse(selectedWidget?.value || "[]");
                if (Array.isArray(initial)) {
                    selected = new Set(initial.map((c) => String(c).toLowerCase()));
                }
            } catch (e) { /* ignore malformed stored value */ }

            const container = document.createElement("div");
            container.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:2px;";

            // Prompt expand/collapse toggle
            const promptToggle = document.createElement("div");
            promptToggle.className = "pg-prompt-toggle";
            container.appendChild(promptToggle);

            function applyPromptVisibility() {
                if (!promptWidget) return;
                if (promptExpanded) {
                    promptToggle.textContent = "▾ Hide prompt input";
                    if (promptOriginalComputeSize) {
                        promptWidget.computeSize = promptOriginalComputeSize;
                    }
                    if (promptWidget.inputEl) {
                        promptWidget.inputEl.style.display = "";
                    }
                } else {
                    promptToggle.textContent = "▸ Show prompt input";
                    promptWidget.computeSize = () => [0, -4];
                    if (promptWidget.inputEl) {
                        promptWidget.inputEl.style.display = "none";
                    }
                }
                node.setSize([node.size[0], node.computeSize()[1]]);
            }

            if (promptWidget) {
                promptToggle.addEventListener("click", () => {
                    promptExpanded = !promptExpanded;
                    applyPromptVisibility();
                });
                applyPromptVisibility();
            } else {
                promptToggle.style.display = "none";
            }

            // Color grid
            const grid = document.createElement("div");
            grid.style.cssText =
                "display:grid;grid-template-columns:repeat(" + GRID_COLUMNS + ",1fr);" +
                "gap:6px 4px;padding-top:6px;";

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

            function paintSwatch(entry) {
                const { el, front, color } = entry;
                const isSelected = selected.has(color);
                el.classList.toggle("pg-selected", isSelected);

                let check = front.querySelector(".pg-check");
                if (isSelected && !check) {
                    check = document.createElement("span");
                    check.className = "pg-check";
                    check.textContent = "✓";
                    const light = isLightColor(color);
                    check.style.color = light ? "#000" : "#fff";
                    check.style.textShadow = light
                        ? "0 0 3px rgba(255,255,255,0.9)"
                        : "0 0 3px rgba(0,0,0,0.9)";
                    front.appendChild(check);
                } else if (!isSelected && check) {
                    check.remove();
                }
            }

            AAP_64.forEach((color, index) => {
                const row = Math.floor(index / GRID_COLUMNS);

                const swatch = document.createElement("button");
                swatch.className = "pg-swatch";
                swatch.type = "button";
                // Tooltips on the first row open downward to avoid clipping
                if (row === 0) swatch.classList.add("pg-tip-below");

                const shadow = document.createElement("span");
                shadow.className = "pg-shadow";

                const edge = document.createElement("span");
                edge.className = "pg-edge";
                edge.style.background = darken(color, 0.55);

                const front = document.createElement("span");
                front.className = "pg-front";
                front.style.background = color;

                const tooltip = document.createElement("span");
                tooltip.className = "pg-tooltip";
                tooltip.textContent = color;

                swatch.appendChild(shadow);
                swatch.appendChild(edge);
                swatch.appendChild(front);
                swatch.appendChild(tooltip);

                const entry = { el: swatch, front, color };
                paintSwatch(entry);

                swatch.addEventListener("click", () => {
                    if (selected.has(color)) {
                        selected.delete(color);
                    } else {
                        selected.add(color);
                    }
                    paintSwatch(entry);
                    updateCounter();
                    writeWidget();
                });

                swatches.push(entry);
                grid.appendChild(swatch);
            });

            container.appendChild(grid);
            container.appendChild(counter);
            updateCounter();

            node.addDOMWidget("palette_grid", "paletteGrid", container, {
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
                    for (const entry of swatches) {
                        paintSwatch(entry);
                    }
                    updateCounter();
                    writeWidget();
                },
            });

            // Restore selection when a workflow is loaded
            const onConfigure = node.onConfigure;
            node.onConfigure = function () {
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
                    for (const entry of swatches) {
                        paintSwatch(entry);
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

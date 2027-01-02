import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Adds a "Download .aseprite" button to the Pixel Grid save node after each
// execution. The node reports the saved file under the custom "aseprite" key
// of its UI output; the button downloads it through the /view endpoint.

function viewUrl(file) {
    const params = new URLSearchParams({
        filename: file.filename,
        subfolder: file.subfolder ?? "",
        type: file.type ?? "output",
    });
    return api.apiURL(`/view?${params.toString()}`);
}

function ensureDownloadButton(node, file) {
    const url = viewUrl(file);
    const label = `↓ Download ${file.filename}`;
    const existing = node.widgets?.find((w) => w.name === "aseprite_download");
    if (existing?.element) {
        existing.element.href = url;
        existing.element.download = file.filename;
        existing.element.textContent = label;
        return;
    }

    const link = document.createElement("a");
    link.href = url;
    link.download = file.filename;
    link.textContent = label;
    link.title = "Download the Aseprite file";
    link.style.cssText =
        "display:block;box-sizing:border-box;width:100%;padding:4px 6px;margin:2px 0;" +
        "background:var(--comfy-menu-bg,#2a2a2a);color:var(--fg-color,#ddd);" +
        "border:1px solid var(--border-color,#555);border-radius:4px;" +
        "text-decoration:none;font-size:12px;text-align:center;cursor:pointer;";

    node.addDOMWidget("aseprite_download", "asepriteDownload", link, {
        getValue() {
            return url;
        },
        setValue() {},
        vueNodeRenderer: "native",
    });
    node.setSize([node.size[0], node.computeSize()[1]]);
}

app.registerExtension({
    name: "PixelGrid.AsepriteDownload",

    setup() {
        api.addEventListener("executed", (event) => {
            const detail = event.detail ?? {};
            const files = detail.output?.aseprite;
            if (!Array.isArray(files) || files.length === 0) return;

            const node = app.graph?.getNodeById(detail.node);
            if (!node) return;

            for (const file of files) {
                if (file?.filename) {
                    ensureDownloadButton(node, file);
                }
            }
        });
    },
});

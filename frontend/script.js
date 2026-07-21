/* =========================================================================
   VQA chat — talks to the stateless FastAPI /chat endpoint.

   The browser OWNS the conversation: it keeps the image (downscaled to a
   JPEG data URL) plus the full text history, and sends both as JSON with
   every turn. The server holds no session state.
   ========================================================================= */

// Same-origin when served by the API; localhost in dev (file:// opening).
const API_BASE = location.protocol.startsWith("http") ? "" : "http://localhost:8000";

// Images are downscaled client-side before sending: smaller uploads, faster
// VLM calls, and within NIM's inline-image limit (~200 KB base64 max — larger
// images get rejected upstream). Quality steps down until the budget is met.
const MAX_IMAGE_EDGE = 1024;
const JPEG_QUALITIES = [0.85, 0.7, 0.55, 0.4];
const MAX_DATA_URL_CHARS = 240_000; // ≈180 KB of JPEG bytes

const el = (id) => document.getElementById(id);
const dropZone   = el("dropZone");
const fileInput  = el("fileInput");
const preview    = el("preview");
const emptyState = el("emptyState");
const scan       = el("scan");
const roName     = el("roName");
const roDims     = el("roDims");
const resetBtn   = el("resetBtn");
const log        = el("log");
const composer   = el("composer");
const input      = el("input");
const sendBtn    = el("sendBtn");
const statusDot  = el("statusDot");
const statusText = el("statusText");

const state = {
    imageDataUrl: null,          // downscaled JPEG data URL sent to the API
    previewUrl: null,            // full-quality object URL shown in the frame
    history: [],                 // [{role: "user"|"assistant", text}] — oldest first
    busy: false,
};

/* ----------------------------------------------------------------- status */
function setStatus(text, kind) {
    statusText.textContent = text;
    statusDot.className = "status__dot" + (kind ? ` status__dot--${kind}` : "");
}

/* ------------------------------------------------------------------ image */
function loadImage(file) {
    if (!file || !file.type.startsWith("image/")) return;

    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
        const scale = Math.min(1, MAX_IMAGE_EDGE / Math.max(img.naturalWidth, img.naturalHeight));
        const w = Math.max(1, Math.round(img.naturalWidth * scale));
        const h = Math.max(1, Math.round(img.naturalHeight * scale));

        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#ffffff";        // flatten PNG transparency for JPEG
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);

        // Step quality down until the encoded image fits the inline budget.
        let dataUrl = canvas.toDataURL("image/jpeg", JPEG_QUALITIES[0]);
        for (let i = 1; i < JPEG_QUALITIES.length && dataUrl.length > MAX_DATA_URL_CHARS; i++) {
            dataUrl = canvas.toDataURL("image/jpeg", JPEG_QUALITIES[i]);
        }
        state.imageDataUrl = dataUrl;
        state.history = [];               // new image = fresh conversation
        resetConversation();

        // Preview the ORIGINAL at full quality; compression is API-only.
        if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
        state.previewUrl = url;
        preview.src = url;
        preview.hidden = false;
        dropZone.classList.add("has-image");   // frame hugs the image's ratio
        emptyState.hidden = true;
        resetBtn.hidden = false;
        roName.textContent = file.name;
        roDims.textContent = scale < 1
            ? `${img.naturalWidth}×${img.naturalHeight} → ${w}×${h}`
            : `${w}×${h}`;

        input.disabled = false;
        input.focus();
        updateSendState();
        setStatus("image loaded", "live");
    };
    img.onerror = () => {
        URL.revokeObjectURL(url);
        setStatus("could not read image", "error");
    };
    img.src = url;
}

function resetConversation() {
    log.querySelectorAll(".msg:not(.msg--system)").forEach((n) => n.remove());
}

/* ------------------------------------------------------------- drag & drop */
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", (e) => loadImage(e.target.files[0]));

["dragenter", "dragover"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.add("is-drag");
    }));
["dragleave", "drop"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.remove("is-drag");
    }));
dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) loadImage(file);
});

resetBtn.addEventListener("click", (e) => { e.stopPropagation(); fileInput.click(); });

/* --------------------------------------------------------------- messages */
function addUserMessage(text) {
    const div = document.createElement("div");
    div.className = "msg msg--user";
    div.innerHTML = `<p></p>`;
    div.querySelector("p").textContent = text;
    log.appendChild(div);
    scrollDown();
}

function addBotMessage() {
    const div = document.createElement("div");
    div.className = "msg msg--bot";
    div.innerHTML =
        `<span class="msg__lens" aria-hidden="true">◎</span>` +
        `<div class="msg__body"><span class="typing"><span></span><span></span><span></span></span></div>`;
    log.appendChild(div);
    scrollDown();
    return div;
}

function fillBotMessage(node, text, meta, isError) {
    const body = node.querySelector(".msg__body");
    body.innerHTML = `<p></p>`;
    body.querySelector("p").textContent = text;
    if (meta) {
        const m = document.createElement("span");
        m.className = "msg__meta";
        m.textContent = meta;
        body.appendChild(m);
    }
    if (isError) node.classList.add("is-error");
    scrollDown();
}

function scrollDown() { log.scrollTop = log.scrollHeight; }

/* ------------------------------------------------------------------ send */
function updateSendState() {
    sendBtn.disabled = state.busy || !state.imageDataUrl || input.value.trim() === "";
}

async function send(question) {
    state.busy = true;
    updateSendState();
    input.disabled = true;
    scan.hidden = false;                       // the model is "looking"
    setStatus("looking…", "busy");

    addUserMessage(question);
    const botNode = addBotMessage();

    try {
        const res = await fetch(`${API_BASE}/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                question,
                image_data_url: state.imageDataUrl,
                history: state.history,
            }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            throw new Error(data.detail || `Request failed (${res.status})`);
        }
        // Only a successful exchange enters the history the next turn re-sends.
        state.history.push({ role: "user", text: question });
        state.history.push({ role: "assistant", text: data.answer });
        fillBotMessage(botNode, data.answer, data.model ? `model · ${data.model}` : "");
        setStatus("ready", "live");
    } catch (err) {
        fillBotMessage(botNode, humanError(err.message), null, true);
        setStatus("error", "error");
    } finally {
        scan.hidden = true;
        state.busy = false;
        input.disabled = false;
        input.focus();
        updateSendState();
    }
}

function humanError(msg) {
    if (/no api key|not configured|unavailable/i.test(msg))
        return "Chat isn't connected yet — the server has no vision-model API key set.";
    if (/failed to fetch|networkerror/i.test(msg))
        return "Can't reach the server. Is the API running?";
    return msg || "Something went wrong.";
}

/* ----------------------------------------------------------------- input */
input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 140) + "px";
    updateSendState();
});
input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        composer.requestSubmit();
    }
});
composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || state.busy || !state.imageDataUrl) return;
    input.value = "";
    input.style.height = "auto";
    send(q);
});

setStatus("ready");

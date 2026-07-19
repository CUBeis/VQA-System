/* =========================================================================
   VQA chat — talks to the FastAPI /chat endpoint.

   First turn:  POST /chat  (multipart: image + question)  -> { session_id, answer, model }
   Follow-ups:  POST /chat  (multipart: session_id + question)
   ========================================================================= */

// Same-origin when served by the API (e.g. Hugging Face Space); localhost in dev.
const API_BASE = location.protocol.startsWith("http") ? "" : "http://localhost:8000";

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
    imageFile: null,
    sessionId: null,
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
    state.imageFile = file;
    state.sessionId = null;               // a new image starts a fresh conversation
    resetConversation();

    const url = URL.createObjectURL(file);
    preview.onload = () => {
        roName.textContent = file.name;
        roDims.textContent = `${preview.naturalWidth}×${preview.naturalHeight}`;
        URL.revokeObjectURL(url);
    };
    preview.src = url;
    preview.hidden = false;
    emptyState.hidden = true;
    resetBtn.hidden = false;

    input.disabled = false;
    input.focus();
    updateSendState();
    setStatus("image loaded", "live");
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
    sendBtn.disabled = state.busy || !state.imageFile || input.value.trim() === "";
}

async function send(question) {
    state.busy = true;
    updateSendState();
    input.disabled = true;
    scan.hidden = false;                       // the model is "looking"
    setStatus("looking…", "busy");

    addUserMessage(question);
    const botNode = addBotMessage();

    const form = new FormData();
    form.append("question", question);
    if (state.sessionId) {
        form.append("session_id", state.sessionId);
    } else {
        form.append("image", state.imageFile);
    }

    try {
        const res = await fetch(`${API_BASE}/chat`, { method: "POST", body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            throw new Error(data.detail || `Request failed (${res.status})`);
        }
        state.sessionId = data.session_id || state.sessionId;
        fillBotMessage(botNode, data.answer, data.model ? `model · ${data.model}` : "");
        setStatus("ready", "live");
    } catch (err) {
        fillBotMessage(
            botNode,
            humanError(err.message),
            null,
            true
        );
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
    if (!q || state.busy || !state.imageFile) return;
    input.value = "";
    input.style.height = "auto";
    send(q);
});

setStatus("ready");

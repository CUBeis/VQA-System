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

/* ------------------------------------------------------------------- i18n */
const STR = {
    en: {
        tagline: "vision · language",
        empty_lead: "Show me an image.",
        empty_hint: "Drop it here or click to browse · JPG · PNG · WebP",
        intro: "Put an image on the stage, then ask anything about it — colors, " +
               "counts, what's happening, what things are. Ask follow-ups; I keep " +
               "the picture in mind.",
        no_image: "— no image —",
        replace: "replace",
        placeholder: "Ask about the image…",
        status_ready: "ready",
        status_loaded: "image loaded",
        status_looking: "looking…",
        status_error: "error",
        status_bad_image: "could not read image",
        err_no_key: "Chat isn't connected yet — the server has no vision-model API key set.",
        err_network: "Can't reach the server. Is the API running?",
        err_generic: "Something went wrong.",
        model_label: "model",
    },
    ar: {
        tagline: "رؤية · لغة",
        empty_lead: "أرني صورة.",
        empty_hint: "أفلت الصورة هنا أو انقر للاختيار · JPG · PNG · WebP",
        intro: "ضع صورة على المنصة ثم اسأل عنها أي شيء — الألوان، الأعداد، " +
               "ما يحدث، وما هي الأشياء. اطرح أسئلة متابعة؛ سأبقي الصورة في ذهني.",
        no_image: "— لا توجد صورة —",
        replace: "استبدال",
        placeholder: "اسأل عن الصورة…",
        status_ready: "جاهز",
        status_loaded: "تم تحميل الصورة",
        status_looking: "يفحص…",
        status_error: "خطأ",
        status_bad_image: "تعذّرت قراءة الصورة",
        err_no_key: "المحادثة غير متصلة بعد — لم يُضبط مفتاح نموذج الرؤية على الخادم.",
        err_network: "تعذّر الوصول إلى الخادم. هل الواجهة تعمل؟",
        err_generic: "حدث خطأ ما.",
        model_label: "النموذج",
    },
};

let lang = localStorage.getItem("vqa_lang") || "en";
const L = (k) => (STR[lang] && STR[lang][k]) || STR.en[k];
let lastStatus = { key: "status_ready", kind: "" };

function applyLang() {
    document.documentElement.lang = lang === "ar" ? "ar" : "en";
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    document.querySelector(".brand__sub").textContent = L("tagline");
    el("emptyLead").textContent = L("empty_lead");
    el("emptyHint").textContent = L("empty_hint");
    el("introMsg").textContent = L("intro");
    if (!state.imageDataUrl) roName.textContent = L("no_image");
    resetBtn.textContent = L("replace");
    input.placeholder = L("placeholder");
    el("langToggle").textContent = lang === "ar" ? "EN" : "ع";
    setStatus(lastStatus.key, lastStatus.kind);
}

/* ----------------------------------------------------------------- status */
function setStatus(key, kind) {
    lastStatus = { key, kind };
    statusText.textContent = L(key);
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
        setStatus("status_loaded", "live");
    };
    img.onerror = () => {
        URL.revokeObjectURL(url);
        setStatus("status_bad_image", "error");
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
    div.innerHTML = `<p dir="auto"></p>`;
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
    body.innerHTML = `<p dir="auto"></p>`;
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
    setStatus("status_looking", "busy");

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
        fillBotMessage(botNode, data.answer, data.model ? `${L("model_label")} · ${data.model}` : "");
        setStatus("status_ready", "live");
    } catch (err) {
        fillBotMessage(botNode, humanError(err.message), null, true);
        setStatus("status_error", "error");
    } finally {
        scan.hidden = true;
        state.busy = false;
        input.disabled = false;
        input.focus();
        updateSendState();
    }
}

function humanError(msg) {
    if (/no api key|not configured|unavailable/i.test(msg)) return L("err_no_key");
    if (/failed to fetch|networkerror/i.test(msg)) return L("err_network");
    return msg || L("err_generic");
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

el("langToggle").addEventListener("click", () => {
    lang = lang === "ar" ? "en" : "ar";
    localStorage.setItem("vqa_lang", lang);
    applyLang();
});

applyLang();

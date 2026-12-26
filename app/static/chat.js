(() => {
  const { $, escapeHtml, toast, request, formatTime, initShell } = window.UI;
  initShell("chat");

  const MAX_IMAGES = 10;
  const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

  const state = {
    messages: [],
    attachments: [],
    streaming: false,
    abortController: null,
    lastSummaryKey: null,
    lastSummarySession: null,
    summaryInitialized: false,
    summaryCheckTimer: null,
  };

  // DB history/summary columns are character(14).
  const randomSessionId = () => {
    const bytes = new Uint8Array(6);
    if (window.crypto?.getRandomValues) window.crypto.getRandomValues(bytes);
    else bytes.forEach((_, i) => (bytes[i] = Math.floor(Math.random() * 256)));
    return `s_${[...bytes].map((b) => b.toString(16).padStart(2, "0")).join("")}`;
  };

  const validateDbId = (value, label) => {
    if (value.length > 14) {
      toast(`${label} must be 14 characters or fewer (database column limit).`, "error");
      return false;
    }
    return true;
  };

  const getSessionId = () => $("#session-id").value.trim();
  const getUserId = () => $("#user-id").value.trim() || "student_123";
  const getExam = () => $("#exam").value || null;

  // Markdown + LaTeX rendering
  const escapeMath = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  function protectMath(text) {
    const store = [];
    const keep = (math, block = false) => {
      const token = `\u0000MATH${store.push(math) - 1}\u0000`;
      return block ? `\n\n${token}\n\n` : token;
    };
    let out = String(text ?? "");
    out = out.replace(/\\\[([\s\S]*?)\\\]/g, (_, body) => keep(`\\[${body}\\]`, true));
    out = out.replace(/\$\$([\s\S]*?)\$\$/g, (_, body) => keep(`\\[${body}\\]`, true));
    out = out.replace(/\\\(([\s\S]*?)\\\)/g, (_, body) => keep(`\\(${body}\\)`));
    out = out.replace(/(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (_, body) => keep(`\\(${body}\\)`));
    return { text: out, store };
  }

  const mdRules = {
    H1: "text-xl font-semibold text-white mt-6 mb-3",
    H2: "text-lg font-semibold text-white mt-5 mb-2.5",
    H3: "text-base font-semibold text-white mt-4 mb-2",
    H4: "text-sm font-semibold text-white mt-3 mb-1.5",
    P: "leading-7 text-slate-200 my-3",
    UL: "list-disc pl-6 my-3 space-y-1.5 marker:text-indigo-400",
    OL: "list-decimal pl-6 my-3 space-y-1.5 marker:text-indigo-400",
    LI: "leading-7",
    BLOCKQUOTE: "border-l-2 border-indigo-400/60 pl-4 my-3 text-slate-300 italic",
    PRE: "my-4 overflow-x-auto rounded-xl border border-white/10 bg-black/50 p-4 text-xs leading-6 text-cyan-200 [scrollbar-width:thin] [scrollbar-color:rgba(148,163,184,0.22)_transparent] [&::-webkit-scrollbar]:h-1.5 [&::-webkit-scrollbar]:w-1.5 [&::-webkit-scrollbar-track]:bg-transparent [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-white/15 [&::-webkit-scrollbar-thumb:hover]:bg-white/30",
    TABLE: "my-4 w-full border-collapse text-left text-xs",
    TH: "border-b border-white/15 px-3 py-2 font-semibold text-slate-200",
    TD: "border-b border-white/10 px-3 py-2 text-slate-300",
    A: "text-indigo-300 underline decoration-indigo-400/40 underline-offset-2 hover:text-indigo-200",
    STRONG: "font-semibold text-white",
    HR: "my-6 border-white/10",
  };

  function styleMarkdown(container) {
    container.querySelectorAll("*").forEach((el) => {
      if (el.tagName === "CODE") {
        if (el.parentElement?.tagName === "PRE") {
          el.className = "font-mono";
        } else {
          el.classList.add("rounded", "bg-white/10", "px-1.5", "py-0.5", "font-mono", "text-[0.85em]", "text-cyan-200");
        }
        return;
      }
      const classes = mdRules[el.tagName];
      if (classes) el.classList.add(...classes.split(" "));
    });
  }

  function renderRich(container, text) {
    if (window.marked) {
      const { text: safe, store } = protectMath(text);
      const renderer = new marked.Renderer();
      renderer.html = (token) => escapeHtml(typeof token === "string" ? token : token?.text);
      container.innerHTML = marked
        .parse(safe, { breaks: true, gfm: true, renderer })
        .replace(/\u0000MATH(\d+)\u0000/g, (_, i) => escapeMath(store[Number(i)] || ""));
      styleMarkdown(container);
    } else {
      container.innerHTML = `<div class="whitespace-pre-wrap leading-7 text-slate-200">${escapeHtml(text)}</div>`;
    }
    if (window.MathJax?.typesetPromise) {
      try {
        window.MathJax.typesetClear?.([container]);
      } catch (_) {
        /* MathJax not ready yet */
      }
      window.MathJax.typesetPromise([container]).catch(() => {});
    }
  }

  function scrollToBottom(force = false) {
    const nearBottom = $("#messages").scrollHeight - $("#messages").scrollTop - $("#messages").clientHeight < 180;
    if (force || nearBottom) $("#messages").scrollTop = $("#messages").scrollHeight;
  }

  function renderWelcome() {
    $("#messages").innerHTML = `
      <div class="mx-auto flex max-w-3xl flex-col items-center px-4 py-16 text-center">
        <span class="mb-6 grid h-14 w-14 place-items-center rounded-2xl bg-gradient-to-br from-indigo-500 via-violet-500 to-fuchsia-500 text-white shadow-2xl shadow-indigo-500/25">
          <svg class="h-7 w-7" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.6"><path stroke-linecap="round" stroke-linejoin="round" d="M9.813 15.904 9 18.75l-.813-2.846a4.5 4.5 0 0 0-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 0 0 3.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 0 0 3.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 0 0-3.09 3.09ZM18.259 8.715 18 9.75l-.259-1.035a3.375 3.375 0 0 0-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 0 0 2.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 0 0 2.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 0 0-2.456 2.456Z"/></svg>
        </span>
        <h2 class="text-2xl font-semibold tracking-tight text-white sm:text-3xl">What can I help you with?</h2>
        <p class="mt-2 max-w-lg text-sm leading-relaxed text-slate-400">Grounded answers from your indexed PDFs, with Markdown, LaTeX math, token streaming, and automatic DB summaries.</p>
        <div class="mt-8 grid w-full max-w-2xl gap-2 sm:grid-cols-2">
          ${[
            "Explain the application of integrals with examples",
            "Solve the problem in the attached image",
            "State Newton's laws of motion",
            "Derive the photoelectric equation",
          ]
            .map(
              (p) =>
                `<button type="button" data-prompt="${escapeHtml(p)}" class="rounded-xl border border-white/10 bg-white/[0.03] px-4 py-3 text-left text-xs text-slate-300 transition hover:border-indigo-400/40 hover:bg-white/[0.07] hover:text-white">${escapeHtml(p)}</button>`
            )
            .join("")}
        </div>
      </div>`;
  }

  function buildMessageNode(msg, streaming = false) {
    const isUser = msg.role === "user";
    const row = document.createElement("div");
    row.className = `mx-auto flex max-w-3xl gap-4 px-4 ${isUser ? "justify-end" : "justify-start"}`;

    const images = (msg.images || [])
      .map(
        (url) =>
          `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" class="block overflow-hidden rounded-lg ring-1 ring-white/15"><img src="${escapeHtml(url)}" alt="Attachment" class="h-32 w-32 object-cover transition hover:scale-105" /></a>`
      )
      .join("");

    const avatar = isUser
      ? ""
      : `<div class="mt-1 grid h-8 w-8 shrink-0 place-items-center rounded-full bg-gradient-to-br from-indigo-500 to-fuchsia-500 text-white shadow-lg shadow-indigo-500/20"><svg class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M9.813 15.904 9 18.75l-.813-2.846a4.5 4.5 0 0 0-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 0 0 3.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 0 0 3.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 0 0-3.09 3.09Z"/></svg></div>`;

    const content = document.createElement("div");
    if (isUser) {
      content.className = "max-w-[85%] rounded-2xl bg-white/[0.08] px-4 py-3 text-sm text-slate-100 sm:max-w-[75%]";
      content.innerHTML = `${images ? `<div class="mb-2 flex flex-wrap gap-2">${images}</div>` : ""}<div class="whitespace-pre-wrap leading-7">${escapeHtml(msg.content)}</div>`;
      row.appendChild(content);
    } else {
      content.className = "chat-content min-w-0 flex-1 text-sm text-slate-200";
      row.innerHTML = avatar;
      row.appendChild(content);
      if (streaming) {
        content.innerHTML = `<div class="whitespace-pre-wrap leading-7">${escapeHtml(msg.content)}</div><span class="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-400 align-middle"></span>`;
      } else {
        renderRich(content, msg.content);
      }
    }
    return row;
  }

  function renderMessages() {
    const box = $("#messages");
    if (!state.messages.length) {
      renderWelcome();
    } else {
      box.innerHTML = "";
      state.messages.forEach((msg) => box.appendChild(buildMessageNode(msg)));
    }
    updateInfo();
    scrollToBottom(true);
  }

  function updateInfo() {
    $("#info-messages").textContent = state.messages.length;
    $("#info-images").textContent = `${state.attachments.length} / ${MAX_IMAGES}`;
    $("#session-badge").textContent = getSessionId() || "—";
    $("#session-badge").title = getSessionId();
  }

  function renderSummaryEmpty() {
    $("#summary-body").innerHTML =
      '<p class="rounded-xl border border-dashed border-white/10 bg-slate-900/40 px-3 py-4 text-center text-[11px] leading-relaxed text-slate-500">Checked from the database after each completed reply.</p>';
  }

  function renderSummary(summary) {
    if (!summary) {
      renderSummaryEmpty();
      return;
    }
    const html = [];
    let bullets = [];
    const flushBullets = () => {
      if (!bullets.length) return;
      html.push(`<ul class="space-y-2">${bullets.join("")}</ul>`);
      bullets = [];
    };
    for (const raw of String(summary.summary || "").split("\n")) {
      const line = raw.trim();
      if (!line) continue;
      if (/^[-*•]\s+/.test(line)) {
        bullets.push(
          `<li class="flex gap-2"><span class="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-300"></span><span>${escapeHtml(line.replace(/^[-*•]\s+/, ""))}</span></li>`
        );
      } else {
        flushBullets();
        html.push(`<p class="leading-relaxed">${escapeHtml(line)}</p>`);
      }
    }
    flushBullets();
    $("#summary-body").innerHTML = `
      <div class="space-y-3 text-xs leading-relaxed text-slate-200">${html.join("")}</div>
      <div class="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-2.5 text-[10px] text-slate-500">
        <span>${summary.messages_count} msgs covered</span>
        <span>${escapeHtml(formatTime(summary.updated_at || summary.created_at))}</span>
      </div>`;
  }

  function flashSummary() {
    const card = $("#summary-card");
    card.classList.add("ring-2", "ring-amber-400/60", "border-amber-400/40");
    setTimeout(() => card.classList.remove("ring-2", "ring-amber-400/60", "border-amber-400/40"), 2200);
  }

  function clearSummaryCheck() {
    if (state.summaryCheckTimer) clearTimeout(state.summaryCheckTimer);
    state.summaryCheckTimer = null;
  }

  async function pollSummary(manual = false) {
    const sid = getSessionId();
    if (!sid) return false;
    if (sid !== state.lastSummarySession) {
      state.lastSummarySession = sid;
      state.lastSummaryKey = null;
      state.summaryInitialized = false;
    }
    try {
      const response = await fetch(`/history/${encodeURIComponent(sid)}/summary`);
      if (!response.ok) throw new Error(`Summary lookup failed (${response.status})`);
      const summary = await response.json();
      const key = summary ? `${summary.id}|${summary.updated_at || ""}|${summary.summary}` : "none";
      const changed = key !== state.lastSummaryKey;
      if (changed) {
        const isUpdate = state.summaryInitialized && key !== "none";
        state.lastSummaryKey = key;
        state.summaryInitialized = true;
        renderSummary(summary);
        $("#info-synced").textContent = summary
          ? formatTime(summary.updated_at || summary.created_at)
          : "None yet";
        if (isUpdate) {
          toast("New session summary saved to DB", "success");
          flashSummary();
        } else if (manual) {
          toast(summary ? "Summary loaded from DB" : "No summary available yet", "info");
        }
      } else if (manual) {
        toast("Summary is up to date", "info");
      }
      return changed;
    } catch (err) {
      if (manual) toast(err.message, "error");
      return false;
    }
  }

  // Only invoked after a response finishes: one immediate check + one delayed retry
  // to catch the asynchronous DB summarization task. Never polls continuously.
  async function checkSummaryAfterResponse() {
    clearSummaryCheck();
    const sid = getSessionId();
    const changed = await pollSummary();
    if (changed) return;
    state.summaryCheckTimer = setTimeout(() => {
      if (getSessionId() === sid) pollSummary();
    }, 8000);
  }

  function loadSession() {
    const sid = getSessionId();
    if (!sid) {
      toast("Enter a session ID to load.", "warn");
      return;
    }
    if (!validateDbId(sid, "Session ID")) return;
    clearSummaryCheck();
    request(`/history/${encodeURIComponent(sid)}?limit=100`)
      .then((res) => res.json())
      .then((rows) => {
        state.messages = [...rows].reverse().map((row) => ({
          role: row.sender_type === "user" ? "user" : "assistant",
          content: row.message,
          images: [],
        }));
        state.lastSummaryKey = null;
        state.summaryInitialized = false;
        renderSummaryEmpty();
        $("#info-synced").textContent = "—";
        renderMessages();
        toast(`Loaded ${state.messages.length} message(s) for "${sid}"`, "success");
      })
      .catch((err) => toast(`Could not load session: ${err.message}`, "error"));
  }

  function newSession() {
    if (state.streaming) {
      toast("Wait for the current response to finish.", "warn");
      return;
    }
    clearSummaryCheck();
    $("#session-id").value = randomSessionId();
    state.messages = [];
    state.lastSummaryKey = null;
    state.summaryInitialized = false;
    renderSummaryEmpty();
    $("#info-synced").textContent = "—";
    renderMessages();
    toast("Started a new chat", "success");
    closeSidebar();
  }

  // Image attachments
  const IMAGE_HOST_API = "https://tmpfiles.org/api/v1/upload";
  const IMAGE_HOST_READER = "https://r.jina.ai/";
  const IMAGE_HOST_EXPIRE = 3600; // seconds (1 hour)

  const isPrivateHost = (hostname) =>
    /^(localhost|127\.|0\.0\.0\.0|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|::1|\[::1\])/i.test(hostname);

  const readBlobAsDataUrl = (blob) =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Could not read image."));
      reader.readAsDataURL(blob);
    });

  async function uploadImageForPublicUrl(file) {
    const base = (file.name || "image.png").replace(/\.[^.]+$/, "");
    const ext = (file.name || "image.png").match(/\.[^.]+$/)?.[0] || ".png";
    const uploadFile = base.length >= 2 ? file : new File([file], `img${base}${ext}`, { type: file.type });
    const form = new FormData();
    form.append("file", uploadFile);
    form.append("expire", String(IMAGE_HOST_EXPIRE));
    const response = await fetch(IMAGE_HOST_API, { method: "POST", body: form });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    const previewUrl = data?.data?.url;
    if (data?.status !== "success" || !previewUrl) {
      throw new Error(data?.message || "Unexpected upload response");
    }
    return await resolveTmpfilesDirectUrl(previewUrl);
  }

  async function resolveTmpfilesDirectUrl(previewUrl) {
    // The API returns an HTML preview page; the raw image needs the signed /dl/<token>/... link.
    const reader = await fetch(IMAGE_HOST_READER + previewUrl);
    if (!reader.ok) throw new Error(`Link lookup HTTP ${reader.status}`);
    const direct = (await reader.text()).match(/https:\/\/tmpfiles\.org\/dl\/[^\s)<>"']+/);
    if (!direct) throw new Error("Could not resolve direct image link");
    return direct[0];
  }

  function updateImageHint() {
    const hint = $("#image-hint");
    const hasLocalUrl = state.attachments.some(
      (a) => a.source === "url" && /^https?:/i.test(a.url) && isPrivateHost(new URL(a.url).hostname)
    );
    if (hasLocalUrl) {
      hint.className = "mx-auto mt-2 max-w-3xl px-2 text-center text-[10px] text-amber-300/90";
      hint.textContent = "Private/local image URL cannot be fetched by the LLM — use a public URL or inline data URL.";
    } else if ($("#inline-image-mode").checked) {
      hint.className = "mx-auto mt-2 max-w-3xl px-2 text-center text-[10px] text-slate-500";
      hint.textContent = "Inline data URL mode: images stay in the request only (no external host, nothing saved to disk) · max 10 per message";
    } else {
      hint.className = "mx-auto mt-2 max-w-3xl px-2 text-center text-[10px] text-slate-600";
      hint.textContent = "Uploaded images get a temporary public URL (tmpfiles.org, 1h expiry); only the URL is sent to the LLM · max 10 per message";
    }
  }

  function renderAttachments() {
    $("#attachments").innerHTML = state.attachments
      .map(
        (att, idx) => `
        <div class="flex items-center gap-2 rounded-xl border border-white/10 bg-slate-900/80 p-1.5 pr-2.5">
          <img src="${escapeHtml(att.url)}" alt="${escapeHtml(att.name)}" class="h-8 w-8 rounded-lg object-cover ring-1 ring-white/10" />
          <div class="max-w-[130px]">
            <p class="truncate text-[11px] text-slate-200">${escapeHtml(att.name)}</p>
            <p class="truncate font-mono text-[9px] text-slate-500">${att.source === "inline" ? "data URL" : "image URL"}</p>
          </div>
          <button type="button" data-remove-image="${idx}" title="Remove image" class="grid h-5 w-5 place-items-center rounded-full bg-white/10 text-slate-400 transition hover:bg-rose-500 hover:text-white">
            <svg class="h-3 w-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2.5"><path stroke-linecap="round" stroke-linejoin="round" d="M6 18 18 6M6 6l12 12"/></svg>
          </button>
        </div>`
      )
      .join("");
    updateImageHint();
    updateInfo();
  }

  function addAttachment(url, name, source) {
    if (state.attachments.length >= MAX_IMAGES) {
      toast(`At most ${MAX_IMAGES} images per message.`, "warn");
      return;
    }
    state.attachments.push({ url, name, source });
    renderAttachments();
  }

  async function handleImageFile(file) {
    if (!file) return;
    if (!/^image\/(png|jpeg|gif|webp)$/i.test(file.type)) {
      toast("Use PNG, JPEG, GIF or WebP images.", "error");
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      toast("Image exceeds 10 MB limit.", "error");
      return;
    }
    const name = file.name || "image";
    if (!$("#inline-image-mode").checked) {
      try {
        const url = await uploadImageForPublicUrl(file);
        addAttachment(url, name, "url");
        toast("Public image URL ready (expires in 1h)", "success");
        return;
      } catch (err) {
        toast(`External upload failed (${err.message}); using inline data URL`, "warn");
      }
    }

    try {
      const dataUrl = await readBlobAsDataUrl(file);
      addAttachment(dataUrl, name, "inline");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function addImageUrl() {
    const input = $("#image-url-input");
    const url = input.value.trim();
    if (!/^https?:\/\/\S+$/i.test(url) && !/^data:image\/(png|jpeg|jpg|gif|webp);base64,/i.test(url)) {
      toast("Enter a valid http(s) image URL.", "warn");
      return;
    }
    let name = "Pasted image";
    let finalUrl = url;
    let source = /^data:/i.test(url) ? "inline" : "url";
    if (/^https?:/i.test(url)) {
      const parsed = new URL(url);
      name = parsed.pathname.split("/").filter(Boolean).pop() || "Image URL";
      if (parsed.hostname.toLowerCase() === "tmpfiles.org" && !parsed.pathname.startsWith("/dl/")) {
        try {
          finalUrl = await resolveTmpfilesDirectUrl(url);
          toast("Resolved public image URL", "success");
        } catch (err) {
          toast(`Could not resolve tmpfiles link: ${err.message}`, "warn");
          return;
        }
      } else if (isPrivateHost(parsed.hostname)) {
        try {
          const response = await fetch(url);
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          const blob = await response.blob();
          if (!$("#inline-image-mode").checked) {
            finalUrl = await uploadImageForPublicUrl(new File([blob], name, { type: blob.type }));
            source = "url";
            toast("Local image uploaded to a public URL (expires in 1h)", "success");
          } else {
            finalUrl = await readBlobAsDataUrl(blob);
            source = "inline";
            toast("Local image converted to inline data URL", "info");
          }
        } catch (err) {
          toast(`Could not convert local URL: ${err.message}`, "warn");
          return;
        }
      }
    }
    addAttachment(finalUrl, name, source);
    input.value = "";
  }

  // Streaming chat
  function setStreaming(active) {
    state.streaming = active;
    $("#send-icon").classList.toggle("hidden", active);
    $("#stop-icon").classList.toggle("hidden", !active);
    $("#send-btn").title = active ? "Stop generating" : "Send message";
    $("#chat-status").textContent = active ? "Streaming…" : "Ready";
  }

  async function streamChat(payload, onToken) {
    const response = await request("/agent/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: state.abortController.signal,
    });
    if (!response.body) throw new Error("Streaming is not supported by this browser.");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const emit = (payload) => {
      if (payload === "[DONE]") return;
      if (payload) onToken(payload);
    };

    // Backend sends `data: <text>\n\n` chunks where <text> may itself contain
    // blank lines (e.g. around LaTeX), so only split on lines starting a new `data:` frame.
    const drain = (flush = false) => {
      while (true) {
        const match = /\r?\ndata: /.exec(buffer);
        if (!match) break;
        const header = buffer.startsWith("data: ") ? 6 : buffer.startsWith("data:") ? 5 : 0;
        const payload = buffer
          .slice(header, match.index)
          .replace(/\r$/, "")
          .replace(/\r?\n$/, "");
        buffer = buffer.slice(match.index + match[0].length - 6);
        emit(payload);
      }
      if (flush && buffer.length) {
        const payload = buffer
          .replace(/^data: ?/, "")
          .replace(/\r?\n\r?\n$/, "")
          .replace(/\r?\n$/, "");
        buffer = "";
        emit(payload);
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      drain();
    }
    buffer += decoder.decode();
    drain(true);
  }

  async function sendMessage() {
    if (state.streaming) return;
    const input = $("#prompt");
    const text = input.value.trim();
    const imageUrls = state.attachments.map((a) => a.url);
    if (!text && !imageUrls.length) return;

    const sid = getSessionId();
    if (!sid) {
      toast("Set a session ID first.", "warn");
      return;
    }
    if (!validateDbId(sid, "Session ID") || !validateDbId(getUserId(), "User ID")) return;
    clearSummaryCheck();

    const content = text || "Please analyze the attached image(s).";
    state.messages.push({ role: "user", content, images: imageUrls });
    input.value = "";
    input.style.height = "auto";
    state.attachments = [];
    renderAttachments();
    renderMessages();

    const assistantMsg = { role: "assistant", content: "" };
    state.messages.push(assistantMsg);
    const bubble = buildMessageNode(assistantMsg, true);
    $("#messages").appendChild(bubble);
    scrollToBottom(true);

    state.abortController = new AbortController();
    setStreaming(true);

    let lastRender = 0;
    const renderStreaming = (force = false) => {
      const now = performance.now();
      if (!force && now - lastRender < 140) return;
      lastRender = now;
      const contentEl = bubble.querySelector(".chat-content");
      renderRich(contentEl, assistantMsg.content);
      contentEl.insertAdjacentHTML(
        "beforeend",
        '<span class="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-400 align-middle"></span>'
      );
      scrollToBottom();
    };

    try {
      await streamChat(
        {
          session_id: sid,
          user_id: getUserId(),
          exam: getExam(),
          assistant_id: "assistant",
          stream: true,
          image_urls: imageUrls,
          messages: [{ role: "user", content }],
        },
        (token) => {
          assistantMsg.content += token;
          renderStreaming();
        }
      );
      if (!assistantMsg.content.trim()) assistantMsg.content = "(No output received.)";
      renderStreaming(true);
      bubble.replaceWith(buildMessageNode(assistantMsg));
      scrollToBottom();
      updateInfo();
      checkSummaryAfterResponse();
    } catch (err) {
      if (err.name === "AbortError") {
        if (assistantMsg.content.trim()) {
          assistantMsg.content += "\n\n_[Generation stopped]_";
          bubble.replaceWith(buildMessageNode(assistantMsg));
          checkSummaryAfterResponse();
        } else {
          bubble.remove();
          state.messages.pop();
        }
        toast("Generation stopped", "warn");
      } else {
        bubble.replaceWith(buildMessageNode({ role: "assistant", content: `**Error:** ${err.message}` }));
        toast(`Chat failed: ${err.message}`, "error");
      }
      updateInfo();
    } finally {
      state.abortController = null;
      setStreaming(false);
      input.focus();
    }
  }

  // Sidebar
  function openSidebar() {
    $("#sidebar").classList.remove("-translate-x-full");
    $("#sidebar-backdrop").classList.remove("hidden");
  }
  function closeSidebar() {
    $("#sidebar").classList.add("-translate-x-full");
    $("#sidebar-backdrop").classList.add("hidden");
  }

  // Events
  $("#open-sidebar-btn").addEventListener("click", openSidebar);
  $("#close-sidebar-btn").addEventListener("click", closeSidebar);
  $("#sidebar-backdrop").addEventListener("click", closeSidebar);
  $("#messages").addEventListener("click", (event) => {
    const btn = event.target.closest("[data-prompt]");
    if (btn) {
      $("#prompt").value = btn.dataset.prompt;
      $("#prompt").focus();
    }
  });
  $("#new-session-btn").addEventListener("click", newSession);
  $("#load-session-btn").addEventListener("click", loadSession);
  $("#session-id").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      loadSession();
    }
  });
  $("#refresh-summary-btn").addEventListener("click", () => pollSummary(true));
  $("#clear-view-btn").addEventListener("click", () => {
    if (state.streaming) return;
    state.messages = [];
    renderMessages();
  });
  $("#upload-image-btn").addEventListener("click", () => $("#image-file").click());
  $("#image-file").addEventListener("change", (event) => {
    handleImageFile(event.target.files?.[0]);
    event.target.value = "";
  });
  $("#add-url-btn").addEventListener("click", addImageUrl);
  $("#image-url-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      addImageUrl();
    }
  });
  $("#attachments").addEventListener("click", (event) => {
    const btn = event.target.closest("[data-remove-image]");
    if (btn) {
      state.attachments.splice(Number(btn.dataset.removeImage), 1);
      renderAttachments();
    }
  });

  const textarea = $("#prompt");
  textarea.addEventListener("input", () => {
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 192)}px`;
  });
  textarea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("#chat-form").requestSubmit();
    }
  });
  $("#chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.streaming) {
      state.abortController?.abort();
      return;
    }
    sendMessage();
  });
  $("#session-id").addEventListener("input", () => {
    clearSummaryCheck();
    updateInfo();
  });
  $("#user-id").addEventListener("input", updateInfo);
  $("#exam").addEventListener("change", updateInfo);
  $("#inline-image-mode").addEventListener("change", updateImageHint);

  // Init: no summary polling on load — only after a response finishes.
  $("#session-id").value = randomSessionId();
  renderMessages();
  renderAttachments();
})();

window.UI = (() => {
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

  const escapeHtml = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[ch]);

  const icons = {
    doc: '<svg class="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m2.25 0H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z"/></svg>',
    chat: '<svg class="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M8.625 12a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H8.25m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0H12m4.125 0a.375.375 0 1 1-.75 0 .375.375 0 0 1 .75 0Zm0 0h-.375M21 12c0 4.556-4.03 8.25-9 8.25a9.764 9.764 0 0 1-2.555-.337A5.972 5.972 0 0 1 5.41 20.97a5.969 5.969 0 0 1-.474-.065 4.48 4.48 0 0 0 .978-2.025c.09-.457-.133-.901-.467-1.226C3.93 16.178 3 14.189 3 12c0-4.556 4.03-8.25 9-8.25s9 3.694 9 8.25Z"/></svg>',
    sparkle: '<svg class="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M9.813 15.904 9 18.75l-.813-2.846a4.5 4.5 0 0 0-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 0 0 3.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 0 0 3.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 0 0-3.09 3.09ZM18.259 8.715 18 9.75l-.259-1.035a3.375 3.375 0 0 0-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 0 0 2.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 0 0 2.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 0 0-2.456 2.456Z"/></svg>',
  };

  function toast(message, type = "info") {
    const container = $("#toast-container");
    if (!container) return;
    const styles = {
      success: "border-emerald-400/30 bg-emerald-950/90 text-emerald-100",
      error: "border-rose-400/30 bg-rose-950/90 text-rose-100",
      warn: "border-amber-400/30 bg-amber-950/90 text-amber-100",
      info: "border-indigo-400/30 bg-indigo-950/90 text-indigo-100",
    };
    const dot = {
      success: "bg-emerald-400",
      error: "bg-rose-400",
      warn: "bg-amber-400",
      info: "bg-sky-400",
    };
    const el = document.createElement("div");
    el.className = `flex items-start gap-3 max-w-sm rounded-xl border px-4 py-3 shadow-2xl shadow-black/40 backdrop-blur-xl text-sm transition-all duration-300 translate-y-2 opacity-0 ${styles[type] || styles.info}`;
    el.innerHTML = `<span class="mt-1.5 h-2 w-2 shrink-0 rounded-full ${dot[type] || dot.info}"></span><span class="leading-relaxed">${escapeHtml(message)}</span>`;
    container.appendChild(el);
    requestAnimationFrame(() => el.classList.remove("translate-y-2", "opacity-0"));
    setTimeout(() => {
      el.classList.add("translate-y-2", "opacity-0");
      setTimeout(() => el.remove(), 300);
    }, 4200);
  }

  async function request(url, options = {}) {
    const response = await fetch(url, options);
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const data = await response.json();
        if (typeof data.detail === "string") detail = data.detail;
        else if (Array.isArray(data.detail)) {
          detail = data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
        }
      } catch (_) {
        /* non-JSON error body */
      }
      const error = new Error(detail);
      error.status = response.status;
      throw error;
    }
    return response;
  }

  let lastHealthCheck = 0;

  async function checkHealth() {
    const dot = $("#health-dot");
    const label = $("#health-text");
    if (!dot || !label) return;
    lastHealthCheck = Date.now();
    try {
      const data = await (await request("/health")).json();
      const ok = data.status === "healthy";
      dot.className = `h-2 w-2 rounded-full ${ok ? "bg-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.9)]" : "bg-amber-400"}`;
      label.textContent = ok ? "DB connected" : "DB disconnected";
      label.className = `text-xs font-medium ${ok ? "text-emerald-300" : "text-amber-300"}`;
    } catch (_) {
      dot.className = "h-2 w-2 rounded-full bg-rose-400";
      label.textContent = "API offline";
      label.className = "text-xs font-medium text-rose-300";
    }
    const info = $("#info-health");
    if (info) info.textContent = label.textContent;
  }

  function formatTime(value) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return date.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function initShell(activePage) {
    $$("[data-page]").forEach((link) => {
      const active = link.dataset.page === activePage;
      link.classList.add("rounded-xl", "px-3", "py-2", "text-sm", "transition");
      [
        "bg-white/10", "font-semibold", "text-white", "shadow-inner", "shadow-white/5", "ring-1", "ring-white/10",
      ].forEach((cls) => link.classList.toggle(cls, active));
      [
        "font-medium", "text-slate-400", "hover:bg-white/5", "hover:text-white",
      ].forEach((cls) => link.classList.toggle(cls, !active));
      link.classList.add("transition");
      if (active) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    });
    checkHealth();
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && Date.now() - lastHealthCheck > 60000) checkHealth();
    });
  }

  return { $, $$, escapeHtml, icons, toast, request, checkHealth, formatTime, formatBytes, initShell };
})();

(() => {
  const { $, $$, escapeHtml, toast, request, formatTime, formatBytes, initShell } = window.UI;
  initShell("documents");

  const state = {
    jobs: [],
    filter: "all",
    search: "",
    file: null,
    pendingDelete: null,
    knownStatuses: new Map(),
  };

  const statusBadge = (status) => {
    const styles = {
      completed: "border-emerald-400/25 bg-emerald-500/10 text-emerald-300",
      running: "border-sky-400/25 bg-sky-500/10 text-sky-300",
      queued: "border-amber-400/25 bg-amber-500/10 text-amber-300",
      failed: "border-rose-400/25 bg-rose-500/10 text-rose-300",
    };
    const dots = {
      completed: "bg-emerald-400",
      running: "bg-sky-400 animate-ping",
      queued: "bg-amber-400 animate-pulse",
      failed: "bg-rose-400",
    };
    return `<span class="inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-xs font-semibold capitalize ${styles[status] || styles.queued}"><span class="h-1.5 w-1.5 rounded-full ${dots[status] || dots.queued}"></span>${escapeHtml(status)}</span>`;
  };

  const operationBadge = (op) =>
    op === "upload"
      ? `<span class="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500/15 px-2.5 py-1 text-xs font-semibold text-indigo-300 ring-1 ring-indigo-400/20"><svg class="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 16.5V9.75m0 0 3 3m-3-3-3 3M6.75 19.5a4.5 4.5 0 0 1-1.41-8.775 5.25 5.25 0 0 1 10.233-2.33 3 3 0 0 1 3.758 3.848A3.752 3.752 0 0 1 18 19.5H6.75Z"/></svg>Upload</span>`
      : `<span class="inline-flex items-center gap-1.5 rounded-lg bg-rose-500/15 px-2.5 py-1 text-xs font-semibold text-rose-300 ring-1 ring-rose-400/20"><svg class="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="m14.74 9-.346 9m-4.788 0L9.26 9m9.968-3.21c.342.052.682.107 1.022.166m-1.022-.165L18.16 19.673a2.25 2.25 0 0 1-2.244 2.077H8.084a2.25 2.25 0 0 1-2.244-2.077L4.772 5.79"/></svg>Delete</span>`;

  function renderStats() {
    const jobs = state.jobs;
    const completed = jobs.filter((j) => j.status === "completed");
    const active = jobs.filter((j) => j.status === "queued" || j.status === "running");
    const failed = jobs.filter((j) => j.status === "failed");
    $("#stat-total").textContent = jobs.length;
    $("#stat-total-sub").textContent = `${jobs.filter((j) => j.operation === "upload").length} uploads · ${jobs.filter((j) => j.operation === "delete").length} deletes`;
    $("#stat-completed").textContent = completed.length;
    $("#stat-chunks").textContent = `${completed.reduce((sum, j) => sum + (j.chunks_processed || 0), 0)} chunks processed`;
    $("#stat-active").textContent = active.length;
    $("#stat-failed").textContent = failed.length;
  }

  function renderSuggestions() {
    const names = [...new Set(state.jobs.map((j) => j.filename).filter(Boolean))].slice(0, 8);
    $("#known-filenames").innerHTML = names
      .map((name) => `<option value="${escapeHtml(name)}"></option>`)
      .join("");
  }

  function visibleJobs() {
    const q = state.search.toLowerCase();
    return state.jobs.filter((job) => {
      if (state.filter === "upload" || state.filter === "delete") {
        if (job.operation !== state.filter) return false;
      } else if (state.filter === "active") {
        if (!["queued", "running"].includes(job.status)) return false;
      } else if (state.filter === "failed") {
        if (job.status !== "failed") return false;
      }
      if (q && !`${job.filename} ${job.message || ""} ${job.error || ""}`.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }

  function renderTable() {
    const jobs = visibleJobs();
    const body = $("#jobs-body");
    $("#jobs-empty").classList.toggle("hidden", jobs.length > 0);
    $("#jobs-empty").classList.toggle("flex", jobs.length === 0);
    body.innerHTML = jobs
      .map((job) => {
        const meta = job.metadata
          ? Object.entries(job.metadata)
              .map(([k, v]) => `<span class="ml-1 rounded bg-white/5 px-1.5 py-0.5 text-[10px] text-slate-400">${escapeHtml(k)}: ${escapeHtml(v)}</span>`)
              .join("")
          : "";
        const detail = job.error
          ? `<p class="max-w-xs text-xs leading-relaxed text-rose-300/90">${escapeHtml(job.error)}</p>`
          : `<p class="max-w-xs text-xs leading-relaxed text-slate-400">${escapeHtml(job.message || "Waiting for worker…")}</p>`;
        return `<tr class="transition hover:bg-white/[0.025]">
          <td class="px-6 py-4">${operationBadge(job.operation)}</td>
          <td class="px-4 py-4">
            <div class="font-mono text-xs font-semibold text-slate-100">${escapeHtml(job.filename)}</div>
            <div class="mt-1">${meta}</div>
          </td>
          <td class="px-4 py-4">${statusBadge(job.status)}</td>
          <td class="px-4 py-4 font-mono text-xs ${job.chunks_processed ? "text-cyan-300" : "text-slate-600"}">${job.chunks_processed ?? "—"}</td>
          <td class="px-4 py-4">${detail}</td>
          <td class="px-4 py-4 text-xs text-slate-400">${escapeHtml(formatTime(job.created_at))}</td>
          <td class="px-6 py-4 text-right">
            <button type="button" data-copy="${escapeHtml(job.job_id)}" title="Copy job ID" class="rounded-lg border border-white/10 bg-white/5 px-2 py-1 font-mono text-[11px] text-slate-400 transition hover:text-white">${escapeHtml(job.job_id.slice(0, 8))}…</button>
          </td>
        </tr>`;
      })
      .join("");
  }

  function renderFilters() {
    $$("#job-filters button").forEach((btn) => {
      const active = btn.dataset.filter === state.filter;
      btn.className = active
        ? "rounded-lg bg-white/10 px-3 py-1.5 text-xs font-semibold text-white shadow-sm ring-1 ring-white/10"
        : "rounded-lg px-3 py-1.5 text-xs font-semibold text-slate-400 transition hover:text-white";
    });
  }

  let pollTimer = null;
  const ACTIVE_POLL_MS = 2000;
  const watchedJobs = new Set();

  async function loadJobs() {
    try {
      const jobs = await (await request("/documents/jobs?limit=100")).json();
      jobs.forEach((job) => {
        const previous = state.knownStatuses.get(job.job_id);
        if (previous && previous !== job.status && ["completed", "failed"].includes(job.status)) {
          toast(
            `${job.operation} · ${job.filename} · ${job.status}`,
            job.status === "completed" ? "success" : "error"
          );
        }
        state.knownStatuses.set(job.job_id, job.status);
      });
      state.jobs = jobs;
      renderStats();
      renderSuggestions();
      renderTable();
      schedulePoll();
    } catch (err) {
      toast(`Could not load jobs: ${err.message}`, "error");
    }
  }

  function schedulePoll() {
    clearTimeout(pollTimer);
    pollTimer = null;
    const active = state.jobs.some(
      (j) => watchedJobs.has(j.job_id) && ["queued", "running"].includes(j.status)
    );
    if (!active) {
      watchedJobs.clear();
      return;
    }
    if (document.hidden) return;
    pollTimer = setTimeout(loadJobs, ACTIVE_POLL_MS);
  }

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) schedulePoll();
  });

  function setFile(file) {
    state.file = file || null;
    const empty = $("#dropzone-empty");
    const selected = $("#dropzone-file");
    if (state.file) {
      empty.classList.add("hidden");
      selected.classList.remove("hidden");
      selected.classList.add("flex");
      $("#selected-name").textContent = state.file.name;
      $("#selected-size").textContent = formatBytes(state.file.size);
    } else {
      empty.classList.remove("hidden");
      selected.classList.add("hidden");
      selected.classList.remove("flex");
      $("#pdf-file").value = "";
    }
  }

  function openDeleteModal(filename) {
    state.pendingDelete = filename;
    $("#modal-filename").textContent = filename;
    $("#delete-modal").classList.remove("hidden");
    $("#delete-modal").classList.add("flex");
  }

  function closeDeleteModal() {
    state.pendingDelete = null;
    $("#delete-modal").classList.add("hidden");
    $("#delete-modal").classList.remove("flex");
  }

  // Dropzone events
  const dropzone = $("#dropzone");
  dropzone.addEventListener("click", (event) => {
    if (event.target.closest("#clear-file") || event.target.closest("#pdf-file")) return;
    $("#pdf-file").click();
  });
  dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropzone.classList.add("border-indigo-400/70", "bg-indigo-500/10");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("border-indigo-400/70", "bg-indigo-500/10");
  });
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("border-indigo-400/70", "bg-indigo-500/10");
    const file = event.dataTransfer?.files?.[0];
    if (file) setFile(file);
  });
  $("#pdf-file").addEventListener("change", (event) => setFile(event.target.files?.[0]));
  $("#clear-file").addEventListener("click", (event) => {
    event.stopPropagation();
    setFile(null);
  });

  // Upload
  $("#upload-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!state.file) {
      toast("Choose a PDF file first.", "warn");
      return;
    }
    if (!state.file.name.toLowerCase().endsWith(".pdf")) {
      toast("Only PDF files are supported.", "error");
      return;
    }
    const form = new FormData();
    form.append("file", state.file);
    const exam = $("#exam").value;
    const subject = $("#subject").value;
    if (exam) form.append("exam", exam);
    if (subject) form.append("subject", subject);
    form.append("overwrite", String($("#overwrite").checked));

    const btn = $("#upload-btn");
    btn.disabled = true;
    try {
      const job = await (await request("/documents/upload", { method: "POST", body: form })).json();
      toast(`Upload queued for ${job.filename}`, "info");
      state.knownStatuses.set(job.job_id, job.status);
      watchedJobs.add(job.job_id);
      setFile(null);
      await loadJobs();
    } catch (err) {
      toast(`Upload failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  // Delete
  $("#delete-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const filename = $("#delete-filename").value.trim();
    if (filename) openDeleteModal(filename);
  });
  $("#modal-cancel").addEventListener("click", closeDeleteModal);
  $("#delete-modal").addEventListener("click", (event) => {
    if (event.target.id === "delete-modal") closeDeleteModal();
  });
  $("#modal-confirm").addEventListener("click", async () => {
    const filename = state.pendingDelete;
    if (!filename) return;
    const btn = $("#modal-confirm");
    btn.disabled = true;
    try {
      const job = await (
        await request(`/documents/${encodeURIComponent(filename)}`, { method: "DELETE" })
      ).json();
      toast(`Delete queued for ${job.filename}`, "info");
      state.knownStatuses.set(job.job_id, job.status);
      watchedJobs.add(job.job_id);
      $("#delete-filename").value = "";
      closeDeleteModal();
      await loadJobs();
    } catch (err) {
      toast(`Delete failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  // Filters & actions
  $("#job-filters").addEventListener("click", (event) => {
    const btn = event.target.closest("[data-filter]");
    if (!btn) return;
    state.filter = btn.dataset.filter;
    renderFilters();
    renderTable();
  });
  $("#job-search").addEventListener("input", (event) => {
    state.search = event.target.value;
    renderTable();
  });
  $("#jobs-body").addEventListener("click", async (event) => {
    const btn = event.target.closest("[data-copy]");
    if (!btn) return;
    try {
      await navigator.clipboard.writeText(btn.dataset.copy);
      toast("Job ID copied", "success");
    } catch (_) {
      toast(btn.dataset.copy, "info");
    }
  });
  $("#refresh-btn").addEventListener("click", loadJobs);

  renderFilters();
  loadJobs();
})();

/* TechnicalBookTranslator-TR — yerel web arayüzü (vanilla JS, derleme adımı yok) */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
};

const STATUS = {
  queued: "Sırada", running: "Çalışıyor", cancelling: "Durduruluyor…", done: "Tamamlandı",
  failed: "Hata", cancelled: "Durduruldu", interrupted: "Yarım kaldı",
  awaiting_glossary: "Sözlük onayı bekliyor",
};
const ACTIVE = ["queued", "running", "cancelling"];
const STAGE_NAMES = { analyze: "Analiz/OCR", glossary: "Sözlük", translate: "Çeviri", render: "PDF İnşası", qa: "QA" };

function fmtDur(s) {
  if (s == null || !isFinite(s)) return "—";
  s = Math.max(0, Math.round(s));
  const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
  if (hh) return `${hh} sa ${mm} dk`;
  if (mm) return `${mm} dk ${ss} sn`;
  return `${ss} sn`;
}
const fmtTime = (ts) => new Date(ts * 1000).toLocaleTimeString("tr-TR", { hour12: false });
const fmtDate = (ts) => new Date(ts * 1000).toLocaleString("tr-TR", { dateStyle: "short", timeStyle: "short" });
function fmtBytes(b) {
  if (b == null || !isFinite(b) || b <= 0) return "0 MB";
  if (b < 1024 * 1024) return `${Math.max(1, Math.round(b / 1024))} KB`;
  if (b < 1024 * 1024 * 1024) return `${(b / 1048576).toFixed(1).replace(".", ",")} MB`;
  return `${(b / 1073741824).toFixed(2).replace(".", ",")} GB`;
}

/* ==================================================================== tema */

function initTheme() {
  const apply = (mode) => {
    if (mode === "dark" || mode === "light") document.documentElement.dataset.theme = mode;
    else delete document.documentElement.dataset.theme;
    const effective = mode || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const btn = $("#btn-theme");
    if (btn) {
      btn.textContent = effective === "dark" ? "☀" : "☾";
      btn.title = effective === "dark" ? "Açık temaya geç" : "Koyu temaya geç";
    }
  };
  apply(localStorage.getItem("techbook_theme"));
  $("#btn-theme").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = cur === "dark" ? "light" : "dark";
    localStorage.setItem("techbook_theme", next);
    apply(next);
  });
  window.addEventListener("storage", (e) => { if (e.key === "techbook_theme") apply(e.newValue); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (!localStorage.getItem("techbook_theme")) apply(null);
  });
}

/* ==================================================================== depolama */

async function loadStorage(showMsg) {
  let st;
  try { st = await api("/api/storage"); } catch { return; }
  const pill = $("#storage-pill");
  if (pill) {
    pill.hidden = false;
    pill.textContent = `Depolama: ${fmtBytes(st.total_bytes)}`;
    pill.classList.toggle("heavy", st.total_bytes >= 500 * 1048576);
  }
  if ($("#st-total")) {
    $("#st-total").textContent = fmtBytes(st.total_bytes);
    $("#st-jobs").textContent = `${fmtBytes(st.jobs_bytes)} (${st.jobs_count} iş)`;
    $("#st-artifacts").textContent = fmtBytes(st.artifacts_bytes);
    $("#st-cache").textContent = fmtBytes(st.cache_bytes);
    if (st.user_seed_dir) $("#st-seed-dir").textContent = st.user_seed_dir;
    const busy = st.active_jobs > 0;
    $("#st-clean-artifacts").disabled = busy || (st.artifacts_bytes === 0 && st.cache_bytes === 0);
    $("#st-clean-cache").disabled = busy || st.cache_bytes === 0;
    $("#st-clean-all").disabled = busy || (st.finished_jobs === 0 && st.cache_bytes === 0);
    if (showMsg != null) $("#st-msg").textContent = showMsg;
  }
}

async function runClean(mode, confirmText) {
  try {
    const pv = await api(`/api/storage/preview?mode=${mode}`);
    const lines = (pv.jobs || []).slice(0, 8).map((r) => `• ${r.filename} (${fmtBytes(r.bytes)})${r.loses_resume ? " — devam edilemez olur" : ""}`);
    const extra = (pv.jobs || []).length > 8 ? `\n… ve ${(pv.jobs || []).length - 8} iş daha` : "";
    const text = `${confirmText ? confirmText + "\n\n" : ""}Silinecek toplam: ${fmtBytes(pv.total_bytes)}` +
      (pv.cache_bytes ? ` (LLM önbelleği ${fmtBytes(pv.cache_bytes)})` : "") +
      (lines.length ? `\n${lines.join("\n")}${extra}` : "") + "\n\nDevam edilsin mi?";
    if (!confirm(text)) return;
  } catch (e) { if (confirmText && !confirm(confirmText)) return; }
  const msg = $("#st-msg");
  msg.textContent = "Temizleniyor…";
  try {
    const res = await api("/api/storage/clean", jsonOpts("POST", { mode }));
    const info = `Temizlendi: ${fmtBytes(res.freed_bytes)} boşaltıldı` +
      (res.pruned_jobs ? ` (${res.pruned_jobs} işin ara dosyası)` : "") +
      (res.deleted_jobs ? ` (${res.deleted_jobs} iş silindi)` : "");
    await loadStorage(info);
    await loadJobs($("#history"), 500, true);
  } catch (e) { msg.textContent = "Temizlenemedi: " + e.message; }
}

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) {
    const d = body && body.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => (typeof x === "string" ? x : x.msg || JSON.stringify(x))).join("\n") : d || r.statusText);
  }
  return body;
}
const jsonOpts = (method, data) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

let META = null;
let QUEUE_NOTE = "";

/* ==================================================================== yönlendirme */

const VALID_TABS = new Set(["monitor", "glossary", "review", "outputs"]);

function route() {
  clearTimeout(listTimer);
  listTimer = null;
  listGen++;
  const hash = location.hash || "#/";
  const m = hash.match(/^#\/job\/([0-9a-f]{12})(?:\/(\w+))?/);
  $$(".view").forEach((v) => (v.hidden = true));
  $$("[data-nav]").forEach((a) => a.classList.remove("active"));
  if (m) {
    $("#view-job").hidden = false;
    const tab = VALID_TABS.has(m[2]) ? m[2] : "monitor";
    Job.open(m[1], tab);
    return;
  }
  Job.close();
  if (hash.startsWith("#/queue")) {
    $("#view-queue").hidden = false;
    $('[data-nav="queue"]').classList.add("active");
    const note = $("#queue-note");
    note.hidden = !QUEUE_NOTE;
    note.textContent = QUEUE_NOTE;
    QUEUE_NOTE = "";
    loadQueue();
  } else if (hash.startsWith("#/history")) {
    $("#view-history").hidden = false;
    $('[data-nav="history"]').classList.add("active");
    loadStorage("");
    loadJobs($("#history"), 500, true);
  } else {
    $("#view-home").hidden = false;
    $('[data-nav="home"]').classList.add("active");
    loadStorage();
    loadJobs($("#recent"), 8, false);
  }
}

/* ==================================================================== iş listesi */

let listTimer = null;
let listGen = 0;
async function loadJobs(container, limit, withActions = false) {
  clearTimeout(listTimer);
  listTimer = null;
  const gen = ++listGen;
  let jobs = [];
  try { jobs = await api("/api/jobs"); } catch (e) {
    if (gen !== listGen) return;
    container.replaceChildren(h("div", { class: "error", text: e.message }));
    return;
  }
  if (gen !== listGen) return;
  container.replaceChildren();
  if (withActions && $("#hist-count")) $("#hist-count").textContent = `${jobs.length} kayıt`;
  if (!jobs.length) container.append(h("div", { class: "empty", text: withActions ? "Kayıtlı geçmiş iş yok." : "Henüz iş yok — soldan bir PDF yükleyin." }));
  for (const j of jobs.slice(0, limit)) {
    const row = $("#tpl-job-row").content.firstElementChild.cloneNode(true);
    row.href = `#/job/${j.id}`;
    $(".jr-name", row).textContent = j.filename;
    const p = j.params || {};
    const sz = j.size_bytes ? ` · ${fmtBytes(j.size_bytes)}` : "";
    $(".jr-meta", row).textContent = `${fmtDate(j.created_at)} · ${(p.domains || []).join(", ")}${p.pages ? " · s." + p.pages : ""}${p.bilingual ? " · çift dilli" : ""}${sz}`;
    const st = $(".jr-status", row);
    st.textContent = STATUS[j.status] || j.status;
    st.classList.add(j.status);
    const pct = j.status === "done" ? 100 : (j.snapshot && j.snapshot.percent) || 0;
    const bar = $(".bar", row);
    bar.firstElementChild.style.width = pct + "%";
    if (j.status === "done") bar.classList.add("done");
    if (withActions) {
      const active = ACTIVE.includes(j.status);
      const acts = h("div", { class: "jr-actions" },
        j.has_output ? h("a", { class: "btn sm", href: `/api/jobs/${j.id}/download`, text: "⬇ PDF" }) : null,
        !active && j.artifacts_bytes > 0 ? h("button", {
          class: "btn sm", type: "button", title: `Ara dosyaları sil (${fmtBytes(j.artifacts_bytes)} boşaltılır; çıktı PDF'i korunur)`,
          text: `Ara dosyaları sil (${fmtBytes(j.artifacts_bytes)})`,
          onclick: async () => {
            try {
              const r = await api(`/api/jobs/${j.id}/prune`, { method: "POST" });
              await loadStorage(`Temizlendi: ${fmtBytes(r.freed_bytes)} boşaltıldı (${j.filename})`);
              await loadJobs(container, limit, true);
            } catch (e) { $("#st-msg").textContent = e.message; }
          },
        }) : null,
        !active ? h("button", {
          class: "btn sm danger", type: "button", text: "Sil",
          onclick: async () => {
            if (!confirm(`"${j.filename}" işini ve tüm dosyalarını kalıcı olarak silmek istiyor musunuz?`)) return;
            try {
              await api(`/api/jobs/${j.id}`, { method: "DELETE" });
              await loadStorage(`Silindi: ${j.filename}`);
              await loadJobs(container, limit, true);
            } catch (e) { $("#st-msg").textContent = e.message; }
          },
        }) : null,
      );
      container.append(h("div", { class: "jr-wrap" }, row, acts));
    } else {
      container.append(row);
    }
  }
  if (jobs.some((j) => ACTIVE.includes(j.status)) && !container.closest(".view").hidden) {
    listTimer = setTimeout(() => loadJobs(container, limit, withActions), 3000);
  }
}

/* ==================================================================== kuyruk görünümü */

let queueTimer = null;
async function loadQueue() {
  clearTimeout(queueTimer);
  queueTimer = null;
  const box = $("#queue-list");
  let jobs = [];
  try { jobs = await api("/api/jobs"); } catch (e) { box.replaceChildren(h("div", { class: "error", text: e.message })); return; }
  const running = jobs.filter((j) => j.status === "running" || j.status === "cancelling");
  const queued = jobs.filter((j) => j.status === "queued")
    .sort((a, b) => (a.queue_position || 1e9) - (b.queue_position || 1e9));
  box.replaceChildren();
  $("#queue-cancel").hidden = !queued.length;
  if (!running.length && !queued.length) box.append(h("div", { class: "empty", text: "Kuyruk boş." }));
  for (const j of [...running, ...queued]) {
    const row = $("#tpl-job-row").content.firstElementChild.cloneNode(true);
    row.href = `#/job/${j.id}`;
    $(".jr-name", row).textContent = j.filename;
    const p = j.params || {};
    $(".jr-meta", row).textContent = `${(p.domains || []).join(", ")}${p.pages ? " · s." + p.pages : ""}${j.size_bytes ? " · " + fmtBytes(j.size_bytes) : ""}`;
    const st = $(".jr-status", row);
    st.textContent = j.status === "queued" ? (j.queue_position ? `Sırada · ${j.queue_position}. sıra` : "Sırada") : STATUS[j.status] || j.status;
    st.classList.add(j.status);
    $(".bar", row).firstElementChild.style.width = ((j.snapshot && j.snapshot.percent) || 0) + "%";
    box.append(row);
  }
  const n = queued.length + running.length;
  const badge = $("#queue-count");
  badge.hidden = !n;
  badge.textContent = String(n);
  if (!$("#view-queue").hidden) queueTimer = setTimeout(loadQueue, 3000);
}

/* ==================================================================== yeni iş formu */

function initForm() {
  const d0 = META.defaults || {};
  const u0 = META.ui_defaults || d0;
  $("#translate-tables").checked = u0.translate_tables !== false;
  $("#translate-images").checked = !!u0.translate_images;
  $("#auto-glossary").checked = !!u0.auto_glossary;
  $("#max-glossary-terms").value = u0.max_glossary_terms ?? 150;
  $("#pause-after-glossary").checked = !!u0.pause_after_glossary;
  $("#auto-cleanup").checked = !!u0.auto_cleanup;
  const syncMax = () => { $("#max-glossary-terms").disabled = !$("#auto-glossary").checked; };
  $("#auto-glossary").addEventListener("change", syncMax);
  syncMax();
  if (META.user_seed_dir) $("#g-seed-dir").textContent = META.user_seed_dir;
  const doms = $("#domains");
  for (const d of META.domains) {
    doms.append(h("label", {}, h("input", { type: "checkbox", value: d, checked: META.defaults.domains.includes(d) }), h("span", { text: (META.domain_labels || {})[d] || d })));
  }
  const slSel = $("#source-lang");
  for (const l of META.source_langs || []) slSel.append(h("option", { value: l.value, text: l.label }));
  slSel.value = d0.source_lang || "auto";
  const drop = $("#drop"), file = $("#file");
  let files = [];            // {file, error?}
  const keyOf = (f) => `${f.name}|${f.size}`;
  const mb = (n) => (n / 1048576).toFixed(1);
  const renderFiles = () => {
    const box = $("#file-list"), ol = $("#fl-items");
    box.hidden = !files.length;
    drop.classList.toggle("has-file", files.length > 0);
    ol.replaceChildren();
    files.forEach((e, i) => ol.append(h("li", { class: e.error ? "failed" : "" },
      h("span", { class: "fl-no", text: `${i + 1}.` }),
      h("span", { class: "fl-name", text: e.file.name }),
      h("span", { class: "fl-size", text: `${mb(e.file.size)} MB` }),
      h("button", { class: "fl-rm", type: "button", title: "Listeden kaldır", "aria-label": "Kaldır", text: "✕",
        onclick: () => { files.splice(i, 1); renderFiles(); } }),
      e.error ? h("span", { class: "fl-err", text: e.error }) : null)));
    const total = files.reduce((s, e) => s + e.file.size, 0);
    $("#fl-summary").textContent = `${files.length} PDF · ${mb(total)} MB`;
    $("#submit").disabled = !files.length;
    $("#submit").textContent = files.length > 1 ? `${files.length} PDF'i kuyruğa ekle ve başlat` : "Çeviriyi başlat";
  };
  const addFiles = (list) => {
    const bad = [];
    for (const f of Array.from(list || [])) {
      if (!/\.pdf$/i.test(f.name) && f.type !== "application/pdf") { bad.push(f.name); continue; }
      if (files.some((e) => keyOf(e.file) === keyOf(f))) continue;
      files.push({ file: f });
    }
    showFormError(bad.length ? `PDF olmayan dosyalar atlandı: ${bad.join(", ")}` : "");
    renderFiles();
  };
  file.addEventListener("change", () => { addFiles(file.files); file.value = ""; });
  $("#fl-clear").addEventListener("click", (e) => { e.preventDefault(); files = []; showFormError(""); renderFiles(); });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  $("#new-job").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!files.length) return;
    const domains = $$("#domains input:checked").map((i) => i.value);
    if (!domains.length) { showFormError("En az bir alan seçin."); return; }
    const common = {
      domains: domains.join(","), pages: $("#pages").value.trim(), ocr: $("#ocr").value,
      source_lang: $("#source-lang").value, profile: $("#profile").value,
      bilingual: $('input[name="mode"]:checked').value === "bi" ? "true" : "false",
      translate_tables: $("#translate-tables").checked ? "true" : "false",
      translate_images: $("#translate-images").checked ? "true" : "false",
      auto_glossary: $("#auto-glossary").checked ? "true" : "false",
      pause_after_glossary: $("#pause-after-glossary").checked ? "true" : "false",
      auto_cleanup: $("#auto-cleanup").checked ? "true" : "false",
    };
    const rawMax = parseInt($("#max-glossary-terms").value, 10);
    common.max_glossary_terms = String($("#auto-glossary").checked ? Math.min(5000, Math.max(0, isNaN(rawMax) ? 150 : rawMax)) : 150);
    const btn = $("#submit");
    btn.disabled = true;
    const batch = files.slice();
    const created = [], failed = [];
    try {
      for (let i = 0; i < batch.length; i++) {
        btn.textContent = batch.length > 1 ? `${i + 1} / ${batch.length} PDF kuyruğa ekleniyor…` : "Yükleniyor…";
        const fd = new FormData();
        fd.append("file", batch[i].file, batch[i].file.name);
        for (const [k, v] of Object.entries(common)) fd.append(k, v);
        try {
          const job = await api("/api/jobs", { method: "POST", body: fd });
          created.push(job);
          batch[i].done = true;
        } catch (err) {
          batch[i].error = err.message;
          failed.push(batch[i]);
        }
      }
    } finally {
      files = files.filter((e) => !e.done);
      renderFiles();
    }
    if (failed.length) {
      showFormError(`${failed.length} dosya kuyruğa eklenemedi:\n` + failed.map((e) => `• ${e.file.name}: ${e.error}`).join("\n"));
    } else { showFormError(""); }
    if (created.length === 1 && batch.length === 1) location.hash = `#/job/${created[0].id}`;
    else if (created.length) {
      QUEUE_NOTE = `${created.length} kitap sıraya alındı.`;
      location.hash = "#/queue";
    }
  });
}
function showFormError(msg) { const el = $("#form-error"); el.hidden = !msg; el.textContent = msg; }

/* ==================================================================== iş görünümü */

const Job = {
  id: null, job: null, es: null, tab: "monitor", lastMsg: 0, hb: null, hbAt: 0, tick: null,
  logCount: 0, seen: new Set(), outputsLoaded: false,

  open(id, tab) {
    if (this.id !== id) {
      this.close();
      this.id = id;
      this.job = null;
      this.snap = null;
      this.hb = null;
      this.lastMsg = 0;
      this.seen = new Set();
      this.logCount = 0;
      $("#log").replaceChildren();
      $("#log-count").textContent = "";
      $("#job-title").textContent = "…";
      $("#job-params").textContent = "";
      $("#job-error").hidden = true;
      $("#job-summary").hidden = true;
      $("#counters").hidden = true;
      $("#preview").hidden = true;
      $("#review-count").hidden = true;
      Glossary.reset(); Review.reset();
      this.outputsLoaded = false;
      this.refresh().catch((e) => {
        if (this.id === id) {
          $("#job-title").textContent = "İş bulunamadı";
          alertError(e);
        }
      });
      this.connect();
      this.tick = setInterval(() => this.renderClock(), 1000);
    }
    this.showTab(tab);
  },

  close() {
    if (this.es) this.es.close();
    this.es = null;
    clearInterval(this.tick);
    this.tick = null;
    this.hb = null;
    this.id = null;
  },

  connect() {
    if (this.es) this.es.close();
    const jid = this.id;
    const es = new EventSource(`/api/jobs/${jid}/stream`);
    this.es = es;
    const on = (name, fn) => es.addEventListener(name, (e) => {
      if (this.id !== jid) return;
      this.lastMsg = Date.now();
      fn(JSON.parse(e.data));
    });
    on("snapshot", (d) => { this.render(d); (d.events || []).forEach((ev) => this.addLog(ev)); });
    on("state", (d) => this.render(d));
    on("log", (ev) => this.addLog(ev));
    on("heartbeat", (hb) => { this.hb = hb; this.hbAt = Date.now(); this.renderClock(); });
    on("end", (d) => {
      es.close();
      if (this.es === es) this.es = null;
      this.hb = null;
      clearInterval(this.tick);
      this.tick = null;
      if (d.status === "deleted") { location.hash = "#/"; return; }
      this.render(d);
      this.outputsLoaded = false;
      Glossary.loaded = false;
      Review.loaded = false;
      loadStorage();
      if (this.tab === "outputs") Outputs.load();
      else if (this.tab === "glossary") Glossary.load(true);
      else if (this.tab === "review") Review.load(true);
    });
    es.onerror = () => {
      if (this.id !== jid) { es.close(); return; }
      if (this.job && !ACTIVE.includes(this.job.status)) { es.close(); if (this.es === es) this.es = null; return; }
      this.renderClock();
    };
  },

  async refresh() {
    const jid = this.id;
    if (!jid) return;
    const d = await api(`/api/jobs/${jid}`);
    if (this.id !== jid) return;
    this.render(d);
    (d.events || []).forEach((ev) => this.addLog(ev));
    if (ACTIVE.includes(d.status)) {
      if (!this.es) this.connect();
      if (!this.tick) this.tick = setInterval(() => this.renderClock(), 1000);
    } else {
      this.hb = null;
      clearInterval(this.tick);
      this.tick = null;
    }
  },

  showTab(tab) {
    this.tab = tab;
    $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    $$(".tab").forEach((t) => (t.hidden = t.id !== `tab-${tab}`));
    if (tab === "glossary") Glossary.load();
    if (tab === "review") Review.load();
    if (tab === "outputs") Outputs.load();
  },

  render(j) {
    this.job = j;
    const active = ACTIVE.includes(j.status);
    $("#job-title").textContent = j.filename;
    document.title = `${j.snapshot && active ? "%" + Math.round(j.snapshot.percent) + " · " : ""}${j.filename} — TechBook-TR`;
    const p = j.params || {};
    $("#job-params").textContent = [
      (p.domains || []).join(", "), p.pages ? `sayfa ${p.pages}` : "tüm sayfalar",
      p.bilingual ? "yan yana çift dilli" : "tek dilli", `OCR ${p.ocr}`, `kaynak dil ${((META.source_langs || []).find((l) => l.value === (p.source_lang || "auto")) || { label: p.source_lang }).label.toLocaleLowerCase("tr")}`, `profil ${p.profile}`,
      p.translate_tables === false ? "tablolar çevrilmez" : null,
      p.translate_images ? "görsel içi metinler çevrilir" : null,
      p.auto_glossary ? `otomatik sözlük ≤${p.max_glossary_terms}` : null,
      p.pause_after_glossary ? "sözlük onayında duraklat" : null,
      j.run > 1 ? `çalıştırma #${j.run}` : null,
    ].filter(Boolean).join(" · ");
    const st = $("#job-status");
    st.className = `badge ${j.status}`;
    st.textContent = j.status === "queued" && j.queue_position ? `Sırada · ${j.queue_position}. sıra` : STATUS[j.status] || j.status;
    $("#btn-cancel").hidden = !["queued", "running"].includes(j.status);
    $("#btn-resume").hidden = !(["cancelled", "interrupted", "failed"].includes(j.status) && j.has_source !== false);
    const awaiting = j.status === "awaiting_glossary";
    $("#btn-approve").hidden = !awaiting;
    $("#g-approve").hidden = !awaiting;
    $("#g-rerender").hidden = awaiting || j.has_source === false;
    $("#awaiting").hidden = !awaiting;
    if (awaiting && this.tab === "glossary" && !Glossary.loaded) Glossary.load();
    const dl = $("#btn-download");
    dl.hidden = !(j.has_output && (j.status === "done" || (j.summary && !active)));
    dl.href = `/api/jobs/${j.id}/download`;
    const pr = $("#btn-prune");
    pr.hidden = active || !(j.artifacts_bytes > 0);
    if (j.artifacts_bytes > 0) pr.textContent = `Ara dosyaları temizle (${fmtBytes(j.artifacts_bytes)})`;
    $("#btn-delete").hidden = active;
    $$("#g-rerender, #r-rerender, #r-retry, #g-save, #r-save, #g-seed, #g-approve, #btn-approve").forEach((b) => (b.disabled = active));
    if (j.has_source === false) $$("#g-rerender, #r-rerender, #r-retry, #g-save, #r-save").forEach((b) => { b.disabled = true; b.title = "Ara dosyalar temizlendiği için düzenleme uygulanamaz"; });

    const err = $("#job-error");
    err.hidden = !j.error || active;
    err.textContent = j.error || "";

    const sum = $("#job-summary");
    if (j.summary && j.status === "done") {
      const s = j.summary;
      sum.hidden = false;
      const qq = s.quality;
      sum.classList.toggle("bad", !s.qa_passed || s.pending_review > 0 || (qq && !qq.passed));
      const qnodes = [];
      if (qq) {
        qnodes.push(h("div", {},
          h("b", { text: `${qq.passed ? "✓" : "⚠"} Kalite ${Number(qq.score).toFixed(1)}/100 (${qq.band})` }),
          ` — hedef ≥ ${qq.threshold}` + (qq.passed ? "" : " · kalite uyarılı, PDF indirilebilir; aşağıdaki noktalar revizeye açık") +
          (qq.auto_accepted ? ` · ikinci kontrol ${qq.auto_accepted} birimi kabul etti` : "") +
          (qq.deepl && qq.deepl.units_translated ? ` · DeepL ${qq.deepl.units_translated} birim` +
            (qq.deepl.character_limit ? ` (kota ${qq.deepl.character_count}/${qq.deepl.character_limit})` : "") : "")));
        if (qq.warnings && qq.warnings.length) qnodes.push(h("ul", { class: "q-warn" }, ...qq.warnings.map((w) => h("li", { text: w }))));
        if (qq.notes && qq.notes.length) qnodes.push(h("div", { class: "muted", text: qq.notes.join(" ") }));
      }
      sum.replaceChildren(
        ...qnodes,
        h("b", { text: s.qa_passed ? "✓ QA geçti" : "⚠ QA hataları var" }),
        ` — ${s.pages} sayfa, ${s.units} birim: ${s.translated} çevrildi, ${s.pending_review} incelemede · LLM'e giden ${s.llm_units}` +
          (s.retargeted ? ` · sözlükten ${s.retargeted} birim güncellendi` : "") +
          (s.reused && s.reused.length ? ` · checkpoint: ${s.reused.join(", ")}` : "") +
          ` · süre ${fmtDur(s.duration_s)}`,
      );
      const rc = $("#review-count");
      rc.hidden = !s.pending_review;
      rc.textContent = s.pending_review;
    } else sum.hidden = true;

    this.renderSnapshot(j.snapshot, j.status);
  },

  renderSnapshot(s, status) {
    const stepper = $("#stepper");
    const stages = (s && s.stages) || Object.keys(STAGE_NAMES).map((k) => ({ key: k, label: STAGE_NAMES[k], status: "pending", fraction: 0 }));
    stepper.replaceChildren(...stages.map((st, i) => {
      let cls = st.status;
      if (st.status === "running" && status === "failed") cls = "failed";
      if (st.status === "running" && ["cancelled", "interrupted"].includes(status)) cls = "cancelled";
      const ico = cls === "done" || cls === "reused" ? "✓" : cls === "failed" ? "!" : cls === "cancelled" ? "■" : String(i + 1);
      const frac = Math.round((st.fraction || 0) * 100);
      const right = st.status === "reused" ? "checkpoint" : st.status === "pending" ? "bekliyor" : `%${frac}`;
      const cnt = st.total ? `${st.done ?? 0}/${st.total}${st.phase === "ocr" ? " OCR" : ""}` : "";
      return h("li", { class: `step ${cls}`, title: st.message || "" },
        h("div", { class: "step-top" }, h("span", { class: "step-ico", text: ico }), h("span", { class: "step-name", text: `${i + 1}. ${st.label}` })),
        h("div", { class: `bar${anim(cls) ? " anim" : ""}` }, h("div", { style: `width:${frac}%` })),
        h("div", { class: "step-meta" }, h("span", { text: st.status === "pending" ? "" : fmtDur(st.elapsed_s) + (cnt ? " · " + cnt : "") }), h("span", { text: right })));
    }));
    const pct = status === "done" ? 100 : s ? s.percent : 0;
    $("#pct").textContent = `%${Math.floor(pct)}`;
    const bar = $("#bar");
    bar.style.width = `${pct}%`;
    bar.parentElement.classList.toggle("done", status === "done");
    bar.parentElement.classList.toggle("anim", status === "running");
    $("#eta").textContent = status === "done" ? "0 sn" : !ACTIVE.includes(status) ? "—" : s && s.eta_s != null ? (s.eta_low_s != null && s.eta_confidence !== "high" ? `≈ ${fmtDur(s.eta_low_s)}–${fmtDur(s.eta_high_s)}${s.eta_confidence === "low" ? " (kararsız)" : ""}` : fmtDur(s.eta_s)) : "hesaplanıyor…";
    $("#rate").textContent = s && s.rate ? `${s.rate.value} ${s.rate.unit}` : "—";
    this.snap = s;
    this.snapAt = Date.now();

    const c = (s && s.counters) || {};
    const box = $("#counters");
    if (c.total) {
      box.hidden = false;
      const chip = (label, val) => h("span", {}, label, " ", h("b", { text: val }));
      box.replaceChildren(...[
        c.batches ? chip("Paket", `${c.batch}/${c.batches}`) : null,
        c.pages ? chip("Sayfa", `${c.page_pos}/${c.pages}`) : null,
        chip("Birim", `${c.done}/${c.total}`),
        chip("Onarılan", c.repaired ?? 0),
        chip("İncelemede", c.review ?? 0),
        c.call_errors ? chip("Çağrı hatası", c.call_errors) : null,
      ].filter(Boolean));
    } else box.hidden = true;
    const pv = $("#preview");
    pv.hidden = !(s && s.preview);
    if (s && s.preview) $("#preview-text").textContent = `“${s.preview}”`;
    this.renderClock();
  },

  renderClock() {
    const j = this.job;
    if (!j) return;
    const active = ACTIVE.includes(j.status);
    const s = this.snap || {};
    const now = Date.now();
    const hb = active && this.hb && this.hb.status && ACTIVE.includes(this.hb.status) ? this.hb : null;
    const dt = (now - (hb ? this.hbAt : this.snapAt || now)) / 1000;
    const elapsed = hb && hb.elapsed_s != null ? hb.elapsed_s + dt : s.elapsed_s != null ? s.elapsed_s + (active && j.status === "running" ? (now - this.snapAt) / 1000 : 0) : null;
    $("#elapsed").textContent = fmtDur(elapsed);
    const act = hb && hb.activity ? hb.activity : s.activity || (j.status === "queued" ? "Sırada bekliyor" : STATUS[j.status]);
    $("#hb-activity").textContent = j.status === "queued" && j.queue_position ? `Sırada bekliyor · ${j.queue_position}. sıra` : act;
    const sig = this.lastMsg ? (now - this.lastMsg) / 1000 : null;
    const dot = $("#hb-dot");
    dot.className = "pulse";
    if (active) {
      const parts = [];
      if (hb && hb.activity_age_s != null) parts.push(`Bu adımda: ${fmtDur(hb.activity_age_s + dt)}`);
      parts.push(`Geçen: ${fmtDur(elapsed)}`);
      parts.push(sig == null ? "Bağlanıyor…" : `Son sinyal: ${Math.floor(sig)} sn önce`);
      if (hb && hb.worker_alive === false) parts.push("İŞÇİ DURDU");
      $("#hb-meta").textContent = parts.join(" · ");
      dot.classList.add(hb && hb.worker_alive === false ? "dead" : sig != null && sig < 6 ? "live" : "stale");
    } else {
      $("#hb-meta").textContent = j.status === "done" ? `Toplam süre: ${fmtDur(s.elapsed_s)}` : j.status === "failed" ? "İş hata ile bitti — günlüğe bakın" : "İş çalışmıyor";
    }
  },

  addLog(ev) {
    if (this.seen.has(ev.seq)) return;
    this.seen.add(ev.seq);
    const ol = $("#log");
    const li = h("li", { class: ev.kind, title: ev.data && ev.data.traceback ? ev.data.traceback : "" },
      h("span", { class: "t", text: fmtTime(ev.ts) }),
      h("span", { class: "s", text: STAGE_NAMES[ev.stage] || "iş" }),
      h("span", { class: "m", text: ev.message }));
    ol.append(li);
    this.logCount++;
    while (ol.children.length > 1500) ol.firstElementChild.remove();
    $("#log-count").textContent = `(${this.logCount} olay)`;
    if ($("#autoscroll").checked) ol.scrollTop = ol.scrollHeight;
  },
};

function anim(cls) { return cls === "running"; }

$("#tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-tab]");
  if (b && Job.id) location.hash = `#/job/${Job.id}/${b.dataset.tab}`;
});
$("#btn-cancel").addEventListener("click", async () => {
  if (!Job.id) return;
  try { await api(`/api/jobs/${Job.id}/cancel`, { method: "POST" }); await Job.refresh(); } catch (e) { alertError(e); }
});
$("#btn-resume").addEventListener("click", () => resumeJob(false));
$("#btn-approve").addEventListener("click", () => approveGlossary());
$("#btn-prune").addEventListener("click", async () => {
  if (!Job.id) return;
  try {
    await api(`/api/jobs/${Job.id}/prune`, { method: "POST" });
    Job.outputsLoaded = false;
    await Job.refresh();
    await loadStorage();
    if (Job.tab === "outputs") Outputs.load();
  } catch (e) { alertError(e); }
});
$("#btn-delete").addEventListener("click", async () => {
  if (!Job.id || !Job.job) return;
  if (!confirm(`"${Job.job.filename}" işini ve tüm dosyalarını kalıcı olarak silmek istiyor musunuz?`)) return;
  try {
    await api(`/api/jobs/${Job.id}`, { method: "DELETE" });
    await loadStorage();
    location.hash = "#/history";
  } catch (e) { alertError(e); }
});
$("#st-clean-artifacts").addEventListener("click", () => runClean("artifacts"));
$("#st-clean-cache").addEventListener("click", () => runClean("cache"));
$("#st-clean-all").addEventListener("click", () => runClean("all_finished", "Tamamlanmış/durdurulmuş tüm işler ve LLM önbelleği silinecek (kalıcı kişisel sözlüğünüz korunur). Devam edilsin mi?"));
$("#awaiting-go").addEventListener("click", (e) => { e.preventDefault(); location.hash = `#/job/${Job.id}/glossary`; });

async function approveGlossary() {
  if (Glossary.dirtyCount() && !(await Glossary.save())) return;
  try {
    await api(`/api/jobs/${Job.id}/glossary/approve`, { method: "POST" });
    await Job.refresh();
    if (!Job.es) Job.connect();
    location.hash = `#/job/${Job.id}/monitor`;
  } catch (e) { alertError(e); }
}

async function resumeJob(rerender, retryFailed = false) {
  try {
    await api(`/api/jobs/${Job.id}/resume`, jsonOpts("POST", { rerender, retry_failed: retryFailed }));
    Job.outputsLoaded = false;
    await Job.refresh();
    if (!Job.es) Job.connect();
    location.hash = `#/job/${Job.id}/monitor`;
  } catch (e) { alertError(e); }
}
function alertError(e) { const el = $("#job-error"); el.hidden = false; el.textContent = e.message; }

/* ==================================================================== sözlük editörü */

const Glossary = {
  data: null, rows: [], loaded: false,
  reset() { this.loaded = false; this.data = null; this.rows = []; $("#g-table tbody").replaceChildren(); $("#g-msg").textContent = ""; },
  async load(force) {
    if (this.loaded && !force) return;
    const jid = Job.id;
    const msg = $("#g-msg");
    try {
      const data = await api(`/api/jobs/${jid}/glossary`);
      if (Job.id !== jid) return;
      this.data = data;
    } catch (e) { if (Job.id === jid) msg.textContent = e.message; return; }
    this.loaded = true;
    this.rows = this.data.entries.map((e) => ({ e: { ...e }, orig: JSON.stringify(e), dirty: false, isNew: false }));
    this.render();
  },
  render() {
    const q = $("#g-filter").value.trim().toLocaleLowerCase("tr");
    const onlyBook = $("#g-only-book").checked;
    const tb = $("#g-table tbody");
    const shown = this.rows.filter((r) => !r.deleted && (r.isNew || !onlyBook || r.e.frequency > 0 || r.e.origin === "human" || r.dirty) &&
      (!q || `${r.e.source} ${r.e.target || ""}`.toLocaleLowerCase("tr").includes(q)));
    shown.sort((a, b) => (b.isNew - a.isNew) || (b.e.frequency - a.e.frequency) || a.e.source.localeCompare(b.e.source));
    const live = this.rows.filter((r) => !r.deleted).length;
    $("#g-count").textContent = `(${shown.length} gösteriliyor / ${live} terim)`;
    tb.replaceChildren(...shown.slice(0, 800).map((r) => this.row(r)));
  },
  row(r) {
    const e = r.e;
    const mark = () => { r.dirty = JSON.stringify(e) !== r.orig; tr.classList.toggle("dirty", r.dirty || r.isNew); this.status(); };
    const src = r.isNew ? h("input", { value: e.source, placeholder: "terim", oninput: (ev) => { e.source = ev.target.value; mark(); } }) : h("b", { text: e.source });
    const tgt = h("input", { value: e.target || "", disabled: e.policy === "keep", placeholder: e.policy === "keep" ? "(çevrilmez)" : "Türkçe karşılık", oninput: (ev) => { e.target = ev.target.value || null; mark(); } });
    const pol = h("select", { onchange: (ev) => { e.policy = ev.target.value; const keep = e.policy === "keep"; tgt.disabled = keep; tgt.placeholder = keep ? "(çevrilmez)" : "Türkçe karşılık"; if (keep) { e.target = null; tgt.value = ""; } mark(); } },
      ...[["fixed", "sabit"], ["gloss_first", "ilk geçişte açıklamalı"], ["keep", "çevrilmez"]].map(([v, l]) => h("option", { value: v, text: l, selected: e.policy === v })));
    const lock = h("input", { type: "checkbox", checked: e.locked, onchange: (ev) => { e.locked = ev.target.checked; mark(); } });
    const note = h("input", { value: e.note || "", oninput: (ev) => { e.note = ev.target.value || null; mark(); } });
    const del = h("button", { class: "x", title: "Sil", text: "✕", onclick: () => { r.deleted = true; this.render(); this.status(); } });
    const star = r.isNew ? h("span") : h("button", { class: `star${r.seeded ? " on" : ""}`, title: "Kalıcı kişisel sözlüğe ekle (sonraki kitaplarda otomatik gelir)", text: r.seeded ? "★" : "☆", onclick: () => this.seed([e.source], r) });
    const tr = h("tr", { class: r.dirty || r.isNew ? "dirty" : "" },
      h("td", {}, src), h("td", {}, tgt), h("td", {}, pol), h("td", { class: "num", text: e.frequency }),
      h("td", { class: "small muted", text: e.origin }), h("td", {}, lock), h("td", {}, note), h("td", {}, star), h("td", {}, del));
    return tr;
  },
  dirtyCount() { return this.rows.filter((r) => r.dirty || r.isNew || r.deleted).length; },
  async seed(keys, row) {
    const msg = $("#g-msg");
    if (this.dirtyCount() && !(await this.save())) return;
    try {
      const res = await api(`/api/jobs/${Job.id}/glossary/seed`, jsonOpts("POST", { keys }));
      await this.load(true);
      if (keys) this.rows.filter((r) => keys.includes(r.e.source)).forEach((r) => (r.seeded = true));
      this.render();
      msg.textContent = res.saved ? `Kalıcı sözlüğe kaydedildi: ${res.saved} terim (${res.domain}) → ${res.path}` : "Kalıcı sözlüğe kaydedilecek onaylı terim yok (önce terimleri kilitleyin/düzenleyin)";
    } catch (e) { msg.textContent = "Kalıcı sözlüğe kaydedilemedi: " + e.message; }
  },
  status() {
    const n = this.dirtyCount();
    $("#g-msg").textContent = n ? `${n} kaydedilmemiş değişiklik` : "";
  },
  add() {
    this.rows.unshift({ e: { source: "", target: "", policy: "fixed", frequency: 0, origin: "human", locked: true, note: null, case_sensitive: false, domains: [] }, orig: "", dirty: true, isNew: true });
    $("#g-filter").value = "";
    this.render();
    const first = $("#g-table tbody input");
    if (first) first.focus();
  },
  async save() {
    if (!this.loaded) { $("#g-msg").textContent = "Sözlük henüz yüklenmedi."; return false; }
    const jid = Job.id;
    const entries = this.rows.filter((r) => !r.deleted && !(r.isNew && !r.e.source.trim())).map((r) => {
      const e = { ...r.e };
      e.source = e.source.trim();
      if (e.policy === "keep") e.target = null;
      return e;
    });
    const msg = $("#g-msg");
    try {
      const res = await api(`/api/jobs/${jid}/glossary`, jsonOpts("PUT", { entries }));
      if (Job.id !== jid) return false;
      msg.textContent = `Kaydedildi: ${res.saved} terim, ${res.changed} değişiklik`;
      await this.load(true);
      if (Job.id === jid) msg.textContent = `Kaydedildi: ${res.saved} terim, ${res.changed} değişiklik`;
      return true;
    } catch (e) { if (Job.id === jid) msg.textContent = "Kaydedilemedi: " + e.message; return false; }
  },
};
$("#g-filter").addEventListener("input", () => Glossary.render());
$("#g-only-book").addEventListener("change", () => Glossary.render());
$("#g-add").addEventListener("click", () => Glossary.add());
$("#g-save").addEventListener("click", () => Glossary.save());
$("#g-rerender").addEventListener("click", async () => { if (await Glossary.save()) resumeJob(true); });
$("#g-seed").addEventListener("click", () => Glossary.seed(null));
$("#g-approve").addEventListener("click", () => approveGlossary());

/* ==================================================================== inceleme editörü */

const REASONS = { qa_error: "QA hatası", low_confidence: "düşük güven", translation_failed: "çeviri başarısız", term_violation: "terim ihlali", missing_number: "sayı kaybı", placeholder: "yer tutucu/etiket", foreign_script: "yabancı yazı", length: "uzunluk", call_error: "çağrı hatası", low_score: "düşük skor" };
const DECISIONS = [["pending", "Bekliyor"], ["accept", "Mevcut çeviriyi kabul et"], ["edited", "Düzenlenmiş çeviri"], ["keep_source", "Orijinal kalsın"]];

const Review = {
  items: [], loaded: false,
  reset() { this.loaded = false; this.items = []; $("#r-list").replaceChildren(); $("#r-msg").textContent = ""; },
  async load(force) {
    if (this.loaded && !force) return;
    const jid = Job.id;
    try {
      const rf = await api(`/api/jobs/${jid}/review`);
      if (Job.id !== jid) return;
      this.items = rf.items.map((i) => ({ i, orig: JSON.stringify([i.decision, i.edited_translation || "", i.reviewer_note || ""]) }));
      this.loaded = true;
    } catch (e) { if (Job.id === jid) $("#r-list").replaceChildren(h("div", { class: "empty", text: e.message })); return; }
    this.render();
  },
  render() {
    const only = $("#r-only-pending").checked;
    const list = this.items.filter((x) => !only || x.i.decision === "pending");
    const pending = this.items.filter((x) => x.i.decision === "pending").length;
    $("#r-count").textContent = `(${this.items.length} madde, ${pending} bekleyen)`;
    const rc = $("#review-count");
    rc.hidden = !pending;
    rc.textContent = pending;
    if (!list.length) { $("#r-list").replaceChildren(h("div", { class: "empty", text: this.items.length ? "Bekleyen madde yok." : "İncelemeye düşen blok yok. 🎉" })); return; }
    $("#r-list").replaceChildren(...list.map((x) => this.card(x)));
  },
  card(x) {
    const i = x.i;
    const el = h("div", { class: "r-item" });
    const mark = () => el.classList.toggle("dirty", JSON.stringify([i.decision, i.edited_translation || "", i.reviewer_note || ""]) !== x.orig);
    const ta = h("textarea", { placeholder: "Düzenlenmiş çeviri", oninput: (ev) => { i.edited_translation = ev.target.value; if (ev.target.value && i.decision !== "edited") { i.decision = "edited"; sel.value = "edited"; } mark(); } });
    ta.value = i.edited_translation || i.current_translation || "";
    const sel = h("select", { onchange: (ev) => { i.decision = ev.target.value; if (i.decision === "edited" && !i.edited_translation) i.edited_translation = ta.value; mark(); } },
      ...DECISIONS.filter(([v]) => v !== "accept" || i.current_translation).map(([v, l]) => h("option", { value: v, text: l, selected: i.decision === v })));
    el.append(
      h("div", { class: "r-head" },
        h("span", {}, h("b", { text: `Sayfa ${i.page_index + 1}` }), ` · ${i.unit_id} · ${i.reasons.map((r) => REASONS[r] || r).join(", ")}`),
        i.reviewer_note ? h("span", { text: i.reviewer_note }) : null),
      h("div", { class: "r-cols" },
        h("div", {}, h("div", { class: "label", text: "Orijinal" }), h("div", { class: "txt", text: i.source_text })),
        h("div", {}, h("div", { class: "label", text: "Mevcut çeviri" }), h("div", { class: "txt", text: i.current_translation || "(yok)" }))),
      h("div", { class: "r-edit" }, sel, ta));
    return el;
  },
  async save() {
    if (!this.loaded) { $("#r-msg").textContent = "İnceleme listesi henüz yüklenmedi."; return false; }
    const jid = Job.id;
    const items = this.items.map(({ i }) => ({
      unit_id: i.unit_id, decision: i.decision,
      edited_translation: i.decision === "edited" ? (i.edited_translation || "").trim() || null : i.edited_translation || null,
      reviewer_note: i.reviewer_note || null,
    }));
    const msg = $("#r-msg");
    try {
      const res = await api(`/api/jobs/${jid}/review`, jsonOpts("PUT", { items }));
      if (Job.id !== jid) return false;
      await this.load(true);
      if (Job.id === jid) msg.textContent = `Kaydedildi: ${res.changed} madde değişti, ${res.pending} bekleyen`;
      return true;
    } catch (e) { if (Job.id === jid) msg.textContent = "Kaydedilemedi: " + e.message; return false; }
  },
};
$("#r-only-pending").addEventListener("change", () => Review.render());
$("#r-save").addEventListener("click", () => Review.save());
$("#r-rerender").addEventListener("click", async () => { if (await Review.save()) resumeJob(true); });
$("#r-retry").addEventListener("click", async () => { if (await Review.save()) resumeJob(false, true); });

/* ==================================================================== çıktılar */

const Outputs = {
  total: 0,
  async load() {
    if (Job.outputsLoaded) return;
    const jid = Job.id;
    let o;
    try { o = await api(`/api/jobs/${jid}/outputs`); } catch (e) { return; }
    if (Job.id !== jid) return;
    Job.outputsLoaded = true;
    const base = `/api/jobs/${jid}`;
    const links = $("#out-links");
    links.replaceChildren(...[
      o.output_pdf ? h("a", { class: "btn primary", href: `${base}/download`, text: "⬇ Çevrilmiş PDF'i indir" }) : null,
      o.output_pdf ? h("a", { class: "btn", href: `${base}/files/output.pdf`, target: "_blank", text: "Çıktı PDF'i tarayıcıda aç" }) : null,
      o.qa_report ? h("a", { class: "btn", href: `${base}/files/qa_report.html`, target: "_blank", text: "QA raporu (HTML)" }) : null,
      o.source_pdf ? h("a", { class: "btn", href: `${base}/source`, target: "_blank", text: "Orijinal PDF" }) : null,
      o.glossary ? h("a", { class: "btn", href: `${base}/files/glossary.json`, target: "_blank", text: "glossary.json" }) : null,
      o.review ? h("a", { class: "btn", href: `${base}/files/needs_review.json`, target: "_blank", text: "needs_review.json" }) : null,
      o.quality ? h("a", { class: "btn", href: `${base}/files/quality.json`, target: "_blank", text: "quality.json" }) : null,
    ].filter(Boolean));
    if (!o.output_pdf) links.append(h("span", { class: "muted", text: "Çıktı PDF henüz hazır değil." }));
    else if (!o.source_pdf) links.append(h("span", { class: "muted small", text: "Ara dosyalar temizlendi — yalnızca çevrilmiş PDF ve sözlük saklanıyor." }));
    $("#qa-card").hidden = !o.qa_images.length;
    $("#qa-images").replaceChildren(...o.qa_images.map((p) => h("a", { href: `${base}/files/${p}`, target: "_blank" },
      h("img", { src: `${base}/files/${p}`, loading: "lazy", alt: p }), h("span", { text: p.split("/").pop() }))));
    this.total = o.output_pages;
    $("#pages-card").hidden = !o.output_pages;
    $("#pg-total").textContent = `/ ${o.output_pages}`;
    $("#pg-n").max = o.output_pages;
    this.show(Math.min(+$("#pg-n").value || 1, o.output_pages || 1));
  },
  show(n) {
    if (!this.total) return;
    n = Math.max(1, Math.min(this.total, n));
    $("#pg-n").value = n;
    $("#pg-img").src = `/api/jobs/${Job.id}/pages/${n}.png?t=${Job.job ? Job.job.updated_at : 0}`;
  },
};
$("#pg-prev").addEventListener("click", () => Outputs.show(+$("#pg-n").value - 1));
$("#pg-next").addEventListener("click", () => Outputs.show(+$("#pg-n").value + 1));
$("#pg-n").addEventListener("change", () => Outputs.show(+$("#pg-n").value));

/* ==================================================================== başlat */

(async function main() {
  initTheme();
  try { META = await api("/api/meta"); } catch (e) { document.body.prepend(h("div", { class: "error", text: "Sunucuya ulaşılamadı: " + e.message })); return; }
  $("#demo-badge").hidden = !META.demo;
  if (META.version) { const vb = $("#ver-badge"); vb.textContent = `v${META.version}`; vb.hidden = false; }
  initForm();
  $("#queue-cancel").addEventListener("click", async () => {
    if (!confirm("Sırada bekleyen tüm işler iptal edilsin mi? (Çalışan iş etkilenmez.)")) return;
    try {
      const r = await api("/api/jobs/cancel-queued", { method: "POST" });
      const note = $("#queue-note");
      note.hidden = false;
      note.textContent = `${r.count} sıradaki iş iptal edildi.`;
    } catch (e) { alert(e.message); }
    loadQueue();
  });
  const refreshBadge = async () => {
    try {
      const jobs = await api("/api/jobs");
      const n = jobs.filter((j) => ["queued", "running", "cancelling"].includes(j.status)).length;
      const b = $("#queue-count"); b.hidden = !n; b.textContent = String(n);
    } catch (e) { /* sessiz */ }
  };
  refreshBadge();
  setInterval(refreshBadge, 5000);
  loadStorage();
  window.addEventListener("hashchange", route);
  route();
})();

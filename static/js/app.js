// Vito chat UI: sidebar riwayat (localStorage), chat via /api/chat, baris sumber + Kecocokan, panel Sumber.
(function () {
  "use strict";

  var LIST_KEY = "vito.conversations";
  var THEME_KEY = "vito.theme";
  var TYPE_MS = 12;
  var SOURCES = {
    kb: { icon: "🗂", label: "Knowledge Base" },
    lexicon: { icon: "🔤", label: "Lexicon" },
    kbbi: { icon: "📖", label: "KBBI" },
    corpus: { icon: "📚", label: "Wikipedia (lokal)" },
    web: { icon: "🌐", label: "Wikipedia" },
    fallback: { icon: "💬", label: "Fallback" },
  };

  var $ = function (id) { return document.getElementById(id); };
  var els = {
    messages: $("messages"), empty: $("empty-state"), scroller: $("scroller"), input: $("input"), send: $("send"),
    form: $("composer"), list: $("conversation-list"), title: $("chat-title"), sidebar: $("sidebar"),
    sidebarBackdrop: $("sidebar-backdrop"), panel: $("source-panel"), panelBody: $("source-body"),
    panelBackdrop: $("source-backdrop"), main: document.querySelector("main"),
  };
  var current = null;   // conversation id
  var busy = false;
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ text

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  // Escape dulu, baru format: teks pengguna/bot tidak pernah masuk innerHTML mentah.
  function renderMarkdown(text) {
    var lines = escapeHtml(text).split("\n");
    var html = [];
    var inList = false;
    lines.forEach(function (line) {
      line = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*(?!\s)(.+?)\*/g, "$1<em>$2</em>");
      if (/^- /.test(line)) {
        if (!inList) { html.push("<ul>"); inList = true; }
        html.push("<li>" + line.slice(2) + "</li>");
      } else {
        if (inList) { html.push("</ul>"); inList = false; }
        html.push(line + "<br>");
      }
    });
    if (inList) html.push("</ul>");
    return html.join("").replace(/(<br>)+$/, "");
  }

  // ------------------------------------------------------------------ storage

  function loadList() {
    try { return JSON.parse(localStorage.getItem(LIST_KEY)) || []; } catch (e) { return []; }
  }

  function saveList(list) { localStorage.setItem(LIST_KEY, JSON.stringify(list.slice(0, 100))); }

  function touchConversation(id, firstMessage) {
    var list = loadList();
    var item = list.find(function (c) { return c.id === id; });
    if (!item) {
      item = { id: id, title: (firstMessage || "Obrolan baru").slice(0, 40), updatedAt: Date.now() };
      list.unshift(item);
    } else {
      item.updatedAt = Date.now();
      list = [item].concat(list.filter(function (c) { return c.id !== id; }));
    }
    saveList(list);
    renderList();
    els.title.textContent = item.title;
  }

  // ------------------------------------------------------------------ sidebar

  function renderList() {
    var list = loadList();
    els.list.innerHTML = "";
    if (!list.length) {
      els.list.innerHTML = '<p class="px-2 py-1 text-zinc-400">Belum ada obrolan.</p>';
      return;
    }
    list.forEach(function (c) {
      var row = document.createElement("div");
      row.className = "group flex items-center rounded-lg " +
        (c.id === current ? "bg-zinc-200 dark:bg-zinc-800" : "hover:bg-zinc-100 dark:hover:bg-zinc-900");
      var open = document.createElement("button");
      open.className = "flex-1 truncate px-3 py-2 text-left";
      open.textContent = c.title;
      open.addEventListener("click", function () { openConversation(c.id); });
      var del = document.createElement("button");
      del.className = "mr-1 hidden rounded-md p-1.5 text-zinc-400 group-hover:block hover:text-red-600";
      del.setAttribute("aria-label", "Hapus obrolan");
      del.textContent = "🗑";
      del.addEventListener("click", function () { deleteConversation(c.id); });
      row.appendChild(open);
      row.appendChild(del);
      els.list.appendChild(row);
    });
  }

  function toggleSidebar(open) {
    els.sidebar.classList.toggle("-translate-x-full", !open);
    els.sidebarBackdrop.classList.toggle("hidden", !open);
  }

  function newChat() {
    current = null;
    els.messages.innerHTML = "";
    els.messages.classList.add("hidden");
    els.empty.classList.remove("hidden");
    els.title.textContent = "Obrolan baru";
    closePanel();
    renderList();
    toggleSidebar(false);
    els.input.focus();
  }

  function openConversation(id) {
    fetch("/api/conversations/" + encodeURIComponent(id)).then(function (r) { return r.json(); }).then(function (data) {
      current = id;
      els.messages.innerHTML = "";
      showMessages();
      data.messages.forEach(function (m) {
        if (m.role === "user") addUser(m.text);
        else addBot(Object.assign({ reply: m.text }, m.meta || {}), false);
      });
      var item = loadList().find(function (c) { return c.id === id; });
      els.title.textContent = item ? item.title : "Obrolan";
      renderList();
      toggleSidebar(false);
      scrollDown();
    });
  }

  function deleteConversation(id) {
    fetch("/api/conversations/" + encodeURIComponent(id), { method: "DELETE" }).finally(function () {
      saveList(loadList().filter(function (c) { return c.id !== id; }));
      if (id === current) newChat(); else renderList();
    });
  }

  // ------------------------------------------------------------------ messages

  function showMessages() {
    els.empty.classList.add("hidden");
    els.messages.classList.remove("hidden");
  }

  function scrollDown() { els.scroller.scrollTop = els.scroller.scrollHeight; }

  function addUser(text) {
    var row = document.createElement("div");
    row.className = "flex justify-end";
    var bubble = document.createElement("div");
    bubble.className = "max-w-[85%] rounded-3xl bg-zinc-100 px-4 py-2.5 whitespace-pre-wrap break-words dark:bg-zinc-800";
    bubble.textContent = text;
    row.appendChild(bubble);
    els.messages.appendChild(row);
    scrollDown();
  }

  function botShell() {
    var row = document.createElement("div");
    row.className = "flex gap-3";
    row.innerHTML = '<span class="mt-0.5 grid size-7 shrink-0 place-items-center rounded-full bg-brand-600 text-xs font-semibold text-white">V</span>' +
      '<div class="min-w-0 flex-1"><div class="reply leading-relaxed break-words"></div></div>';
    els.messages.appendChild(row);
    return row;
  }

  function addTyping() {
    var row = botShell();
    row.querySelector(".reply").innerHTML =
      '<span class="typing inline-flex gap-1 py-2"><span class="size-2 rounded-full bg-zinc-400"></span>' +
      '<span class="size-2 rounded-full bg-zinc-400"></span><span class="size-2 rounded-full bg-zinc-400"></span></span>';
    scrollDown();
    return row;
  }

  function typewrite(node, text, done) {
    if (reducedMotion) { node.innerHTML = renderMarkdown(text); done(); return; }
    var chars = Array.from(text);
    var i = 0;
    var step = Math.max(1, Math.ceil(chars.length / 400));   // balasan panjang tetap selesai < ~5 detik
    (function tick() {
      i = Math.min(chars.length, i + step);
      node.textContent = chars.slice(0, i).join("");
      scrollDown();
      if (i < chars.length) setTimeout(tick, TYPE_MS);
      else { node.innerHTML = renderMarkdown(text); done(); }
    })();
  }

  function addBot(data, animate, row) {
    row = row || botShell();
    var reply = row.querySelector(".reply");
    var finish = function () { row.firstElementChild.nextElementSibling.appendChild(actionRow(data)); scrollDown(); };
    if (animate) typewrite(reply, data.reply, finish);
    else { reply.innerHTML = renderMarkdown(data.reply); finish(); }
  }

  function pct(x) { return Math.round((Number(x) || 0) * 100) + "%"; }

  function actionRow(data) {
    var source = SOURCES[(data.source || {}).kind] || SOURCES.fallback;
    var b = data.breakdown || {};
    var bar = document.createElement("div");
    bar.className = "mt-2 flex flex-wrap items-center gap-1 text-xs text-zinc-500 dark:text-zinc-400";
    var chip = "inline-flex items-center gap-1 rounded-md px-2 py-1";
    var btn = chip + " hover:bg-zinc-100 hover:text-zinc-800 dark:hover:bg-zinc-800 dark:hover:text-zinc-100";
    bar.innerHTML =
      '<span class="' + chip + '">' + source.icon + " " + escapeHtml(source.label) + "</span>" +
      '<span class="' + chip + '" title="Leksikal ' + pct(b.lexical) + " · Semantik " + pct(b.semantic) +
      " · Classifier " + pct(b.classifier) + '">Kecocokan ' + pct(data.score) + "</span>" +
      '<button type="button" class="copy ' + btn + '">⧉ Salin</button>' +
      '<button type="button" class="open-source ' + btn + '">ⓘ Sumber</button>';
    bar.querySelector(".copy").addEventListener("click", function (event) {
      navigator.clipboard && navigator.clipboard.writeText(data.reply);
      event.currentTarget.textContent = "✓ Tersalin";
    });
    bar.querySelector(".open-source").addEventListener("click", function () { openPanel(data); });
    return bar;
  }

  // ------------------------------------------------------------------ source panel

  function highlight(passage, used) {
    var html = escapeHtml(passage || "");
    (used || []).forEach(function (sentence) {
      var safe = escapeHtml(sentence);
      if (safe) html = html.split(safe).join("<mark>" + safe + "</mark>");
    });
    return html;
  }

  function scoreBar(label, value) {
    return '<div><div class="mb-1 flex justify-between text-xs"><span>' + label + "</span><span>" + pct(value) +
      '</span></div><div class="h-1.5 rounded-full bg-zinc-100 dark:bg-zinc-800"><div class="h-1.5 rounded-full bg-brand-500" style="width:' +
      pct(Math.min(Math.max(Number(value) || 0, 0), 1)) + '"></div></div></div>';
  }

  function openPanel(data) {
    var s = data.source || {};
    var meta = SOURCES[s.kind] || SOURCES.fallback;
    var b = data.breakdown || {};
    var parts = [];
    var heading = s.url
      ? '<a class="font-medium text-brand-600 hover:underline dark:text-brand-100" target="_blank" rel="noopener noreferrer" href="' +
        escapeHtml(s.url) + '">' + escapeHtml(s.title || s.url) + " ↗</a>"
      : '<span class="font-medium">' + escapeHtml(s.title || data.intent || "Tanpa sumber") + "</span>";
    parts.push('<section><p class="mb-1 text-xs tracking-wide text-zinc-400 uppercase">' + meta.icon + " " +
      escapeHtml(meta.label) + "</p>" + heading + "</section>");
    if (s.passage) {
      parts.push('<section><p class="mb-2 text-xs tracking-wide text-zinc-400 uppercase">Passage</p>' +
        '<p class="leading-relaxed text-zinc-600 dark:text-zinc-300">' + highlight(s.passage, s.used) + "</p></section>");
    }
    parts.push('<section class="space-y-3"><p class="text-xs tracking-wide text-zinc-400 uppercase">Kecocokan ' + pct(data.score) +
      "</p>" + scoreBar("Leksikal", b.lexical) + scoreBar("Semantik", b.semantic) + scoreBar("Classifier", b.classifier) + "</section>");
    if (data.candidates && data.candidates.length) {
      parts.push('<section><p class="mb-2 text-xs tracking-wide text-zinc-400 uppercase">Kandidat Intent teratas</p><ol class="space-y-1">' +
        data.candidates.slice(0, 3).map(function (c) {
          return '<li class="flex justify-between rounded-md bg-zinc-50 px-3 py-1.5 dark:bg-zinc-800"><span class="truncate">' +
            escapeHtml(c[0]) + '</span><span class="text-zinc-500">' + pct(c[1]) + "</span></li>";
        }).join("") + "</ol></section>");
    }
    els.panelBody.innerHTML = parts.join("");
    els.panel.classList.remove("translate-x-full");
    els.panelBackdrop.classList.remove("hidden");
    els.main.classList.add("lg:mr-[28rem]");   // layar lebar: panel mendorong chat, tidak menutupinya
  }

  function closePanel() {
    els.panel.classList.add("translate-x-full");
    els.panelBackdrop.classList.add("hidden");
    els.main.classList.remove("lg:mr-[28rem]");
  }

  // ------------------------------------------------------------------ send

  function updateSend() { els.send.disabled = busy || !els.input.value.trim(); }

  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 192) + "px";
  }

  function send(text) {
    text = (text || "").trim();
    if (!text || busy) return;
    busy = true;
    els.input.value = "";
    autosize();
    updateSend();
    showMessages();
    addUser(text);
    var typing = addTyping();
    var isNew = !current;
    // Batas tunggu: server yang macet (mis. Wikipedia lambat) tidak boleh membuat UI menunggu selamanya.
    var controller = window.AbortController ? new AbortController() : null;
    var timer = controller ? setTimeout(function () { controller.abort(); }, 30000) : null;
    fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: current, message: text }),
      signal: controller ? controller.signal : undefined,
    }).then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then(function (data) {
      current = data.conversation_id;
      touchConversation(current, isNew ? text : null);
      addBot(data, true, typing);
    }).catch(function () {
      typing.querySelector(".reply").textContent = "Maaf, koneksi ke server terputus. Coba lagi ya.";
    }).finally(function () {
      if (timer) clearTimeout(timer);
      busy = false;
      updateSend();
      els.input.focus();
    });
  }

  // ------------------------------------------------------------------ theme

  function applyThemeLabel() {
    var dark = document.documentElement.classList.contains("dark");
    $("theme-icon").textContent = dark ? "☀️" : "🌙";
    $("theme-label").textContent = dark ? "Mode terang" : "Mode gelap";
  }

  $("theme-toggle").addEventListener("click", function () {
    var dark = document.documentElement.classList.toggle("dark");
    localStorage.setItem(THEME_KEY, dark ? "dark" : "light");
    applyThemeLabel();
  });

  // ------------------------------------------------------------------ wiring

  els.form.addEventListener("submit", function (event) { event.preventDefault(); send(els.input.value); });
  els.input.addEventListener("input", function () { autosize(); updateSend(); });
  els.input.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send(els.input.value);
    }
  });
  document.querySelectorAll(".suggestion").forEach(function (button) {
    button.addEventListener("click", function () { send(button.getAttribute("data-prompt")); });
  });
  $("new-chat").addEventListener("click", newChat);
  $("sidebar-open").addEventListener("click", function () { toggleSidebar(true); });
  $("sidebar-close").addEventListener("click", function () { toggleSidebar(false); });
  els.sidebarBackdrop.addEventListener("click", function () { toggleSidebar(false); });
  $("source-close").addEventListener("click", closePanel);
  els.panelBackdrop.addEventListener("click", closePanel);
  document.addEventListener("keydown", function (event) { if (event.key === "Escape") closePanel(); });

  applyThemeLabel();
  renderList();
  els.input.focus();
})();

/* Intuitive Robot - app window logic. Talks to robot/app/server.py. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const PILL = {
    red: "#ef4444", blue: "#3b82f6", green: "#22c55e", black: "#1f2937", white: "#f8fafc",
    yellow: "#facc15", orange: "#f97316", purple: "#a855f7", pink: "#ec4899", grey: "#9ca3af",
    gray: "#9ca3af", brown: "#92400e",
  };
  const PHASES = ["REACH", "GRASP", "CARRY", "RELEASE", "RETURN"];
  const SIM_CYCLE = ["", "red", "blue", "green", "black", "yellow"];
  // ?static=1: polling and single pictures instead of live streams (old browsers, screenshots)
  const STATIC = new URLSearchParams(location.search).has("static");

  let S = {};                 // latest state from the robot
  let layout = null;          // hole / bin positions in the camera picture
  let view = "";              // start | loading | ready | failed | console | ended
  let loadingSince = null;
  let readyTimer = null;
  let feedSeen = 0;
  let cam = "overhead";
  let checks = new Set();

  // ------------------------------------------------------------- helpers --
  const post = (path, body) => fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}),
  }).then((r) => r.json()).catch(() => { toast("The robot program does not answer."); return {}; });

  function toast(text, ms = 2600) {
    const t = $("toast");
    t.textContent = text;
    t.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.add("hidden"), ms);
  }
  const pillColor = (c) => PILL[(c || "").toLowerCase()] || "#94a3b8";
  const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
  const hhmm = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const mmss = (s) => {
    s = Math.max(0, Math.round(s || 0));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
    return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(x).padStart(2, "0");
  };
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function pillDot(color, size) {
    const d = el("span", "pill");
    d.style.background = pillColor(color);
    if (size) { d.style.width = d.style.height = size + "px"; }
    return d;
  }

  // ---------------------------------------------------------------- views --
  function show(v) {
    if (v === view) return;
    const first = view === "";
    view = v;
    const stageViews = ["start", "loading", "ready", "failed"];
    for (const s of stageViews) $("view-" + s).classList.toggle("hidden", s !== v);
    if (stageViews.includes(v)) {
      $("stage").classList.remove("hidden", "leaving");
      $("console").classList.add("hidden");
    }
    if (v === "console") {
      if (first) {                                             // page opened on a running robot
        $("stage").classList.add("hidden");
        $("console").style.animation = "none";
      } else {
        $("stage").classList.add("leaving");
        setTimeout(() => $("stage").classList.add("hidden"), 600);
      }
      $("console").classList.remove("hidden");
      openConsole();
      requestAnimationFrame(() => { const f = $("feed"); f.scrollTop = f.scrollHeight; });
    }
    if (v === "ended") {
      $("ended").classList.remove("hidden");
      setTimeout(() => { try { window.close(); } catch (e) { /* not allowed */ } }, 1500);
    }
  }

  let layoutV = 0;
  function onState(st) {
    if (st.layout_v != null && st.layout_v !== layoutV && layout) { layoutV = st.layout_v; fetchLayout(); }
    S = st;
    const stage = st.stage;
    if (stage === "start") { renderStart(); show("start"); return; }
    if (stage === "loading") {
      if (loadingSince === null) loadingSince = Date.now();
      renderParts($("parts"), st.parts);
      show("loading");
      return;
    }
    if (stage === "failed") {
      $("error-text").textContent = st.error || "Something went wrong while loading.";
      renderParts($("parts-failed"), st.parts);
      show("failed");
      return;
    }
    if (stage === "ready" || stage === "closing") {
      if (view === "loading" || view === "start") {
        // the confirmation, then the console
        $("ready-text").textContent = st.load_s ? `Everything is loaded in ${st.load_s} s.` : "Everything is loaded.";
        show("ready");
        clearTimeout(readyTimer);
        readyTimer = setTimeout(() => show("console"), 2300);
      } else if (view === "") {
        show("console");
      }
      if (view === "console") renderConsole(st);
    }
  }

  // ---------------------------------------------------------------- start --
  function renderStart() {
    const sim = !!S.sim;
    const chip = $("start-mode");
    chip.textContent = sim ? "Simulation - no arm, no camera" : "Real arm";
    chip.className = "chip " + (sim ? "sim" : "real");
    $("checklist").classList.toggle("hidden", sim);
    $("start-hint").textContent = sim
      ? "A pretend table is drawn instead of the camera. Click a hole later to change its pill."
      : "Tick each point. The arm only moves when you ask it to move a pill.";
    $("btn-start-text").textContent = sim ? "Start the simulation" : "Start the robot";
    $("btn-start").disabled = !sim && checks.size < 3;
    renderModels(S.models || []);
  }

  // which trained arm model runs this session (robot/body/models.py)
  let modelsKey = "";
  function renderModels(models) {
    const box = $("model-pick");
    box.classList.toggle("hidden", !models.length);
    const key = models.map((m) => m.path + m.usable).join("|");
    if (!models.length || key === modelsKey) return;
    modelsKey = key;
    const sel = $("model-select");
    sel.textContent = "";
    let remembered = "";
    try { remembered = localStorage.getItem("robot.model") || ""; } catch (e) { /* private window */ }
    const def = models.find((m) => m.default && m.usable) || models.find((m) => m.usable);
    const pick = models.find((m) => m.path === remembered && m.usable) || def;
    // 17 Dec: one line per trained model (config.yaml vla.models), in that order
    for (const m of models) {
      const o = document.createElement("option");
      o.value = m.path;
      o.textContent = m.label.replace(/ \(([^)]*), the default\)$/, " ($1)") + (m.default ? "  - default" : "")
        + (m.usable ? "" : "  - " + (m.why_not.startsWith("not found") ? "not found" : "cannot drive this arm"));
      o.disabled = !m.usable;
      sel.appendChild(o);
    }
    if (pick) sel.value = pick.path;
    aboutModel();
  }
  function aboutModel() {
    const m = (S.models || []).find((x) => x.path === $("model-select").value);
    if (!m) { $("model-about").textContent = ""; return; }
    const bits = [m.name + (m.language ? " (vision-language-action)" : ""), m.inference === "rtc" ? "real-time chunking" : "one chunk at a time",
      m.trimmed ? "trained on the trimmed recordings (starts at once)" : "trained on the full recordings (waits at rest first)",
      Math.round(m.size_mb) + " MB"];
    $("model-about").textContent = bits.join(" \u00b7 ");
  }
  $("model-select").addEventListener("change", () => {
    try { localStorage.setItem("robot.model", $("model-select").value); } catch (e) { /* private window */ }
    aboutModel();
  });
  document.querySelectorAll(".check").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.k;
    if (checks.has(k)) checks.delete(k); else checks.add(k);
    b.setAttribute("aria-pressed", checks.has(k) ? "true" : "false");
    renderStart();
  }));
  $("btn-start").addEventListener("click", async () => {
    $("btn-start").disabled = true;
    loadingSince = Date.now();
    const model = (S.models || []).length ? $("model-select").value : "";
    const r = await post("/api/start", { model });
    if (r && r.error) toast(r.error, 5000);
    if (r && r.ok === false && S.stage === "start") $("btn-start").disabled = false;
  });
  $("btn-close-failed").addEventListener("click", () => post("/api/end").then(() => show("ended")));

  // -------------------------------------------------------------- loading --
  function renderParts(list, parts) {
    list.textContent = "";
    let ok = 0;
    for (const p of parts || []) {
      const li = el("li", "part " + p.status);
      const icon = el("span", "si");
      icon.appendChild(el("span", { loading: "spin", ok: "ok", failed: "bad", waiting: "wait" }[p.status] || "wait",
        p.status === "failed" ? "!" : null));
      const mid = el("div");
      mid.appendChild(el("div", "name", p.name));
      mid.appendChild(el("div", "about", p.about || ""));
      let detail = "";
      if (p.status === "loading") detail = p.s != null ? `${p.s} s` : "loading";
      else if (p.status === "ok") detail = p.detail || (p.s != null ? `${p.s} s` : "ready");
      else if (p.status === "failed") detail = p.detail || "failed";
      else detail = "waiting";
      const d = el("div", "detail", detail);
      d.title = detail;
      li.append(icon, mid, d);
      list.appendChild(li);
      if (p.status === "ok" || p.status === "failed") ok += 1;
    }
    if (list.id === "parts") {
      const n = (parts || []).length || 1;
      $("bar-fill").style.width = Math.max(6, Math.round((100 * ok) / n)) + "%";
    }
  }
  setInterval(() => {
    if (view === "loading" && loadingSince) $("elapsed").textContent = Math.round((Date.now() - loadingSince) / 1000) + " s";
  }, 250);

  // -------------------------------------------------------------- console --
  function videoUrl() {
    return (STATIC ? "/snapshot?cam=" : "/video?cam=") + cam + "&t=" + Date.now();
  }
  function openConsole() {
    $("video").src = videoUrl();
    if (STATIC) setInterval(() => { if (view === "console") $("video").src = videoUrl(); }, 1000);
    fetchLayout();
    if (!feedSeen) loadFeed();
  }
  function fetchLayout(tries = 0) {
    fetch("/api/layout").then((r) => r.json()).then((l) => {
      layout = l;
      if (!Object.keys(l.holes || {}).length && tries < 20) setTimeout(() => fetchLayout(tries + 1), 1000);
      drawOverlay();
    }).catch(() => setTimeout(() => fetchLayout(tries + 1), 1000));
  }

  function renderConsole(st) {
    // top bar
    const mode = $("chip-mode");
    mode.textContent = st.sim ? "Simulation" : st.mock ? "Mock arm" : "Real arm";
    mode.className = "chip " + (st.sim || st.mock ? "sim" : "real");
    $("chip-model").textContent = st.model || "";
    $("chip-model").title = "Arm model: " + (st.model || "") + (st.model_kind ? " (" + st.model_kind + ")" : "");
    $("chip-model").classList.toggle("hidden", !st.model || st.sim);
    const mic = st.mic || {};
    const micChip = $("chip-mic");
    let micText = "Listening", micCls = "chip chip-mic";
    if (!mic.available) { micText = mic.error ? "Microphone off" : "Typing only"; micCls += " off"; }
    else if (mic.muted) { micText = "Microphone muted"; micCls += " muted"; }
    else if (mic.hearing) { micText = "Hearing you"; micCls += " hearing"; }
    if (mic.available && mic.ptt && !mic.muted) {
      // push-to-talk: the robot only takes what you say while the Talk button / space bar is held
      micCls = "chip chip-mic";
      if (mic.open) { micText = mic.hearing ? "Hearing you" : "Listening - talk now"; micCls += " hearing"; }
      else micText = "Hold Space to talk";
    }
    const talk = $("btn-talk");
    talk.classList.toggle("hidden", !(mic.available && mic.ptt));
    talk.classList.toggle("on", !!(mic.ptt && mic.open));
    talk.disabled = !!mic.muted;
    $("btn-talk-text").textContent = mic.ptt && mic.open ? "Listening\u2026" : "Hold to talk";
    micChip.className = micCls;
    $("chip-mic-text").textContent = micText;
    micChip.title = mic.error || "";
    $("btn-mic").setAttribute("aria-pressed", mic.muted ? "true" : "false");
    $("btn-mic").disabled = !mic.available;
    $("uptime").textContent = st.ready_for_s != null ? mmss(st.ready_for_s) : "";
    $("cam-switch").classList.toggle("hidden", !!st.sim);

    // arm
    const arm = st.arm || {};
    const q = st.queue || {};
    let badge = "Idle", bcls = "badge";
    if (arm.needs_home || arm.state === "stopped" || arm.state === "estop") { badge = "Stopped - say go home"; bcls += " stopped"; }
    else if (q.active || arm.state === "moving") { badge = "Moving"; bcls += " moving"; }
    else if (arm.paused) { badge = "Paused"; bcls += " paused"; }
    const b = $("arm-badge");
    b.textContent = badge; b.className = bcls;
    const ph = (q.active && arm.phase) ? arm.phase : (q.active ? "REST" : "");
    const idx = ph === "DONE" ? PHASES.length : PHASES.indexOf(ph);
    document.querySelectorAll("#phases li").forEach((li, i) => {
      li.classList.toggle("done", q.active && idx > i);
      li.classList.toggle("current", q.active && idx === i);
    });
    const now = $("now");
    now.textContent = "";
    if (q.active) {
      now.appendChild(pillDot(q.active.color, 16));
      const t = el("span");
      t.innerHTML = "";
      t.append("Moving the ", el("strong", null, (q.active.color || "") + " pill"),
        ` from the ${q.active.hole} hole to bin ${q.active.bin}`);
      now.appendChild(t);
      if (ph === "REST") now.appendChild(el("span", "muted small", "  starting..."));
    } else if (arm.needs_home) {
      now.appendChild(el("span", "muted", "The arm stopped. Say \"go home\" (or press Go home) when it is safe."));
    } else {
      now.appendChild(el("span", "muted", (q.pending || []).length ? "Waiting to continue." : "Waiting for your command."));
    }
    const next = $("next");
    next.textContent = "";
    (q.pending || []).forEach((p, i) => {
      const c = el("span", "chip");
      c.appendChild(pillDot(p.color, 11));
      c.append(`${i === 0 ? "Next: " : ""}${p.hole} → bin ${p.bin}`);
      next.appendChild(c);
    });
    const pause = $("btn-pause");
    pause.querySelector("span").textContent = arm.paused ? "Continue" : "Pause";
    pause.dataset.action = arm.paused ? "resume" : "pause";
    $("btn-cancel").disabled = !(q.pending || []).length && !q.active;

    // eyes badge
    const eyes = (st.table || {}).eyes || {};
    const eb = document.querySelector(".cam-badge");
    let eyesText = "Live";
    if (eyes.paused) eyesText = "Live - detection paused (" + eyes.paused + ")";
    else if (eyes.fps != null) eyesText = `Live - watching the holder (${Math.round(eyes.fps)} Hz)`;
    if (cam === "wrist") eyesText = "Live - wrist camera";
    $("eyes-text").textContent = eyesText;
    eb.classList.toggle("paused", !!eyes.paused);

    renderTable(st);
    drawOverlay();

    // activity line
    $("act-hear").classList.toggle("hidden", !(mic.hearing && !mic.muted && (!mic.ptt || mic.open)));
    $("act-think").classList.toggle("hidden", !st.thinking);
    $("act-speak").classList.toggle("hidden", !st.speaking);
    const lvl = Math.min(1, (mic.level || 0) / 0.08);
    document.querySelectorAll("#act-hear .bars i").forEach((bar, i) => {
      const k = [0.6, 1, 0.8, 0.95, 0.55][i];
      bar.style.height = Math.max(3, Math.round(14 * lvl * k)) + "px";
    });
    const s = st.stats || {};
    $("stats").textContent = s.moves ? `${s.done} of ${s.moves} moves done` : "";
  }

  function renderTable(st) {
    const t = st.table || {};
    const holder = $("holder");
    const holes = t.holes || [];
    if (holder.childElementCount !== holes.length) {
      holder.textContent = "";
      for (const h of holes) {
        const slot = el("div", "hole-slot");
        const btn = el("button");
        btn.dataset.hole = h.name;
        btn.addEventListener("click", () => cycleSimPill(h.name));
        slot.append(btn, el("span", null, h.name));
        holder.appendChild(slot);
      }
    }
    holes.forEach((h, i) => {
      const btn = holder.children[i].querySelector("button");
      btn.classList.toggle("editable", !!st.sim);
      btn.title = st.sim ? "Click to change the pretend pill" : (h.occupied ? `${h.color || "unknown"} pill` : "empty");
      const key = h.occupied ? (h.color || "?") + (h.uncertain ? "?" : "") : "";
      if (btn.dataset.key === key) return;
      btn.dataset.key = key;
      btn.textContent = "";
      if (h.occupied) {
        const bead = el("span", "bead" + (h.uncertain ? " unsure" : ""));
        bead.style.background = pillColor(h.color);
        btn.appendChild(bead);
      }
    });
    const bins = $("bins");
    const n = t.n_bins || 2;
    if (bins.childElementCount !== n) {
      bins.textContent = "";
      for (let i = 1; i <= n; i++) {
        const b = el("div", "bin");
        const head = el("div", "bin-head");
        head.append(el("b", null, "Bin " + i), el("span", "cnt", "empty"));
        b.append(head, el("div", "bin-pills"));
        bins.appendChild(b);
      }
    }
    for (let i = 1; i <= n; i++) {
      const info = (t.bins || {})[String(i)] || { seen: [], moved: 0 };
      const pills = info.seen || [];
      const unsure = info.unsure || [];                  // 17 Dec: found, the vision model still checks it
      const b = bins.children[i - 1];
      const key = pills.join(",") + "/" + unsure.join(",") + "/" + (info.moved || 0);
      if (b.dataset.key === key) continue;
      b.dataset.key = key;
      b.title = t.whole_table ? "What the camera sees in this bin" : "Pills the arm put here";
      let note = b.querySelector(".bin-moved");
      if (!note) { note = el("div", "bin-moved"); b.appendChild(note); }
      note.textContent = info.moved ? info.moved + " moved here this session" : "";
      b.querySelector(".cnt").textContent = (pills.length ? `${pills.length} pill${pills.length > 1 ? "s" : ""}` : "empty")
        + (unsure.length ? ` (+${unsure.length} checking)` : "");
      const box = b.querySelector(".bin-pills");
      box.textContent = "";
      pills.forEach((c) => box.appendChild(pillDot(c)));
      unsure.forEach(() => { const d = pillDot("unknown"); d.classList.add("checking"); d.title = "Checking if this is a pill"; box.appendChild(d); });
    }
    const loose = t.loose || [];
    const lb = $("loose");
    const lkey = loose.map((x) => x.color + x.place + (x.unsure ? "?" : "")).join("|");
    if (lb.dataset.key !== lkey) {
      lb.dataset.key = lkey;
      lb.textContent = "";
      lb.classList.toggle("hidden", !loose.length);
      if (loose.length) {
        lb.appendChild(el("b", null, "Elsewhere"));
        for (const x of loose) {
          const it = el("span", "item");
          if (x.checked) it.title = "Vision model: " + x.checked;
          const dot = pillDot(x.unsure ? "unknown" : x.color);
          if (x.unsure) { dot.classList.add("checking"); it.title = "Checking if this is a pill"; }
          it.append(dot, el("span", null, (x.unsure ? "something " : "") + (x.place || "loose")));
          lb.appendChild(it);
        }
        lb.appendChild(el("span", "muted", "(seen; the arm picks from the holder)"));
      }
    }
    const pillsLeft = holes.filter((h) => h.occupied).length;
    $("table-note").textContent = holes.length ? (pillsLeft ? `${pillsLeft} pill${pillsLeft > 1 ? "s" : ""} in the holder` : "holder empty") : "";
  }

  function cycleSimPill(hole) {
    if (!S.sim) return;
    const h = ((S.table || {}).holes || []).find((x) => x.name === hole);
    const cur = h && h.occupied ? (h.color || "") : "";
    const nxt = SIM_CYCLE[(SIM_CYCLE.indexOf(cur) + 1) % SIM_CYCLE.length];
    post("/api/table", { text: nxt ? `!put ${nxt} ${hole}` : `!take ${hole}` });
  }

  // camera overlay: holes and bins drawn on the picture (crisp at any size)
  function drawOverlay() {
    const svg = $("overlay");
    if (!layout || cam !== "overhead") { svg.innerHTML = ""; return; }
    const [w, h] = layout.size || [640, 480];
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const holes = ((S.table || {}).holes || []);
    const active = (S.queue || {}).active;
    const r = Math.max(8, (layout.radius || 12) + 4);
    let out = "";
    const area = layout.area || [];
    if (area.length > 2) out += '<polygon class="area" points="' + area.map((p) => p.join(",")).join(" ") + '"/>';
    for (const sp of ((S.table || {}).spots || [])) {
      if (sp.unsure) continue;                           // drawn once the vision model said "pill"
      const rr = Math.max(7, sp.r + 5);
      out += '<circle class="spot-ring" cx="' + sp.x + '" cy="' + sp.y + '" r="' + rr + '"/>';
      out += '<circle class="spot" cx="' + sp.x + '" cy="' + sp.y + '" r="' + rr + '" stroke="' + pillColor(sp.color) + '"/>';
    }
    for (const [n, box] of Object.entries(layout.bins || {})) {
      const [x1, y1, x2, y2] = box;
      const hot = active && String(active.bin) === n;
      out += `<rect class="bin" x="${Math.min(x1, x2)}" y="${Math.min(y1, y2)}" width="${Math.abs(x2 - x1)}" height="${Math.abs(y2 - y1)}" rx="8" ${hot ? 'style="stroke:#fff;stroke-width:3"' : ""}/>`;
      out += `<text class="label" x="${Math.min(x1, x2) + 6}" y="${Math.min(y1, y2) - 7}">bin ${n}</text>`;
    }
    for (const [name, xy] of Object.entries(layout.holes || {})) {
      const st = holes.find((x) => x.name === name) || {};
      const [x, y] = xy;
      if (st.occupied) out += `<circle class="hole" cx="${x}" cy="${y}" r="${r}" stroke="${pillColor(st.color)}"/>`;
      else out += `<circle class="hole hole-empty" cx="${x}" cy="${y}" r="${r}"/>`;
      if (active && active.hole === name) out += `<circle class="target" cx="${x}" cy="${y}" r="${r + 7}"/>`;
    }
    out += drawPlan(r);
    svg.innerHTML = out;
    renderWhy();
  }

  // 8 Dec: what the robot is about to do, drawn on the picture: a ring around every pill it will
  // take (numbered, an arrow to its bin; the one being moved now pulses yellow), a dashed ring for a
  // proposal that waits for yes / no, and a hand it sees (red = in the arm's way)
  function drawPlan(r) {
    const plan = S.plan || {};
    const holes = layout.holes || {};
    const pos = (s) => (s.xy ? s.xy : holes[s.hole]);
    const binC = (b) => {
      const box = (layout.bins || {})[String(b)];
      return box ? [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] : null;
    };
    const R = r + 9;
    let out = "<defs>" + ["w:#ffffff", "y:#fde047", "c:#67e8f9"].map((m) => {
      const [id, col] = m.split(":");
      return `<marker id="arr-${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="${col}"/></marker>`;
    }).join("") + "</defs>";
    const arrow = (p, b, cls, mk) => {
      const c = binC(b);
      if (!c) return "";
      const dx = c[0] - p[0], dy = c[1] - p[1], d = Math.hypot(dx, dy) || 1;
      const x1 = p[0] + dx / d * (R + 2), y1 = p[1] + dy / d * (R + 2);
      const x2 = c[0] - dx / d * 14, y2 = c[1] - dy / d * 14;
      return `<line class="plan-arrow ${cls}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" marker-end="url(#arr-${mk})"/>`;
    };
    for (const s of plan.proposal || []) {
      const p = pos(s);
      if (!p) continue;
      out += arrow(p, s.bin, "prop", "c");
      out += `<circle class="plan-ring prop" cx="${p[0]}" cy="${p[1]}" r="${R}"/>`;
      out += `<text class="plan-num prop" x="${p[0] + R + 3}" y="${p[1] - R + 4}">?</text>`;
    }
    for (const s of (plan.steps || []).slice().reverse()) {
      const p = pos(s);
      if (!p) continue;
      const cls = s.active ? "active" : "";
      out += arrow(p, s.bin, cls, s.active ? "y" : "w");
      out += `<circle class="plan-ring ${cls}" cx="${p[0]}" cy="${p[1]}" r="${R + (s.active ? 3 : 0)}"/>`;
      out += `<text class="plan-num" x="${p[0] - R - 13}" y="${p[1] - R + 4}">${s.n}</text>`;
    }
    const hand = ((S.table || {}).eyes || {}).hand;
    if (hand && hand.box) {
      const [x1, y1, x2, y2] = hand.box;
      out += `<rect class="hand-box ${hand.in_holder ? "way" : ""}" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="10"/>`;
      out += `<circle class="hand-tip" cx="${hand.tip[0]}" cy="${hand.tip[1]}" r="5"/>`;
      out += `<text class="label" x="${x1 + 6}" y="${Math.max(14, y1 - 6)}">${hand.in_holder ? "hand in the way - the arm waits" : (hand.pointing ? "pointing" : "hand")}</text>`;
    }
    return out;
  }

  function renderWhy() {
    const plan = S.plan || {};
    const cap = $("why-caption");
    const held = !!(plan.held || (S.arm || {}).held);
    const proposing = (plan.proposal || []).length > 0;
    let label = "Why", txt = plan.why || "";
    if (held) { label = "Waiting"; txt = "A hand is in my way. I go on when it is gone (or say continue)."; }
    else if (proposing) { label = "Proposal"; txt = plan.question || plan.why || ""; }   // the question already starts with the why
    cap.classList.toggle("hidden", !txt || cam !== "overhead");
    cap.classList.toggle("held", held);
    $("why-label").textContent = label;
    $("why-text").textContent = txt;
  }

  // ----------------------------------------------------------------- feed --
  function loadFeed() {
    fetch("/api/feed?since=" + feedSeen).then((r) => r.json()).then(addFeed).catch(() => {});
  }
  function addFeed(items) {
    const feed = $("feed");
    const atBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 80;
    for (const it of items || []) {
      if (it.id <= feedSeen) continue;
      feedSeen = it.id;
      feed.querySelector(".empty-feed")?.remove();
      if (it.who === "event") {
        const k = it.kind || "";
        let cls = "note";
        let icon = "";
        if (k === "step") {
          cls += it.outcome === "done" ? " ok" : it.outcome === "estop" ? " stop" : " bad";
          icon = it.outcome === "done" ? "✓ " : "! ";
        } else if (k === "estop") { cls += " stop"; icon = "■ "; }
        else if (k === "ready" || k === "home") cls += " ok";
        feed.appendChild(el("div", cls, icon + it.text));
      } else {
        const quick = it.who === "person" && ["stop", "pause", "resume", "cancel", "home"].includes(it.result);
        const m = el("div", "msg " + it.who + (it.who === "robot" && it.priority === 0 ? " safety" : "") + (quick && it.result === "stop" ? " quick" : ""));
        m.appendChild(document.createTextNode(it.text));
        const src = it.who === "person" ? ({ voice: "spoken", keyboard: "typed", button: "button" }[it.source] || "") : "";
        m.appendChild(el("span", "meta", (src ? src + " · " : "") + hhmm(it.t)));
        feed.appendChild(m);
      }
    }
    if (!feed.childElementCount) feed.appendChild(el("div", "empty-feed", "Say something, or type a command below."));
    if (atBottom || (items || []).some((i) => i.who === "person")) {
      if ((items || []).length > 3) feed.style.scrollBehavior = "auto";   // first fill: jump, no slow scroll
      feed.scrollTop = feed.scrollHeight;
      feed.style.scrollBehavior = "";
    }
  }

  // ------------------------------------------------------------- commands --
  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("input");
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    if (S.sim && text.startsWith("!")) {
      post("/api/table", { text }).then((r) => r.result && toast(r.result));
      return;
    }
    post("/api/say", { text });
  });
  document.querySelectorAll(".hint").forEach((h) => h.addEventListener("click", () => {
    post("/api/say", { text: h.textContent });
  }));
  function stopNow() {
    const b = $("btn-stop");
    b.classList.remove("flash"); void b.offsetWidth; b.classList.add("flash");
    post("/api/stop");
  }
  $("btn-stop").addEventListener("click", stopNow);
  $("btn-pause").addEventListener("click", (e) => post("/api/control", { action: e.currentTarget.dataset.action || "pause" }));
  $("btn-cancel").addEventListener("click", () => post("/api/control", { action: "cancel" }));
  $("btn-home").addEventListener("click", () => post("/api/control", { action: "home" }));
  $("btn-mic").addEventListener("click", () => {
    const muted = $("btn-mic").getAttribute("aria-pressed") === "true";
    post("/api/mute", { on: !muted });
  });
  // push-to-talk: hold the Talk button (mouse / touch) or the space bar while you speak
  let talking = false;
  function talkDown() { if (!talking) { talking = true; $("btn-talk").classList.add("on"); post("/api/talk", { down: true }); } }
  function talkUp() { if (talking) { talking = false; post("/api/talk", { down: false }); } }
  const tb = $("btn-talk");
  tb.addEventListener("pointerdown", (e) => { e.preventDefault(); tb.setPointerCapture?.(e.pointerId); talkDown(); });
  ["pointerup", "pointercancel", "lostpointercapture"].forEach((ev) => tb.addEventListener(ev, talkUp));
  const typing = () => document.activeElement === $("input");
  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space" || view !== "console" || typing() || !(S.mic || {}).ptt) return;
    e.preventDefault();
    if (!e.repeat) talkDown();
  });
  document.addEventListener("keyup", (e) => {
    if (e.code !== "Space" || !talking) return;
    e.preventDefault();
    talkUp();
  });
  window.addEventListener("blur", talkUp);
  document.querySelectorAll(".seg").forEach((s) => s.addEventListener("click", () => {
    cam = s.dataset.cam;
    document.querySelectorAll(".seg").forEach((x) => x.classList.toggle("active", x === s));
    $("video").src = videoUrl();
    drawOverlay();
  }));
  $("btn-end").addEventListener("click", () => $("modal").classList.remove("hidden"));
  $("modal-cancel").addEventListener("click", () => $("modal").classList.add("hidden"));
  $("modal-ok").addEventListener("click", () => {
    $("modal").classList.add("hidden");
    post("/api/end").then(() => show("ended"));
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!$("modal").classList.contains("hidden")) { $("modal").classList.add("hidden"); return; }
      // the real arm has a system-wide Esc key stop already; here only when it is not running
      if (view === "console" && !S.key_stop) stopNow();
    } else if (e.key === "/" && view === "console" && document.activeElement !== $("input")) {
      e.preventDefault(); $("input").focus();
    }
  });

  // ----------------------------------------------------------- connection --
  function connect() {
    const es = new EventSource("/api/stream?since=" + feedSeen);
    es.addEventListener("state", (e) => onState(JSON.parse(e.data)));
    es.addEventListener("feed", (e) => addFeed(JSON.parse(e.data)));
    es.addEventListener("ended", () => { es.close(); show("ended"); });
    es.onerror = () => {
      es.close();
      if (view === "ended") return;
      fetch("/api/state").then((r) => r.json()).then(() => setTimeout(connect, 500))
        .catch(() => { if (view === "console" || view === "ready") show("ended"); else setTimeout(connect, 1500); });
    };
  }
  function poll() {
    fetch("/api/state").then((r) => r.json()).then(onState).catch(() => {});
    fetch("/api/feed?since=" + feedSeen).then((r) => r.json()).then(addFeed).catch(() => {});
  }
  fetch("/api/state").then((r) => r.json()).then((st) => {
    if (st.stage === "ready" || st.stage === "closing") view = "";   // reloaded page: straight to the console
    onState(st);
    if (STATIC) setInterval(poll, 500); else connect();
  }).catch(() => setTimeout(STATIC ? poll : connect, 1000));
})();

"use strict";
const $ = (id) => document.getElementById(id);
const make = (tag, text) => {
  const e = document.createElement(tag);
  e.textContent = text;
  return e;
};
const write = (id, s) => ($(id).textContent = s);
const row = (parent, style = "row") => {
  const e = make("div", "");
  e.className = style;
  parent.append(e);
  return e;
};
const button = (parent, text, action, style = "") => {
  const e = make("button", text);
  e.className = style;
  e.onclick = action;
  parent.append(e);
  return e;
};
const preview = (parent, data) => {
  let i = new Image();
  i.src = "data:image/png;base64," + data;
  i.alt = "Normalized ink";
  parent.append(i);
};
let token = location.hash.slice(1);
sessionStorage.removeItem("launch");
history.replaceState(null, "", "/");
let state,
  info,
  timer,
  selection,
  anchor,
  scan,
  edit,
  raw,
  current = "compare",
  generation = 0;
const canvas = $("source"),
  ctx = canvas.getContext("2d");
const pages = {
  compare: [
    "01 / WORKBENCH",
    "Compare signatures",
    "Start with a single mark. Review the closest profiles and recurring unknowns before saving a link.",
  ],
  library: [
    "02 / MEMORY",
    "Your collection",
    "Open a record to inspect its history. You can give an unknown group a name once you verify it.",
  ],
  research: [
    "03 / PUBLIC CONTEXT",
    "Discover sources",
    "Compare a mark with public references or research an organization on the document.",
  ],
  activity: [
    "04 / CONTROLS",
    "Learning & activity",
    "See how confirmed examples affect future suggestions.",
  ],
};
function error(e) {
  write($("gate").hidden ? "notice" : "gateError", e.message || String(e));
  if ($("gate").hidden) window.scrollTo(0, 0);
}
window.onunhandledrejection = (e) => {
  e.preventDefault();
  error(e.reason);
};
async function api(action, data = {}) {
  let r = await fetch("/api/" + action, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-QuillPair": token || "" },
    body: JSON.stringify(data),
  });
  if (r.status === 401) {
    location.reload();
    throw Error("Session expired.");
  }
  if (!r.ok) {
    if (r.status === 403) {
      const message = await r.json().catch(() => ({}));
      throw Error(message.error || "Access refused. Check the launch mode and browser session.");
    }
    if (r.status === 413)
      throw Error("The crop is too large. Select a smaller region.");
    throw Error((await r.json()).error);
  }
  if (!["lock", "info", "security"].includes(action)) {
    clearTimeout(timer);
    timer = setTimeout(lock, 600000);
  }
  return r.json();
}
async function lock() {
  try {
    await api("lock");
  } finally {
    location.reload();
  }
}
$("lock").onclick = lock;
async function init() {
  info = await api("info");
  $("lensDirect").hidden = !info.online;
  token = "";
  $("geminiBox").hidden = !info.gemini;
  $("networkHint").hidden = info.online;
  if (!info.online) {
    for (const id of ["searchNow","onlineOK","search","web","onlineCatalog","catalogConsent","url"])
      $(id).disabled = true;
    $("lensOK").disabled = true;
  }
  write(
    "gateTitle",
    info.exists ? "Unlock your vault" : "Create a local vault",
  );
  write(
    "gateHelp",
    info.exists
      ? "Enter your passphrase to reopen saved profiles and recurring marks."
      : "Choose at least 12 characters. Keep the passphrase somewhere safe. It cannot be recovered.",
  );
  $("repeatRow").hidden = info.exists;
  write("unlock", info.exists ? "Unlock workspace →" : "Create workspace →");
  write("engine", info.engine + " · Local storage");
  write(
    "model",
    info.engine +
      " · " +
      (info.engine.startsWith("Synthetic CNN")
        ? "Generated curves only. Separate local demo collection. Use fictional samples."
        : info.engine.includes("CNN")
        ? "V2 checkpoint with 4,224 features. Suggestions require independent review."
        : "Visual features only. No checkpoint loaded."),
  );
  write(
    "ocrStatus",
    info.ocr
      ? "Local Tesseract OCR available. Copy only the words you want to share."
      : "Tesseract unavailable. Type a public clue directly below.",
  );
}
$("login").onsubmit = async (e) => {
  e.preventDefault();
  if (!info) return;
  if (!info.exists && $("pass").value !== $("repeat").value)
    return error(Error("Passphrases do not match."));
  $("unlock").disabled = true;
  try {
    state = await api("unlock", { password: $("pass").value });
    $("gate").hidden = true;
    $("workspace").hidden = false;
    refresh();
    page("compare");
  } finally {
    $("login").reset();
    $("unlock").disabled = false;
  }
};
function page(id) {
  current = id;
  if (id === "activity") showAlerts();
  if (id === "library") renderCard();
  resetLens();
  if (id !== "research") stopBatch = true;
  write("notice", "");
  ["eyeline", "title", "sub"].forEach((k, i) => write(k, pages[id][i]));
  document.querySelectorAll(".page").forEach((e) => (e.hidden = e.id !== id));
  document
    .querySelectorAll("[data-page]")
    .forEach((e) => e.classList.toggle("on", e.dataset.page === id));
  window.scrollTo(0, 0);
}
document
  .querySelectorAll("[data-page]")
  .forEach((e) => (e.onclick = () => page(e.dataset.page)));
function invalidate() {
  $("photoResult").replaceChildren();
  $("cropLens").close();
  $("directPreview").removeAttribute("src");
  $("remoteResults").replaceChildren();
  write("picked", "Choose a mark in Compare first.");
  scan = null;
  resetWords();
  $("myEvidence").replaceChildren();
  $("myEvidence").hidden = true;
  $("handle").value = "";
  $("accountPanel").open = false;
  clearPublic();
  $("sample").removeAttribute("src");
  $("results").hidden = true;
  $("empty").hidden = false;
  $("ranks").replaceChildren();
  write("notice", "");
}
function clear() {
  generation++;
  raw = null;
  anchor = selection = null;
  canvas.width = 1;
  canvas.height = 1;
  canvas.hidden = true;
  $("blank").hidden = false;
  $("cropActions").hidden = true;
  $("permission").checked = false;
  $("doc").value = "";
  $("file").value = "";
  invalidate();
}
$("clear").onclick = () => {
  clear();
  api("discard");
};
$("add").onclick = () => {
  clear();
  page("compare");
};
$("browse").onclick = $("replace").onclick = () => $("file").click();
function paint() {
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(raw, 0, 0, canvas.width, canvas.height);
  if (selection) {
    ctx.strokeStyle = "#118959";
    ctx.lineWidth = Math.max(2, canvas.width / 260);
    ctx.strokeRect(...selection);
  }
  write(
    "size",
    (selection ? selection.slice(2) : [canvas.width, canvas.height]).join(
      " × ",
    ),
  );
}
function show(image) {
  raw = image;
  canvas.width = raw.width;
  canvas.height = raw.height;
  canvas.hidden = false;
  $("blank").hidden = true;
  $("cropActions").hidden = false;
  paint();
}
async function load(f) {
  if (!f) return;
  clear();
  const id = generation;
  if (
    f.size > 12000000 ||
    !["image/png", "image/webp", "image/jpeg"].includes(f.type)
  )
    throw Error("Choose a PNG, JPEG or WebP under 12 MB.");
  const bitmap = await createImageBitmap(f);
  if (id !== generation) {
    bitmap.close();
    return;
  }
  if (bitmap.width * bitmap.height > 24000000) {
    bitmap.close();
    throw Error("Use an image below 24 megapixels.");
  }
  const k = Math.min(1, 2400 / Math.max(bitmap.width, bitmap.height)),
    c = document.createElement("canvas");
  c.width = Math.round(bitmap.width * k);
  c.height = Math.round(bitmap.height * k);
  c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
  bitmap.close();
  show(c);
}
$("file").onchange = (e) => load(e.target.files[0]);
$("drop").ondragover = (e) => e.preventDefault();
$("drop").ondrop = (e) => {
  e.preventDefault();
  load(e.dataTransfer.files[0]);
};
document.querySelectorAll("[data-demo]").forEach(
  (b) =>
    (b.onclick = () => {
      clear();
      const key = b.dataset.demo,
        c = document.createElement("canvas");
      c.width = 550;
      c.height = 170;
      const g = c.getContext("2d");
      g.strokeStyle = "#123b62";
      g.lineWidth = 4;
      g.lineCap = "round";
      g.lineJoin = "round";
      let path =
        key === "c"
          ? "M52 110Q88 27 119 92T165 69T210 105L236 34L220 126Q274 35 301 93T369 82T485 105 M85 138L449 120"
          : "M36 105C175 -28 195 13 84 98S76 156 141 88 161 99 155 112Q230 37 198 96T276 44C311 0 228 -7 254 130Q326 6 347 27C360 40 288 120 346 78Q376 51 362 90L413 54Q369 99 502 48M70 137Q222 95 510 109L334 128";
      if (key === "b") {
        g.transform(0.97, 0.016, -0.06, 0.95, 16, 6);
        g.lineWidth = 4.5;
        path = path.replace("198 96", "185 102").replace("254 130", "249 126");
      }
      g.stroke(new Path2D(path));
      show(c);
      $("permission").checked = true;
      $("doc").value = "Synthetic " + b.textContent;
    }),
);
function point(e) {
  let r = canvas.getBoundingClientRect();
  return [
    Math.min(
      canvas.width,
      Math.max(0, Math.round(((e.clientX - r.left) * canvas.width) / r.width)),
    ),
    Math.min(
      canvas.height,
      Math.max(0, Math.round(((e.clientY - r.top) * canvas.height) / r.height)),
    ),
  ];
}
canvas.onpointerdown = (e) => {
  generation++;
  invalidate();
  canvas.setPointerCapture(e.pointerId);
  anchor = point(e);
};
canvas.onpointermove = (e) => {
  if (!anchor) return;
  let [x, y] = point(e),
    [a, b] = anchor;
  selection = [
    Math.min(x, a),
    Math.min(y, b),
    Math.abs(x - a),
    Math.abs(y - b),
  ];
  paint();
};
canvas.onpointerup = canvas.onpointercancel = () => {
  anchor = null;
};
$("recrop").onclick = () => {
  generation++;
  invalidate();
  selection = null;
  paint();
};
$("permission").onchange = $("doc").oninput = () => {
  generation++;
  invalidate();
};
function crop() {
  if (!raw) throw Error("Choose an image first.");
  const [x, y, w, h] = selection || [0, 0, raw.width, raw.height];
  if (Math.min(w, h) < 31) throw Error("Select a larger area.");
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  let g = c.getContext("2d");
  g.fillStyle = "white";
  g.fillRect(0, 0, w, h);
  g.drawImage(raw, x, y, w, h, 0, 0, w, h);
  return c.toDataURL().split(",")[1];
}
$("lensDirect").onclick = () => {
  if (!info?.online) return;
  $("directPreview").src = "data:image/png;base64," + crop();
  $("cropLens").showModal();
};
$("closeDirect").onclick = () => $("cropLens").close();
$("cropLens").onclose = () => $("directPreview").removeAttribute("src");
$("photo").onclick = async () => {
  if (!$("permission").checked || !raw) throw Error("Choose a crop and confirm permission.");
  const box = $("photoResult"), id = generation;
  const source = crop();
  box.replaceChildren();
  $("photo").disabled = true;
  try {
    const data = await api("photo",{permission:true,image:source});
    if (generation !== id || !raw || crop() !== source || !state) return;
    box.append(make("b","Experimental preview · no links or saves"));
    preview(box,data.preview);
    box.append(make("p","Correction may remove dots or change strokes. Check the original. Closest shapes only."));
    for (const item of data.rows) {
      const group = state.groups.find(g=>g.id === item.id);
      if (group) box.append(make("p",group.name+" · "+item.score.toFixed(3)));
    }
  } finally { $("photo").disabled = false; }
};
$("scan").onclick = async () => {
  invalidate();
  if (!$("permission").checked)
    throw Error("Confirm permission to use this sample.");
  const id = generation;
  $("scan").disabled = true;
  write("scan", "Comparing…");
  try {
    const result = await api("scan", {
      permission: true,
      image: crop(),
      doc: $("doc").value,
    });
    if (id !== generation) return;
    scan = result;
    resetWords();
    write("cleanup", ({
      thin: "Thin strokes detected · preserved original",
      clean: "Low impulse noise · preserved original",
      uncertain: "Uncertain stroke width · preserved original",
      median3: "Impulse noise detected · applied 3 × 3 median filter",
      legacy: "Existing saved copy · kept original processing"
    })[scan.cleanup] || "");
    renderCard();
    clearPublic();
    write("picked", "Current crop: " + ($("doc").value || "Untitled"));
    $("sample").src = "data:image/png;base64," + scan.preview;
    $("empty").hidden = true;
    $("results").hidden = false;
    let same = scan.rows.some((r) => r.duplicate);
    $("create").hidden = $("unknown").hidden = same;
    const decision = scan.decision;
    const messages = {
      empty: ["First sample", "Save a named profile or start an anonymous record."],
      repeat: ["Previously saved mark", "The normalized pixels match a saved sample. A copy cannot establish authorship."],
      limited: ["More references needed", "Compare visually. The review rule needs two or more groups and five different samples in each."],
      close: ["Too close to call", "The two leading groups have similar scores. Keep the mark separate unless independently verified."],
      unresolved: ["No clear match", "Save as unknown to check for future appearances."],
      review: ["Candidate for review", "Check the source independently before linking. The review rule is experimental."]
    };
    const [title, help] = messages[decision.status];
    const panel = $("verdict");
    panel.dataset.status = decision.status;
    panel.replaceChildren(make("strong", title), make("p", help));
    if (decision.margin !== null) {
      panel.append(make("small", "Top score " + scan.rows[0].score.toFixed(4) +
        "   ·   Gap to second " + decision.margin.toFixed(4)));
      const details = make("details", "");
      details.append(make("summary","How to read these scores"),
        make("p","Cosine similarity measures shape. It is not a probability. The experimental rule uses a minimum score of 0.936268 and a gap of 0.0175. It was tuned with 30 profiles and five examples each. Error rates in this collection are unknown."));
      panel.append(details);
    }
    if (same) {
      const group = state.groups.find(g => g.id === scan.rows[0].id);
      panel.append(make("b",group.name),make("p",[group.org,group.role,group.place].filter(Boolean).join(" · ")));
      if (Object.keys(group.profiles || {}).length) profiles(panel,group);
      const seen = group.samples.flatMap(x => [x,...(x.seen || [])]).sort((a,b)=>b.date.localeCompare(a.date));
      panel.append(make("small","Last seen in " + seen[0].doc + " · " + new Date(seen[0].date).toLocaleString()));
      button(panel, "Log repeat in " + group.id, () => {
        if (confirm("Record this document and time without adding another training example?"))
          return mutate("sighting", {candidate: scan.id, group:group.id, confirmed:true});
      }, "main");
    }
    const learned = [...scan.rows]
      .filter((r) => r.learned !== null)
      .sort((a, b) => b.learned - a.learned);
    if (learned.length && !same && decision.status === "review")
      $("ranks").append(
        make(
          "p",
          "Adaptive suggestion among trained profiles: " +
            state.groups.find((g) => g.id === learned[0].id).name,
        ),
      );
    let target = $("ranks");
    for (const [rank, r] of scan.rows.entries()) {
      if (rank === (same ? 1 : 5)) {
        target = make("details","");
        target.append(make("summary", "Other groups (" + (scan.rows.length - rank) + ")"));
        $("ranks").append(target);
      }
      let g = state.groups.find((g) => g.id === r.id),
        box = row(target, "entry"),
        line = row(box, "row spread");
      line.append(
        make("b", g.name),
        make("span", g.id + " · " + r.score.toFixed(3)),
      );
      box.append(make("small", (g.kind === "person" ? "Profile" : "Anonymous group") +
        " · " + g.samples.length + " distinct · " + repeats(g) + " repeats"));
      if (g.org || g.place)
        box.append(make("small", [g.org, g.place].filter(Boolean).join(" · ")));
      let pair = row(box, "row spread");
      preview(pair, r.preview);
      if (!same)
        button(pair, "Confirm link", async () => {
          if (
            confirm(
              "Independently verified this belongs to " +
                g.name +
                "? This will update the group.",
            )
          )
            await mutate("link", {
              group: g.id,
              candidate: scan.id,
              confirmed: true,
            });
        });
      button(pair, "Details", () => {
        page("library");
        $("filter").value = g.id;
        cards();
      });
      box.append(
        make(
          "small",
          "Group mean cosine above · closest example " + r.closest.toFixed(3),
        ),
      );
    }
  } finally {
    $("scan").disabled = false;
    write("scan", "Compare signature →");
  }
};
async function mutate(action, extra = {}) {
  state = await api(action, { ...extra, rev: state.rev });
  $("sources").replaceChildren();
  clear();
  $("filter").value = "";
  refresh();
  page(action === "learning" ? "activity" : "library");
}
function form(g = null) {
  edit = g;
  write("editTitle", g ? "Edit " + g.id : "Create profile");
  $("profile").reset();
  $("person").value = g?.kind === "person" ? g.name : "";
  for (let k of ["org", "role", "place", "notes", "linkedin", "github"]) $(k).value = g?.[k] || "";
  $("editor").showModal();
}
$("create").onclick = () => form();
$("cancel").onclick = () => $("editor").close();
$("profile").onsubmit = async (e) => {
  e.preventDefault();
  const fields = { name: $("person").value.trim(), confirmed: true };
  if (!fields.name) return;
  for (let k of ["org", "role", "place", "notes", "linkedin", "github"]) fields[k] = $(k).value;
  $("save").disabled = true;
  try {
    await mutate(edit ? "edit" : "new", {
      ...fields,
      group: edit?.id,
      candidate: scan?.id,
    });
    $("editor").close();
  } catch (e) {
    alert(e.message);
  } finally {
    $("save").disabled = false;
  }
};
$("unknown").onclick = () =>
  mutate("new", { candidate: scan.id, confirmed: true });
function repeats(g) {
  return g.samples.reduce((n,x) => n + (x.seen || []).length, 0);
}
function cards() {
  const graph = $("graph");
  graph.replaceChildren();
  const list = $("cards");
  list.replaceChildren();
  let q = $("filter").value.trim().toLowerCase();
  for (let g of [...state.groups].reverse()) {
    if (![g.id, g.org, g.name, g.place].join(" ").toLowerCase().includes(q))
      continue;
    let branch = row(graph, "branch");
    button(branch, g.name, () => {
      $("filter").value = g.id;
      cards();
    });
    const docs = row(branch, "tree");
    for (let s of g.samples) {
      const node = make("span", s.doc);
      node.title = new Date(s.date).toLocaleString();
      docs.append(node);
    }
    let box = make("article", "");
    box.className = "card";
    list.append(box);
    let line = row(box, "row spread");
    line.append(
      make(
        "small",
        g.id + " / " + (g.kind === "person" ? "Profile" : "Unknown"),
      ),
      make("small", g.samples.length + " distinct · " + repeats(g) + " repeats"),
    );
    box.append(
      make("h3", g.name),
      make("p", [g.role, g.org, g.place].filter(Boolean).join(" · ")),
    );
    if (Object.keys(g.profiles || {}).length) profiles(box,g);
    if (g.kind === "person") box.append(make("small",g.samples.length >= 5 ? "Five-reference target reached" :
      (5-g.samples.length) + " more distinct marks for the experimental review rule"));
    if (g.notes) box.append(make("p", g.notes));
    const dates = g.samples.flatMap(s => [s.date, ...(s.seen || []).map(r => r.date)]).sort();
    box.append(make("small", "First seen " + new Date(dates[0]).toLocaleDateString() +
      " · Last seen " + new Date(dates.at(-1)).toLocaleString()));
    for (const source of g.sources || []) {
      const line = row(box,"row spread");
      const ref = make("a", "Context · " + source.title + " ↗");
      if (info.online) ref.href = source.url;
      ref.target = "_blank";
      ref.rel = "noopener noreferrer";
      line.append(ref);
      button(line,"Remove source", () => mutate("uncite",{group:g.id,entry:source.id,confirmed:true}),"soft");
    }
    if (g.kind === "unknown" && state.groups.some(x=>x.kind==="person")) {
      const bar = row(box,"row entry");
      const pick = make("select","");
      pick.setAttribute("aria-label","Resolve "+g.id);
      pick.add(new Option("Choose an existing profile",""));
      for (const x of state.groups.filter(x=>x.kind==="person"))
        pick.add(new Option(x.name+" · "+x.id,x.id));
      bar.append(pick);
      button(bar,"Resolve group",async () => {
        if (!pick.value) throw Error("Select a profile first.");
        if (confirm("Independently verified every mark? Move "+g.samples.length+" samples, sightings and sources from "+g.id+" to "+pick.selectedOptions[0].text+" and refit local learning?"))
          await mutate("resolve",{group:g.id,target:pick.value,confirmed:true});
      },"soft");
    }
    let actions = row(box);
    button(actions, g.kind === "person" ? "Edit" : "Assign identity", () =>
      form(g),
    );
    button(
      actions,
      "Delete",
      () => {
        if (confirm("Remove " + g.name + " and all its examples?"))
          mutate("delete", { group: g.id });
      },
      "danger",
    );
    if (g.kind === "person") button(actions, "Return to unknown", () => {
      if (confirm("Clear profile details, notes and sources? Samples, aliases and sightings stay. This group leaves adaptive learning."))
        return mutate("undo_name", {group:g.id, confirmed:true});
    }, "soft");
    for (let s of [...g.samples].reverse()) {
      let line = row(box, "entry row spread");
      preview(line, s.preview);
      let label = make("div", s.doc);
      label.append(make("small", new Date(s.date).toLocaleString()));
      line.append(label);
      if (g.samples.length > 1) button(line, "Separate", () => {
        if (confirm("Move this sample and its sightings to a new anonymous group?"))
          return mutate("split",{group:g.id, sample:s.id, confirmed:true});
      }, "soft");
      for (const seen of [...(s.seen || [])].reverse()) {
        const log = row(box, "row spread repeat");
        log.append(make("small", "Repeat · " + seen.doc + " · " + new Date(seen.date).toLocaleString()));
        button(log, "Undo repeat", () => mutate("forget",{group:g.id, sample:s.id, entry:seen.id, confirmed:true}), "soft");
      }
      if (g.samples.length > 1)
        button(
          line,
          "Remove",
          () => {
            if (confirm("Remove this link and refit the local ranking?"))
              mutate("remove", { group: g.id, sample: s.id });
          },
          "soft",
        );
    }
  }
  $("graphBox").hidden = !list.children.length;
  if (!list.children.length)
    list.append(make("p", "No matching records. Add a sample from Compare."));
}
$("filter").oninput = cards;
function refresh() {
  const n = state.groups.filter((g) => g.kind === "person").length;
  write(
    "status",
    n +
      (n === 1 ? " profile · " : " profiles · ") +
      (state.groups.length - n) +
      (state.groups.length-n === 1 ? " unknown · " : " unknowns · ") +
      info.engine + (info.online ? " · Online" : " · Offline"),
  );
  write("count", state.groups.length + (state.groups.length === 1 ? " group" : " groups"));
  cards();
  let m = state.learn;
  write(
    "toggle",
    m.enabled ? "Disable adaptive ranking" : "Enable adaptive ranking",
  );
  $("learning").replaceChildren(
    make(
      "p",
      "Each confirmed link updates the group average. Unknown groups stay out of supervised learning.",
    ),
    make(
      "p",
      m.limited ? "Adaptive ranking paused above 360 fitting examples. Centroid comparison is available." : !m.enabled
        ? "Adaptive ranking is off."
        : m.n
          ? "Leave-one-out check on " +
            m.n +
            " examples. Group averages got " +
            m.baseline +
            " right. The learned ranking got " +
            m.correct +
            " right. " +
            (m.active
              ? "Extra suggestion enabled."
              : "Keeping the group average ranking.")
          : "Needs two named profiles with at least three distinct samples each. Eligible profiles: " +
            m.eligible +
            ".",
    ),
    make(
      "small",
      "A local ridge classifier refits from up to 12 recent examples per eligible profile. Removing a sample refits it. This internal check does not establish accuracy on new writers.",
    ),
  );
  $("events").replaceChildren();
  for (let event of state.events) {
    let e = row($("events"), "entry row spread");
    e.append(
      make("b", event.action),
      make("small", new Date(event.time).toLocaleString()),
    );
  }
}
$("toggle").onclick = () => mutate("learning");
$("read").onclick = async () => {
  let res = await api("ocr", { image: crop() });
  $("ocr").value = res.text;
  $("approved").checked = false;
  page("research");
};
$("query").oninput = $("lang").onchange = () => {
  $("approved").checked = false;
  $("terms").replaceChildren();
};
$("suggest").onclick = async () => {
  const q = $("query").value.trim();
  if (!q || !confirm("Send this public organization or place to Gemini? Google may use the text. No personal details.\n\n" + q)) return;
  const box = $("terms");
  box.replaceChildren();
  $("suggest").disabled = true;
  try {
    const result = await api("suggest", {query:q, approved:true});
    if (q !== $("query").value.trim()) return;
    box.append(make("p","Unverified ideas · " + result.remaining + " attempts left"));
    for (const term of result.terms) {
      button(box,term,() => {
        $("query").value = term;
        $("query").oninput();
        $("query").focus();
      },"soft");
    }
  } finally {
    $("suggest").disabled = false;
  }
};
function query() {
  let q = $("query").value.trim();
  if (!$("approved").checked || q.length < 2 || /[@<>]/.test(q))
    throw Error("Review and approve a public query first.");
  return q;
}
$("web").onclick = () =>
  window.open(
    "https://www.google.com/search?q=" + encodeURIComponent(query()),
    "_blank",
    "noopener,noreferrer",
  );
$("search").onclick = async () => {
  const q = query();
  write("notice", "");
  $("sources").replaceChildren();
  $("search").disabled = true;
  try {
    const d = await api("lookup", {
      query: q,
      lang: $("lang").value,
      approved: true,
    });
    $("sources").append(
      make("p", d.results.length + " articles for “" + q + "”"),
    );
    for (let r of d.results) {
      let link = make("a", r.title + " ↗");
      link.href = r.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      $("sources").append(link, make("p", r.text));
      if (state.groups.length) {
        const bar = row($("sources"));
        const pick = make("select","");
        pick.setAttribute("aria-label","Record for this source");
        pick.add(new Option("Choose a record", ""));
        for (const g of state.groups) pick.add(new Option(g.id + " · " + g.name,g.id));
        bar.append(pick);
        button(bar,"Save context", () => {
          if (!pick.value) throw Error("Choose a record.");
          if (confirm("Save the article link as context only? This does not verify a signer."))
            return mutate("cite", {group:pick.value,title:r.title,url:r.url,confirmed:true});
        });
      }
    }
  } finally {
    $("search").disabled = false;
  }
};
$("url").oninput = () => ($("catalogConsent").checked = false);
async function runCatalog(remote) {
  const url = remote ? $("url").value.trim() : "";
  if (!scan) throw Error("Compare a signature first, then return to Discover.");
  if (remote && (!url || !$("catalogConsent").checked))
    throw Error("Check the source and confirm permission first.");
  const target = $("remoteResults"),
    id = scan.id;
  target.replaceChildren();
  let response = await api("catalog", { url, approved: true, candidate: id });
  if (scan?.id !== id) return;
  target.append(
    make(
      "p",
      remote ? "Source: " + url : "Source: bundled synthetic references",
    ),
  );
  for (let r of response.results) {
    let e = row(target, "row entry");
    preview(e, r.preview);
    e.append(make("b", r.alias), make("small", "Cosine " + r.score.toFixed(3)));
    if (Object.keys(r.profiles || {}).length) profiles(e,r);
  }
}
$("demoCatalog").onclick = () => runCatalog(false);
$("onlineCatalog").onclick = () => runCatalog(true);
async function showAlerts() {
  const data = await api("security");
  const list = $("alerts");
  list.replaceChildren();
  const entries = Object.entries(data.alerts).sort((a,b) => b[1].last - a[1].last);
  if (!entries.length) list.append(make("p","No alerts recorded this run."));
  for (const [label,item] of entries) {
    const line = row(list,"entry row spread");
    line.append(make("b",label + " × " + item.count),
      make("small",new Date(item.last * 1000).toLocaleString()));
  }
}
$("watchRefresh").onclick = showAlerts;

function renderCard() {
  const size = state.card.count;
  const matched = Boolean(scan && Object.keys(scan.personal).length);
  $("cardFields").hidden = size > 0;
  $("removeCard").hidden = !size;
  $("saveCard").disabled = !scan || matched || size >= 5;
  write("saveCard",size ? "Add current mark" : "Save my mark");
  $("myMatch").hidden = !matched;
  for (const id of ["myMatch", "cardStatus"]) {
    const box = $(id);
    box.replaceChildren();
    if (matched) {
      box.append(make("b","Saved copy · self-reported links"));
      profiles(box,{profiles:scan.personal});
    }
  }
  const personal = $("myEvidence");
  personal.replaceChildren();
  personal.hidden = !matched;
  if (matched) {
    personal.append(make("strong","Exact repeat on your private card"),
      make("p","You saved these links locally. They are separate from online results."));
    profiles(personal,{profiles:scan.personal});
  }
  $("cardStatus").append(make("p",size + "/5 saved" +
    (!scan ? " · Compare your own signature first." : size && !matched ? " · No exact repeat." : "")));
}
async function changeCard(remove) {
  if (!confirm(remove ? "Delete all personal card marks and links from the active vault?" :
    "This mark and the profile links are mine. Save this mark to my encrypted card?")) return;
  const id = scan?.id;
  const extra = remove ? {} : {candidate:id,linkedin:$("myLinkedin").value.trim(),github:$("myGithub").value.trim()};
  state = await api(remove ? "card_remove" : "card_add",{...extra,confirmed:true,rev:state.rev});
  $("myLinkedin").value = $("myGithub").value = "";
  if (scan) scan.personal = {};
  refresh();
  renderCard();
  if (!remove && scan?.id === id) $("cardStatus").append(make("small","Saved. Compare again to check your links."));
}
$("saveCard").onclick = () => changeCard(false);
$("removeCard").onclick = () => changeCard(true);

let stopBatch = false;
let publicRun = 0, nextPage = 0;
function resetLens() {
  $("lensOK").checked = false;
  $("savePreview").disabled = $("openLens").disabled = true;
  $("lensPanel").hidden = !scan;
  if (scan) $("lensPreview").src = "data:image/png;base64," + scan.preview;
  else $("lensPreview").removeAttribute("src");
}
$("lensOK").onchange = () => {
  $("savePreview").disabled = $("openLens").disabled = !scan || !$("lensOK").checked;
};
$("savePreview").onclick = () => {
  if (!scan || !$("lensOK").checked) return;
  const link = document.createElement("a");
  link.download = "quillpair-preview.png";
  link.href = "data:image/png;base64," + scan.preview;
  link.click();
};
$("openLens").onclick = () => {
  if (scan && $("lensOK").checked)
    window.open("https://images.google.com/", "_blank", "noopener,noreferrer");
};
$("searchNow").onclick = async () => {
  if (!scan || $("batchSearch").disabled) return;
  if (!confirm("Request up to 10 pages of Wikimedia records with public profile links? Wikimedia sees your IP and the collection request. Your image stays local.")) return;
  $("scope").value = "profiles";
  clearPublic();
  page("research");
  $("onlineOK").checked = true;
  await findPublic(0, true);
};
function clearPublic() {
  resetLens();
  publicRun++;
  stopBatch = true;
  $("stopBatch").hidden = true;
  $("batchSearch").disabled = !scan || !info?.online;
  nextPage = 0;
  $("onlineOK").checked = false;
  $("discover").disabled = !scan || !info?.online;
  $("nextBatch").disabled = false;
  $("moreBar").hidden = true;
  $("evidence").replaceChildren();
  write("progress", "");
  $("localMark").hidden = !scan;
  $("emptyOnline").hidden = Boolean(scan);
  if (scan) $("localPreview").src = "data:image/png;base64," + scan.preview;
  else $("localPreview").removeAttribute("src");
}
function external(parent, label, url) {
  if (!info.online) {
    parent.append(make("small",label+" · "+url));
    return;
  }
  const link = make("a", label + " ↗");
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  parent.append(link);
}
function profiles(parent, item) {
  const social = Object.entries(item.profiles || {});
  if (!social.length) {
    parent.append(make("small","No supported social link in this record."));
    return;
  }
  const links = row(parent, "row social");
  for (const [label, url] of social) external(links, label, url);
}
function resetWords() {
  $("wordsPanel").hidden = !scan;
  $("wordText").value = "";
  $("wordChoices").replaceChildren();
  $("wordResults").replaceChildren();
  $("findWords").disabled = !info?.online;
  write("wordsStatus","");
}
$("wordText").oninput = () => $("wordResults").replaceChildren();
$("readLetters").onclick = async () => {
  if (!scan) return;
  const id = scan.id;
  resetWords();
  $("readLetters").disabled = true;
  write("wordsStatus","Reading locally. The first load can take a moment…");
  try {
    const {terms} = await api("lettering",{candidate:id});
    if (scan?.id !== id) return;
    $("wordText").value = terms[0] || "";
    write("wordsStatus",terms.length ? "Possible readings · correct the text if needed." : "No readable text. Try the full word with a little space around it.");
    for (const term of terms) button($("wordChoices"),term,()=>{
      $("wordText").value = term;
      $("wordText").oninput();
    },"soft");
  } catch (e) {
    if (scan?.id === id) write("wordsStatus",e.message);
  } finally { $("readLetters").disabled = false; }
};
$("wordLanguage").onchange = () => {
  $("wordResults").replaceChildren();
  write("wordsStatus","");
};
$("findWords").onclick = async () => {
  const language = $("wordLanguage").value;
  const id = scan?.id;
  const q = $("wordText").value.trim();
  const box = $("wordResults");
  if (!id || !info?.online || q.length < 2) return write("wordsStatus","Enter public text in online mode.");
  if (!confirm("Send this text to " + language + ".wikipedia.org and look up returned public IDs on Wikidata? “" + q + "”")) return;
  box.replaceChildren();
  $("findWords").disabled = true;
  write("wordsStatus","Checking public sources…");
  try {
    const data = await api("public-cards",{language,query:q,candidate:id,approved:true});
    if (language !== $("wordLanguage").value || id !== scan?.id || q !== $("wordText").value.trim()) return;
    box.append(make("small",data.status+" Text search cannot verify a signer."));
    if (data.suggestion) button(box,"Use spelling · "+data.suggestion,()=>{
      $("wordText").value=data.suggestion;
      $("wordText").oninput();
    },"soft");
    const other=make("details","");
    other.append(make("summary","Other search results"));
    let extra=0;
    for (const result of data.results) {
      const primary=result.person && result.similarity >= 0.8;
      if (!primary) extra++;
      const panel=row(primary ? box : other,"outcome");
      panel.append(make("small",result.person ? "Person listed on Wikidata" : "Wikipedia article"),
        make("h3",result.title),make("p",result.text));
      const sources=row(panel,"row links");
      external(sources,"Wikipedia",result.url);
      if (result.source) external(sources,"Wikidata",result.source);
      if (result.person && Object.keys(result.accounts).length) {
        panel.append(make("small","Public links from Wikidata · ownership unverified"));
        const links=row(panel,"row social");
        for (const [key,url] of Object.entries(result.accounts))
          external(links,key==="Website" ? new URL(url).hostname : key,url);
      }
    }
    if (extra) {
      other.open=extra===data.results.length;
      box.append(other);
    }
    if (!data.results.length) box.append(make("p","No articles found. Check the spelling."));
  } catch(e) {
    if (language === $("wordLanguage").value && id === scan?.id && q === $("wordText").value.trim()) {
      box.append(make("p",e.message));
      external(box,"Search Wikipedia in browser","https://en.wikipedia.org/wiki/Special:Search?search="+encodeURIComponent(q));
    }
  } finally { if (scan?.id === id) write("wordsStatus",""); $("findWords").disabled = !info?.online; }
};
function presentPublic(data) {
  const target = $("evidence");
  target.replaceChildren();
  const count = data.compared;
  write("progress", count + " reference images compared · " + data.requested +
    " records returned · Page " + data.page + (data.cached ? " · In memory" : ""));
  const copies = data.results.filter(r => r.exact);
  const message = row(target, "outcome");
  if (!copies.length) {
    message.append(make("strong", "No matching image in this sample"),
      make("p", data.targeted
        ? (count ? "A public reference exists for this handle, but its normalized pixels differ. That can happen with a fresh signature." :
          "No signature was returned for that exact handle on Wikidata. The account may still exist.")
        : "No exact normalized copy among the references checked so far. Similar-looking records are hidden to avoid false attribution."));
    message.append(make("small","If you can see lettering, try Read lettering locally above. The reference search checks image copies only."));
  } else {
    message.append(make("strong","Same normalized image found"),
      make("p","These links describe the public copies. Anyone could have copied the image."));
  }
  for (const r of copies) {
    const card = row(target, "publiccard");
    const art = row(card,"publicart");
    preview(art, r.preview);
    const info = row(card,"publicinfo");
    info.append(make("small", (r.exact ? "Identical normalized pixels" : "Visual comparison") +
       " · Cosine " + r.score.toFixed(4)));
    const details = make("details","");
    info.append(make("h3",r.title),make("small","Links listed by Wikidata · account ownership unverified"));
    profiles(info,r);
    details.open = r.exact;
    details.append(make("summary","Sources and citation · " + r.qid));
    const anchors = row(details,"row links");
    external(anchors,"Wikidata",r.source);
    external(anchors,"Original file & license",r.file);

    if (state.groups.length) {
      const actions = row(details,"row cite");
      const pick = make("select","");
      pick.setAttribute("aria-label","Save reference to record");
      pick.add(new Option("Choose a record",""));
      for (const g of state.groups) pick.add(new Option(g.id + " · " +g.name,g.id));
      actions.append(pick);
      button(actions,"Save source",() => {
        if (!pick.value) throw Error("Choose a record first.");
        if (confirm("Save a public source for review? This will not assign a name or train the model."))
          return mutate("cite",{group:pick.value,url:r.source,title:r.title,confirmed:true});
      },"soft");
    }
    info.append(details);
  }
  if (count) {
    const credit = row(target,"row credit");
    credit.append(make("small","Reference previews normalized from Wikimedia Commons. See each file for credit and reuse terms."));
  }
  nextPage = data.page;
  $("moreBar").hidden = false;
  $("nextBatch").hidden = !data.more;
}
$("lookupAccount").onclick = async () => {
  const account = $("handle").value.trim();
  const mode = $("service").value;
  if (!scan || !info?.online) return write("progress","Start online and compare your crop first.");
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$/.test(account))
    return write("progress","Enter a public handle, without a URL.");
  if (!confirm("Send the " + $("service").selectedOptions[0].text + " handle “" + account + "” to Wikidata? Your image stays here.")) return;
  clearPublic();
  const run = publicRun;
  $("lookupAccount").disabled = true;
  write("progress","Checking Wikidata for this handle…");
  try {
    const result = await api("discover",{mode,account,index:0,candidate:scan.id,approved:true,share_handle:true});
    if (run === publicRun) presentPublic(result);
  } catch (e) {
    if (run === publicRun) write("progress","Account search interrupted. " + e.message);
  } finally {
    $("lookupAccount").disabled = false;
  }
};
$("handle").oninput = $("service").onchange = clearPublic;
async function findPublic(index, batch = false) {
  if (!scan || !$("onlineOK").checked) throw Error("Compare a crop and approve the collection request first.");
  $("evidence").replaceChildren();
  $("moreBar").hidden = true;
  const run = ++publicRun;
  const id = scan.id;
  stopBatch = false;
  $("stopBatch").hidden = !batch;
  $("batchSearch").disabled = $("discover").disabled = $("nextBatch").disabled = true;
  try {
    do {
      write("progress","Checking page " + (index+1) + ". Your crop stays local…");
      const data = await api("discover",{mode:$("scope").value,index,candidate:id,approved:true});
      if (run !== publicRun || scan?.id !== id) return;
      presentPublic(data);
      index = data.page;
      if (!batch || stopBatch || !data.more || index >= 10) break;
      $("nextBatch").disabled = true;
    } while (true);
  } catch(e) {
    if (run === publicRun) write("progress", "Search interrupted. " + e.message);
  } finally {
    if (run === publicRun) {
      $("stopBatch").hidden = true;
      $("batchSearch").disabled = $("discover").disabled = false;
      $("nextBatch").disabled = nextPage === 0 || nextPage >= 10 || $("nextBatch").dataset.end === "yes";
    }
  }
}
$("scope").onchange = $("clearHits").onclick = clearPublic;
$("onlineOK").onchange = () => { if (!$("onlineOK").checked) clearPublic(); };
$("discover").onclick = () => findPublic(0);
$("batchSearch").onclick = () => findPublic(0,true);
$("stopBatch").onclick = () => { stopBatch = true; };
$("nextBatch").onclick = () => findPublic(nextPage);
clearPublic();
$("discoverLink").onclick = () => page("research");
init();

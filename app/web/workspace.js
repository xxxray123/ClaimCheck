/* Claims and provider output are untrusted. Render all variable text as text nodes. */
"use strict";

const byId = id => document.getElementById(id);
const form = byId("verify");
const claim = byId("claim");
const method = byId("method");
const compare = byId("compare");
const results = byId("results");
const dialog = byId("reader");
const contents = byId("contents");
const modes = {dense: "Dense retrieval", hybrid_rerank: "Hybrid + rerank"};
const labels = {
  SUPPORT: ["Supported", "Supports", "CircleCheck", "support"],
  CONTRADICT: ["Contradicted", "Contradicts", "CircleX", "contradict"],
  NOT_ENOUGH_INFO: ["Insufficient evidence", "Insufficient evidence", "CircleMinus", "insufficient"],
  MIXED: ["Conflicting evidence", "Mixed", "TriangleAlert", "mixed"],
  failed: ["Verification failed", "Verification failed", "CircleAlert", "failed"]
};
const examples = [];
const abstracts = new Map();
let current = null;
let busy = false;

function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "/assets/icons.svg#" + name);
  svg.setAttribute("class", "icon" + (name === "LoaderCircle" ? " spinner" : ""));
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function button(className, action, ...children) {
  const control = el("button", className, ...children);
  control.type = "button";
  control.onclick = action;
  return control;
}

function badge(label, paper = false) {
  const [name, stance, glyph, tone] = labels[label ?? "failed"];
  return el("span", "badge " + tone, icon(glyph), paper ? stance : name);
}

function notice(message, tone = "", glyph = "Info") {
  return el("div", "notice " + tone, icon(glyph), el("span", "", message));
}

function openDialog(title, ...items) {
  byId("dialogTitle").textContent = title;
  contents.replaceChildren(...items);
  dialog.showModal();
  dialog.scrollTop = 0;
}

byId("close").onclick = () => dialog.close();
dialog.onclick = event => {
  if (event.target !== dialog) return;
  const box = dialog.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right ||
      event.clientY < box.top || event.clientY > box.bottom) dialog.close();
};

byId("help").onclick = () => openDialog("How it works",
  el("h3", "", "1. Choose a claim"),
  el("p", "", "Enter a single statement in English or open a saved SciFact example. Examples show previous Gemini results and cost nothing to explore."),
  el("h3", "", "2. Retrieve and verify"),
  el("p", "", "Dense retrieval finds papers with similar meanings. Hybrid + rerank combines keyword and vector search, then scores the best 20 candidates again. Each method sends its top five abstracts and your claim to the configured model when you press Verify claim. A new check may incur API charges. Compare modes checks both sets of papers."),
  el("h3", "", "3. Inspect the evidence"),
  el("p", "", "Select a paper to see its verdict. Open the abstract to read highlighted sentences in context. Sentence numbers start at 1 here and at 0 in the API."),
  el("p", "", "Insufficient evidence means these papers did not settle the claim. Failed checks can leave the verdict incomplete. When papers appear to disagree, compare their study populations, interventions and outcomes.")
);

async function openAbstract(doc) {
  openDialog("Paper abstract", el("h3", "title", doc.title), el("p", "", "Loading abstract…"));
  const target = el("div");
  contents.lastChild.replaceWith(target);
  try {
    let sentences = abstracts.get(doc.doc_id);
    if (!sentences) {
      const response = await fetch("/v1/documents/" + doc.doc_id);
      if (!response.ok) throw new Error();
      const paper = await response.json();
      if (paper.doc_id !== doc.doc_id || paper.title !== doc.title) throw new Error();
      sentences = paper.sentences;
      abstracts.set(doc.doc_id, sentences);
    }
    if (!target.isConnected) return;
    const citations = new Map(doc.evidences.map(item => [item.sent_idx, item.text]));
    const paragraph = el("p", labels[doc.label ?? "failed"][3]);
    for (const sentence of sentences) {
      const cited = citations.get(sentence.sent_idx) === sentence.text;
      const line = el(cited ? "mark" : "span", "", sentence.text.trim());
      paragraph.append(el("span", "citation", "[" + (sentence.sent_idx + 1) + "] "), line, " ");
    }
    target.append(paragraph);
    paragraph.querySelector("mark")?.scrollIntoView({block: "center"});
  } catch {
    target.append(notice("The abstract is unavailable. Check the SciFact database and try again.", "failed"));
  }
}

function renderPaper(doc, detail) {
  const tone = labels[doc.label ?? "failed"][3];
  const top = el("div", "detail-top", badge(doc.label, true),
    el("span", "", "SciFact #" + doc.doc_id),
    button("text-button", () => openAbstract(doc), icon("BookOpen"), "View abstract"));
  detail.replaceChildren(top, el("h3", "title", doc.title));
  if (doc.failure) {
    const reason = doc.failure === "guardrail" ? "The model response failed validation." : "The verification service did not return an answer.";
    detail.append(notice(reason + " This paper has no verdict.", "failed", "CircleAlert"));
    return;
  }
  if (doc.evidences.length) {
    detail.append(el("h4", "subhead", icon("Highlighter"), "Cited evidence"));
    for (const item of doc.evidences) {
      detail.append(el("blockquote", tone,
        el("span", "evidence-id", "Sentence " + (item.sent_idx + 1)),
        "“", el("mark", "", item.text.trim()), "”"));
    }
  } else {
    detail.append(notice("This paper provides insufficient evidence to support or contradict the claim."));
  }
  detail.append(el("div", "explanation", el("h4", "subhead", icon("MessageSquareText"), "Model rationale"),
    el("p", "", doc.rationale)));
}

function paperBrowser(response) {
  const papers = response.document_verdicts;
  const list = el("div", "list");
  const detail = el("article", "detail");
  const sort = el("select");
  sort.setAttribute("aria-label", "Sort papers");
  sort.add(new Option("Rank", "rank"));
  sort.add(new Option("Evidence first", "evidence"));
  const order = el("span", "", "By rank");
  const heading = el("div", "section-head", icon("FileText"), el("h3", "", "Retrieved papers"),
    el("span", "count", papers.length), el("label", "filter", order, icon("ChevronDown"), sort));
  const rows = el("div", "papers");
  const expand = button("show-papers text-button", () => {
    setExpanded(expand.getAttribute("aria-expanded") !== "true");
  });
  function setExpanded(open) {
    expand.setAttribute("aria-expanded", String(open));
    expand.replaceChildren(open ? "Hide list" : "Show list", icon("ChevronDown"));
  }
  setExpanded(false);
  heading.append(expand);
  list.append(heading, rows);
  const workspace = el("div", "workspace", list, detail);
  const controls = papers.map((doc, i) => {
    const [, stance, , tone] = labels[doc.label ?? "failed"];
    const row = button("paper " + tone, () => {
      choose(i);
      if (expand.offsetWidth) {
        setExpanded(false);
        expand.focus({preventScroll: true});
        heading.scrollIntoView({block: "nearest"});
      }
    }, el("span", "rank", String(i + 1).padStart(2, "0")),
    el("span", "", el("span", "paper-title", doc.title), el("span", "paper-label", stance)),
    icon("ChevronRight"));
    row.title = doc.title;
    return row;
  });
  function choose(index) {
    controls.forEach((ctrl, i) => ctrl.setAttribute("aria-pressed", String(index === i)));
    renderPaper(papers[index], detail);
    detail.append(metrics);
  }
  function showList() {
    const indices = papers.map((doc, i) => i);
    if (sort.value === "evidence") {
      indices.sort((a, b) => papers[b].evidences.length - papers[a].evidences.length);
    }
    order.textContent = sort.value === "rank" ? "By rank" : "Evidence first";
    rows.replaceChildren(...indices.map(i => controls[i]));
  }
  const meta = response.metadata;
  const usage = meta.token_usage;
  const metrics = el("div", "metrics", icon("Zap"), meta.llm_model, el("span", "separator", "·"),
    (usage.input_tokens + usage.output_tokens).toLocaleString("en-US") + " tokens");
  if (usage.estimated_cost_usd != null) {
    metrics.append(el("span", "separator", "·"), "Est. $" + usage.estimated_cost_usd.toFixed(5));
  }
  showList();
  sort.onchange = showList;
  const primary = papers.findIndex(doc => doc.evidences.length);
  choose(primary < 0 ? 0 : primary);
  return workspace;
}

function metadata(response) {
  const meta = response.metadata;
  const saved = current.saved ? "Saved example" : meta.cache_hit ? "Cached result" : "Live result";
  return el("div", "meta", icon(current.saved ? "BookOpen" : "Database"), saved,
    el("span", "separator", "·"), response.document_verdicts.length + " papers",
    el("span", "separator", "·"), icon("Clock3"), (meta.latency_ms.total_ms / 1000).toFixed(2) + " s");
}

function appendResult(host, heading, result) {
  if (!result) {
    host.append(notice("No result for this method yet. Submit the claim to run verification."));
    return;
  }
  if (result.pending) {
    host.append(el("div", "empty", icon("LoaderCircle"), "Retrieving papers and verifying evidence…"));
    return;
  }
  if (result.error) {
    host.append(el("div", "empty failed", icon("CircleAlert"), "Verification failed. " + result.error));
    return;
  }
  const docs = result.document_verdicts;
  if (result.metadata.llm_provider === "mock") {
    host.append(notice("The server is using a test model. Configure a live provider for a scientific verdict.", "mixed", "TriangleAlert"));
    return;
  }
  if (!docs.length) {
    host.append(el("div", "empty", icon("Search"), "No papers found. Try a more specific claim."));
    return;
  }
  heading.append(badge(result.claim_verdict), metadata(result));
  if (result.claim_verdict === "MIXED") {
    host.append(notice("The model found opposing answers. Compare the cited populations, methods and outcomes before treating this as a conflict.", "mixed", "TriangleAlert"));
  }
  if (result.status !== "ok") {
    const count = docs.filter(d => d.failure).length;
    const message = count + " of " + docs.length + " paper checks failed. " +
      (result.claim_verdict ? "The verdict uses the remaining papers." : "No reliable verdict is available. Try verifying again.");
    host.append(notice(message, "failed", "CircleAlert"));
  }
  host.append(paperBrowser(result));
}

function modesToShow() {
  return compare.checked ? Object.keys(modes) : [method.value];
}

function render() {
  results.replaceChildren();
  const hasClaim = Boolean(claim.value.trim());
  const comparing = compare.checked;
  const selector = modesToShow();
  const valid = current?.claim === claim.value.trim();
  method.disabled = comparing || busy;
  byId("clear").hidden = !claim.value;
  byId("submit").disabled = busy || !hasClaim;
  byId("submit").querySelector("span").textContent = busy ? "Verifying…" : comparing ? "Verify both" : "Verify claim";
  for (const [i, control] of Array.from(byId("examples").querySelectorAll("button")).entries()) {
    control.setAttribute("aria-pressed", String(valid && current.saved && current.claim === examples[i].claim));
  }
  const usage = byId("usage");
  usage.hidden = !hasClaim || (valid && current.saved);
  usage.textContent = comparing
    ? "Both methods check up to 10 papers in total. New model requests may incur charges."
    : "Verification checks up to 5 papers. New model requests may incur charges.";
  if (!valid) return;
  const heading = el("div", "result-head", el("h2", "", comparing ? "Mode comparison" : "Verification result"));
  results.append(heading);
  if (comparing) {
    const panels = el("div", "comparison");
    const left = current.dense?.document_verdicts;
    const right = current.hybrid_rerank?.document_verdicts;
    if (left && right) {
      const ids = new Set(left.map(doc => doc.doc_id));
      const shared = right.filter(doc => ids.has(doc.doc_id)).length;
      heading.append(el("div", "meta", icon("Layers"), shared + " shared papers"));
    }
    for (const name of selector) {
      const title = el("div", "panel-head", el("h3", "", modes[name]));
      const panel = el("section", "panel", title);
      panel.setAttribute("aria-label", modes[name]);
      appendResult(panel, title, current[name]);
      panels.append(panel);
    }
    results.append(panels);
  } else {
    appendResult(results, heading, current[method.value]);
  }
}

function chooseExample(example) {
  claim.value = example.claim;
  current = {...example, saved: true};
  resizeEntry();
  render();
  byId("announce").textContent = "Saved example loaded. " + example.claim;
}

function resizeEntry() {
  claim.style.height = "auto";
  claim.style.height = claim.scrollHeight + "px";
}

window.addEventListener("resize", resizeEntry);

claim.oninput = () => {
  resizeEntry();
  render();
};
byId("clear").onclick = () => {
  claim.value = "";
  current = null;
  claim.oninput();
  claim.focus();
};
compare.onchange = method.onchange = render;

async function verifyOne(text, mode) {
  try {
    const response = await fetch("/v1/verify", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({claim: text, mode, top_k: 5})
    });
    const data = await response.json();
    if (response.ok || data.status === "error") {
      if (!Array.isArray(data.document_verdicts) || data.claim !== text) {
        throw new Error("Unexpected response");
      }
      return data;
    }
    if (response.status === 422) return {error: "Check the claim length and text, then try again."};
    return {error: "The research service is unavailable. Try a saved example or retry later."};
  } catch {
    return {error: "Unable to reach the verification service. Check your connection and try again."};
  }
}

form.onsubmit = async event => {
  event.preventDefault();
  const text = claim.value.trim();
  if (!text || busy) return;
  busy = true;
  const controls = [claim, byId("clear"), compare, ...byId("examples").querySelectorAll("button")];
  const pending = modesToShow();
  if (current?.claim !== text || current.saved) current = {claim: text};
  controls.forEach(ctrl => ctrl.disabled = true);
  results.setAttribute("aria-busy", "true");
  byId("announce").textContent = "Verification started.";
  for (const name of pending) current[name] = {pending: true};
  render();
  try {
    const responses = await Promise.all(pending.map(mode => verifyOne(text, mode)));
    pending.forEach((name, index) => {
      current[name] = responses[index];
    });
  } finally {
    busy = false;
    controls.forEach(ctrl => ctrl.disabled = false);
    results.setAttribute("aria-busy", "false");
    render();
    byId("announce").textContent = results.innerText.slice(0, 220);
  }
};

byId("help").title = "Learn about the corpus, models and example results";
fetch("/assets/examples.json").then(response => response.json()).then(data => {
  for (const [id, sentences] of Object.entries(data.abstracts)) {
    abstracts.set(Number(id), sentences.map((text, sent_idx) => ({sent_idx, text})));
  }
  const topics = ["Dna", "Brain", "Activity", "Microscope", "HeartPulse"];
  for (const [index, example] of data.examples.entries()) {
    examples.push(example);
    const control = button("", () => chooseExample(example), icon(topics[index]), example.topic);
    byId("examples").append(control);
  }
  if (!claim.value && !busy) chooseExample(examples[0]);
}).catch(() => {
  byId("examples").hidden = true;
  byId("announce").textContent = "Saved examples could not be loaded.";
});
render();

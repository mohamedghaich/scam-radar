// Scam Radar
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => Math.round(p * 100);
const num = (x, d = 2) => x.toFixed(d).replace(".", ",");

const NAMES = { tfidf: "A (TF-IDF)", embed: "B (MiniLM)", combined: "A + B", tfidf_nocue: "A sans jetons" };
const SETS = { uci_test: "Test UCI, anglais", challenge_en: "Nos SMS, anglais", challenge_fr: "Nos SMS, français", challenge_hard: "Cas difficiles" };

const EXAMPLES = [
  ["colis bloqué", "Votre colis est bloqué au centre de tri. Payez 12 DH de frais de douane ici : bit.ly/colis-ma24"],
  ["code bancaire", "Votre banque : votre accès sera bloqué aujourd'hui. Envoyez-nous le code reçu par SMS pour le maintenir."],
  ["faux job", "Recrutement : travail à domicile, 800 DH par jour, sans expérience. Contactez-nous sur WhatsApp au 06 12 34 56 78"],
  ["« c'est moi »", "Salut c'est moi, j'ai changé de numéro. Tu peux m'acheter une carte prépayée et m'envoyer le code ? Urgent stp"],
  ["prize (EN)", "WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461. Valid 12 hours only."],
  ["code OTP", "Votre code de vérification est 482913. Ne le communiquez à personne."],
  ["resto 150 DH", "Le resto est à 150 DH par personne, ça te va ?"],
  ["leetspeak", "FR33 PR1ZE!!! U hav b33n ch0sen, txt W1N to 80888 n0w"],
];

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

function gaugeRow(name, p) {
  const c = p >= 0.5 ? "var(--red)" : "var(--green)";
  return `<tr><td>${name}</td><td><div class="gauge"><i style="width:${pct(p)}%;background:${c}"></i></div></td><td class="p">${pct(p)} %</td></tr>`;
}

/* ---------- analyse ---------- */
let last = null, who = "tfidf";

$("#examples").innerHTML = EXAMPLES.map(([l], i) => `<a href="#" data-i="${i}">${esc(l)}</a>`).join(" · ");
$$("#examples a").forEach((a) => a.addEventListener("click", (e) => {
  e.preventDefault(); $("#msg").value = EXAMPLES[a.dataset.i][1]; analyze();
}));

async function analyze() {
  const text = $("#msg").value.trim();
  if (!text) { $("#msg").focus(); return; }
  $("#analyze").disabled = true;
  try { last = await api("/api/analyze", { text }); show(); }
  catch { alert("Le serveur ne répond pas. Lancez lancer_app.ps1."); }
  finally { $("#analyze").disabled = false; }
}

function show() {
  if (!last || last.empty) return;
  $("#result").hidden = false;
  const a = last.models.tfidf.p, b = last.models.embed.p;
  let v;
  if (a >= 0.5 && b >= 0.5) v = `<b class="is-spam">Arnaque probable</b>`;
  else if (a < 0.5 && b < 0.5) v = `<b class="is-ham">Ça a l'air normal</b>`;
  else v = `<b class="is-mixed">À vérifier</b>`;
  $("#verdict").innerHTML = `${v} &nbsp;risque moyen : ${pct(last.p)} %`;
  $("#agree").textContent = (a >= 0.5) === (b >= 0.5)
    ? "Les deux modèles sont d'accord."
    : `Les deux modèles ne sont pas d'accord : ${a >= 0.5 ? "A" : "B"} y voit une arnaque, pas ${a >= 0.5 ? "B" : "A"}.`;
  words();
  $("#flags").innerHTML = last.flags.length
    ? last.flags.map((f) => `<li>${esc(f.label)} <span class="m">(${esc(f.matches.join(", "))})</span></li>`).join("")
    : "<li>Rien de particulier.</li>";
  $("#detail").innerHTML = gaugeRow("Modèle A, TF-IDF", a) + gaugeRow("Modèle B, MiniLM", b);
}

function words() {
  const t = last.models[who].tokens;
  const m = Math.max(0.05, ...t.map(([, w]) => Math.abs(w)));
  $("#tokens").innerHTML = t.map(([s, w]) => {
    const k = Math.min(1, Math.abs(w) / m) * 0.55;
    const bg = k < 0.06 ? "transparent" : w > 0 ? `rgba(179,38,30,${k.toFixed(2)})` : `rgba(29,107,69,${k.toFixed(2)})`;
    return `<span style="background:${bg}" title="${w >= 0 ? "+" : ""}${Math.round(w * 100)} points">${esc(s)}</span>`;
  }).join(" ");
}

$("#analyze").addEventListener("click", analyze);
$("#msg").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze(); });
$$(".switch a").forEach((x) => x.addEventListener("click", (e) => {
  e.preventDefault(); $$(".switch a").forEach((y) => y.classList.remove("on")); x.classList.add("on");
  who = x.dataset.model; if (last) words();
}));

/* ---------- résultats ---------- */
let R = null;

function fillNumbers(r) {
  $$("[data-m]").forEach((el) => {
    const [m, d, k] = el.dataset.m.split(".");
    el.textContent = num(r.table[m][d][k]);
  });
  const n = (x) => x.toLocaleString("fr-FR");
  $$("[data-k=uci]").forEach((el) => (el.textContent = n(r.data.uci_unique)));
  $$("[data-k=train]").forEach((el) => (el.textContent = n(r.data.train)));
  $$("[data-k=baseline]").forEach((el) => (el.textContent = num(r.baseline_accuracy * 100, 1) + " %"));
  const list = (arr) => arr.slice(0, 12).map(([w]) => `<li>${esc(w)}</li>`).join("");
  $("#wordsSpam").innerHTML = list(r.top_words.spam);
  $("#wordsHam").innerHTML = list(r.top_words.ham);
}

function table(r) {
  const order = ["tfidf", "embed", "combined", "tfidf_nocue"];
  let h = `<tr><th>Modèle</th><th>Precision</th><th>Rappel</th><th>F1</th><th>PR-AUC</th><th>Fausses alertes</th><th>Arnaques ratées</th></tr>`;
  for (const [d, label] of Object.entries(SETS)) {
    h += `<tr class="grp"><td colspan="7">${label} (${r.table.tfidf[d].n} messages)</td></tr>`;
    const bestF1 = Math.max(...order.map((m) => r.table[m][d].f1));
    for (const m of order) {
      const x = r.table[m][d];
      h += `<tr><td>${NAMES[m]}</td><td>${num(x.precision)}</td><td>${num(x.recall)}</td>
        <td class="${x.f1 === bestF1 ? "best" : ""}">${num(x.f1)}</td><td>${num(x.pr_auc)}</td>
        <td>${x.confusion.fp}</td><td>${x.confusion.fn}</td></tr>`;
    }
  }
  $("#metricsTable").innerHTML = h;
}

function errors() {
  if (!R) return;
  const m = $("#errModel").value, t = $("#errType").value;
  const l = R.errors.filter((e) => e.model === m && e.label === t).sort((a, b) => (t === "spam" ? a.p - b.p : b.p - a.p));
  $("#errors").innerHTML = l.length
    ? l.slice(0, 8).map((e) => `<li>« ${esc(e.text)} »<span class="m">${e.lang.toUpperCase()}, ${esc(e.category)}, risque ${pct(e.p)} %</span></li>`).join("")
      + (l.length > 8 ? `<li class="note">et ${l.length - 8} autres</li>` : "")
    : "<li>Aucune à ce seuil.</li>";
}

async function load(thr, first) {
  R = await api(`/api/results?threshold=${thr}`);
  if (first) fillNumbers(R);
  table(R); errors();
}
if ($("#resultats")) {
let tt;
$("#thr").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value); $("#thrVal").textContent = num(v);
  clearTimeout(tt); tt = setTimeout(() => load(v), 150);
});
$("#errModel").addEventListener("change", errors);
$("#errType").addEventListener("change", errors);
load(0.5, true).catch(() => { $("#metricsTable").innerHTML = "<tr><td>Résultats indisponibles (lancer train_eval.py).</td></tr>"; });
}

/* ---------- piéger ---------- */
const LEET = { a: "4", e: "3", i: "1", o: "0", s: "5" };
const TRICKS = [
  ["leetspeak", (t) => t.replace(/[aeiosAEIOS]/g, (c) => LEET[c.toLowerCase()])],
  ["retirer le lien", (t) => t.replace(/\S*\.(ly|com|net|org|top|info|biz|pro|click|fr|ma)\S*/gi, "").replace(/\s+([.,:;!?])/g, "$1").trim()],
  ["retirer le montant", (t) => t.replace(/[£$€]\s?\d[\d.,]*|\d[\d.,\s]*\s?(dh|euros?|€)/gi, "").replace(/\s{2,}/g, " ").trim()],
  ["ajouter « bisous »", (t) => t + " Bisous, à demain !"],
  ["recommencer", () => EXAMPLES[0][1]],
];
$("#tricks").innerHTML = TRICKS.map(([l], i) => `<button data-i="${i}">${l}</button>`).join("");
$$("#tricks button").forEach((b) => b.addEventListener("click", () => { $("#trapMsg").value = TRICKS[b.dataset.i][1]($("#trapMsg").value); score(); }));

async function score() {
  const text = $("#trapMsg").value.trim(); if (!text) return;
  const s = await api("/api/score", { text }); if (s.empty) return;
  const st = (p) => (p < 0.5 ? " (piégé)" : "");
  $("#trapScores").innerHTML = gaugeRow("Modèle A" + st(s.tfidf), s.tfidf) + gaugeRow("Modèle B" + st(s.embed), s.embed);
}
let st2;
$("#trapMsg").addEventListener("input", () => { clearTimeout(st2); st2 = setTimeout(score, 400); });
$("#trapMsg").value = EXAMPLES[0][1];
score();

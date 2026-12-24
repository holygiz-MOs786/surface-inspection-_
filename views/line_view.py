"""Animated drawing of the simulated line.

Python owns the state. The browser only draws it and glides parts between two updates.
"""
import streamlit as st

HTML = """
<div class="wrap">
 <ol class="steps"></ol>
 <svg viewBox="0 0 1000 424" role="img" aria-label="Simulated conveyor with sensor, camera, PLC and reject cylinder">
  <defs><pattern id="belt" width="24" height="26" patternUnits="userSpaceOnUse"><rect width="24" height="26" fill="#59646D"/><path d="M0 0V26" stroke="#6C7882" stroke-width="2"/></pattern></defs>
  <g class="wires" fill="none" stroke="#9AA5AE" stroke-width="2">
   <path class="w-sensor" d="M288 210V8H580V22"/><path class="w-cam" d="M452 62H560"/><path class="w-valve" d="M693 100V82"/>
  </g>
  <g><rect x="560" y="22" width="200" height="60" rx="4" fill="#fff" stroke="#5A6670"/>
   <text x="572" y="44" class="t">Vision PC and PLC</text><text x="572" y="66" class="s msg">Idle</text></g>
  <g transform="translate(900,20)"><rect x="0" y="0" width="26" height="22" class="lr" rx="3"/><rect x="0" y="24" width="26" height="22" class="la" rx="3"/><rect x="0" y="48" width="26" height="22" class="lg" rx="3"/><rect x="10" y="70" width="6" height="22" fill="#5A6670"/><text x="13" y="110" class="s" text-anchor="middle">Stack light</text></g>
  <polygon class="cone" points="425,92 390,256 486,256" fill="#F2C230" opacity="0"/>
  <g><rect x="398" y="36" width="54" height="38" rx="4" fill="#2C3942"/><rect x="414" y="74" width="24" height="16" fill="#46525B"/><text x="425" y="26" class="t" text-anchor="middle">Camera</text></g>
  <g><rect x="280" y="210" width="16" height="30" rx="2" fill="#2C3942"/><circle cx="288" cy="232" r="5" class="led"/><text x="278" y="130" class="t" text-anchor="end">Sensor S1</text></g>
  <rect x="40" y="256" width="930" height="26" class="beltr" fill="url(#belt)"/>
  <circle cx="40" cy="269" r="13" fill="#2C3942"/><circle cx="970" cy="269" r="13" fill="#2C3942"/>
  <text x="40" y="306" class="t">Infeed</text><text x="970" y="306" class="t" text-anchor="end">Accepted</text>
  <path d="M640 330V412H746V330" fill="#fff" stroke="#5A6670" stroke-width="3"/><text x="758" y="404" class="t">Reject bin</text>
  <g class="parts"></g>
  <g><rect class="rod" x="688" y="140" width="10" height="20" fill="#8C98A1"/><rect class="plate" x="664" y="158" width="58" height="9" rx="2" fill="#46525B"/>
   <rect x="668" y="100" width="50" height="54" rx="4" fill="#C9D0D6" stroke="#5A6670"/><text x="728" y="122" class="t">Reject cylinder</text><text x="728" y="142" class="s cyl">retracted</text></g>
 </svg>
</div>
"""
CSS = """
.wrap {background:#fff; border:1px solid #CDD3D8; border-radius:4px; padding:10px 12px; color:#1B2329; font-family:var(--st-font),system-ui,sans-serif}
svg {display:block; width:100%; height:auto}
.t {font-size:15px; font-weight:600; fill:#1B2329} .s {font-size:14px; fill:#46525B}
.steps {display:grid; grid-template-columns:repeat(8,1fr); gap:4px; list-style:none; margin:0 0 8px; padding:0; font-size:12.5px; line-height:1.25}
.steps li {padding:6px; border-top:3px solid #CDD3D8; color:#5A6670}
.steps li.on {border-color:#1F4E6B; color:#1B2329; font-weight:650; background:#EAF0F4}
@media (max-width:700px) {.steps {grid-template-columns:repeat(4,1fr)}}
"""
JS = """
const NS = "http://www.w3.org/2000/svg";
const STEPS = ["Conveyor moves", "Sensor detects", "Camera captures", "Vision processes", "PLC gets decision", "PASS continues", "FAIL: cylinder fires", "Counters update"];
const COLORS = {PASS: "#1E7B45", FAIL: "#B3261E"};
const px = x => 60 + x * 8.79;
const views = new WeakMap();

function setup(root) {
  const list = root.querySelector(".steps");
  STEPS.forEach((t, i) => { const li = document.createElement("li"); li.textContent = (i + 1) + ". " + t; list.appendChild(li); });
  return {root, parts: new Map(), cyl: 0, raf: 0, belt: 0};
}
function makePart(v, p) {
  const g = document.createElementNS(NS, "g");
  const img = document.createElementNS(NS, "image");
  img.setAttribute("width", 52); img.setAttribute("height", 52); img.setAttribute("href", p.thumb);
  const r = document.createElementNS(NS, "rect");
  r.setAttribute("width", 52); r.setAttribute("height", 52); r.setAttribute("fill", "none"); r.setAttribute("stroke-width", 4);
  const t = document.createElementNS(NS, "text");
  t.setAttribute("x", 26); t.setAttribute("y", -8); t.setAttribute("text-anchor", "middle"); t.setAttribute("class", "t");
  g.append(img, r, t); v.root.querySelector(".parts").appendChild(g);
  return {g, r, t, x: p.x, y: p.y};
}
function draw(v) {
  for (const o of v.parts.values()) o.g.setAttribute("transform", `translate(${px(o.x) - 26},${204 + o.y * 146})`);
  const len = v.cyl * 164, q = s => v.root.querySelector(s);
  q(".rod").setAttribute("height", 20 + len); q(".plate").setAttribute("y", 158 + len);
  q("#belt").setAttribute("patternTransform", `translate(${v.belt % 24},256)`);
}
export default function (component) {
  const {data, parentElement} = component;
  let v = views.get(parentElement);
  if (!v || !v.root.querySelector(".steps li")) { v = setup(parentElement); views.set(parentElement, v); }
  const q = s => v.root.querySelector(s), d = data;
  v.root.querySelectorAll(".steps li").forEach((li, i) => li.classList.toggle("on", i + 1 === d.step || (d.step === 7 && i === 7)));
  q(".msg").textContent = d.message;
  q(".cyl").textContent = d.cylinder > 0.98 ? "extended" : d.cylinder > 0.02 ? "moving" : "retracted";
  q(".led").setAttribute("fill", d.sensor ? "#F2C230" : "#7D8992");
  q(".cone").setAttribute("opacity", d.flash ? 0.55 : 0);
  q(".lr").setAttribute("fill", d.red ? "#D3382D" : "#E3D3D1");
  q(".la").setAttribute("fill", d.amber ? "#E8A800" : "#EBE3CC");
  q(".lg").setAttribute("fill", d.green ? "#2C9A59" : "#D2E0D7");
  const alive = new Set(d.parts.map(p => p.id));
  for (const p of d.parts) {
    if (!v.parts.has(p.id)) v.parts.set(p.id, makePart(v, p));
    const o = v.parts.get(p.id);
    o.r.setAttribute("stroke", COLORS[p.decision] || "#2C3942");
    o.t.textContent = "#" + p.id + (p.decision ? " " + p.decision : "");
    o.fx = o.x; o.fy = o.y; o.tx = p.x; o.ty = p.y;
  }
  for (const [id, o] of v.parts) if (!alive.has(id)) { o.g.remove(); v.parts.delete(id); }
  cancelAnimationFrame(v.raf);
  const fc = v.cyl, fb = v.belt, tb = d.belt * 8.79, t0 = performance.now(), ms = Math.max(60, d.tick * 1000);
  const still = !d.live || matchMedia("(prefers-reduced-motion: reduce)").matches;
  const step = now => {
    const k = still ? 1 : Math.min(1, (now - t0) / ms);
    for (const o of v.parts.values()) { o.x = o.fx + (o.tx - o.fx) * k; o.y = o.fy + (o.ty - o.fy) * k; }
    v.cyl = fc + (d.cylinder - fc) * k; v.belt = fb + (tb - fb) * k;
    draw(v);
    if (k < 1) v.raf = requestAnimationFrame(step);
  };
  step(t0);
  return () => cancelAnimationFrame(v.raf);
}
"""
_component = st.components.v2.component("inspection_line", html=HTML, css=CSS, js=JS)


def line_view(data: dict, key: str = "line"):
    _component(data=data, key=key)

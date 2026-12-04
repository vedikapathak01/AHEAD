"""Visual layer for the Streamlit app: CSS and HTML component builders.

Everything here returns HTML strings rendered with ``st.html``; no app logic.
"""
import html
import math
from typing import Dict, List, Optional

from . import catalog
from .models import ACCEPTED, CONFOUNDED, REJECTED, UNTESTABLE, WEAKENED, HypothesisResult

AGENTS = [
    ("01", "Input", "Research question"),
    ("02", "Generator", "Proposes hypotheses"),
    ("03", "Mapper", "Finds NHANES variables"),
    ("04", "Confounders", "Hunts third variables"),
    ("05", "Test", "Picks the statistics"),
    ("06", "Analysis", "Crude vs adjusted"),
    ("07", "Evaluator", "Stamps a verdict"),
    ("08", "Refiner", "Digs deeper"),
]

# status colours (fixed, never themed) + icon + label, so colour never carries meaning alone
VERDICT = {
    ACCEPTED: ("#0ca30c", "✓", "Holds up before and after adjustment"),
    WEAKENED: ("#fab219", "◐", "Real, but shrinks once confounders are in"),
    CONFOUNDED: ("#ff5a5a", "⚠", "A mirage: vanishes after adjustment"),
    REJECTED: ("#8d8c99", "✕", "No association, even crude"),
    UNTESTABLE: ("#8d8c99", "–", "Could not be analysed"),
}
CRUDE, ADJUSTED = "#3987e5", "#ff7a3d"


def esc(x) -> str:
    return html.escape(str(x))


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@400;600;800;900&family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
  --ink: #07080d; --panel: #10121b; --panel-2: #161927; --line: rgba(255,255,255,.08);
  --text: #e9e8f2; --muted: #9a99ab; --violet: #8b6cff; --cyan: #2ee6ff; --pink: #ff4fd8; --lime: #c8ff3d;
  --display: 'Unbounded', 'Space Grotesk', system-ui, sans-serif;
  --body: 'Space Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace;
}

/* --- canvas ------------------------------------------------------------- */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(139,108,255,.18), transparent 60%),
    radial-gradient(900px 500px at -10% 30%, rgba(46,230,255,.10), transparent 60%),
    radial-gradient(800px 600px at 60% 110%, rgba(255,79,216,.10), transparent 60%),
    var(--ink);
}
[data-testid="stAppViewContainer"]::before {
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image: linear-gradient(var(--line) 1px, transparent 1px), linear-gradient(90deg, var(--line) 1px, transparent 1px);
  background-size: 56px 56px; mask-image: radial-gradient(ellipse at 50% 0%, #000 30%, transparent 75%);
  opacity: .55;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1240px; }
.stMarkdown p, .stMarkdown li, label, .stCaption, textarea, input, [data-testid="stWidgetLabel"] p,
[data-baseweb="tab"] p, [data-testid="stExpander"] summary p, [data-testid="stAlert"] p {
  font-family: var(--body) !important;
}
h1, h2, h3, [data-testid="stHeading"] * { font-family: var(--display) !important; letter-spacing: -.01em; }

/* --- sidebar: control deck ---------------------------------------------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d0f18, #090a10); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h2 { font-size: .9rem !important; text-transform: uppercase; letter-spacing: .18em; color: var(--muted); }
.deck-status { font-family: var(--mono); font-size: .78rem; padding: 10px 12px; border-radius: 10px;
  border: 1px solid var(--line); background: rgba(255,255,255,.02); line-height: 1.5; }
.deck-status b { color: var(--text); }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px; vertical-align:middle; }
.dot.on { background: var(--lime); box-shadow: 0 0 0 4px rgba(200,255,61,.15), 0 0 14px var(--lime); animation: blink 2s infinite; }
.dot.off { background: var(--cyan); box-shadow: 0 0 10px var(--cyan); }
@keyframes blink { 50% { opacity: .35; } }

/* --- hero ---------------------------------------------------------------- */
.hero { position: relative; overflow: hidden; border-radius: 28px; padding: 44px 44px 34px;
  border: 1px solid var(--line); background: linear-gradient(135deg, rgba(22,25,39,.92), rgba(10,11,18,.92)); isolation: isolate; }
.hero .orb { position:absolute; border-radius:50%; filter: blur(50px); opacity:.55; z-index:-1; animation: drift 16s ease-in-out infinite alternate; }
.hero .o1 { width:340px; height:340px; background: var(--violet); top:-120px; right:-60px; }
.hero .o2 { width:260px; height:260px; background: var(--cyan); bottom:-140px; left:20%; animation-duration: 20s; }
.hero .o3 { width:200px; height:200px; background: var(--pink); top:30%; right:30%; opacity:.28; animation-duration: 13s; }
@keyframes drift { to { transform: translate(-60px, 40px) scale(1.15); } }
.hero-kicker { font-family: var(--mono); font-size: .78rem; letter-spacing: .22em; text-transform: uppercase; color: var(--cyan); }
.hero-kicker::before { content: "▍"; animation: blink 1s steps(1) infinite; margin-right: 6px; color: var(--lime); }
.hero-title { font-family: var(--display); font-weight: 900; font-size: clamp(3.6rem, 11vw, 8.8rem); line-height: .9;
  margin: 10px 0 6px; letter-spacing: -.01em;
  background: linear-gradient(100deg, #fff 0%, var(--cyan) 25%, var(--violet) 50%, var(--pink) 75%, #fff 100%);
  background-size: 250% 100%; -webkit-background-clip: text; background-clip: text; color: transparent;
  animation: shimmer 7s linear infinite; position: relative; }
@keyframes shimmer { to { background-position: -250% 0; } }
.hero-title:hover { animation: shimmer 7s linear infinite, glitch .35s steps(2) 3; }
@keyframes glitch { 0% { transform: translate(2px,-1px) skewX(4deg); filter: hue-rotate(60deg); } 100% { transform: translate(-2px,1px); } }
.hero-full { font-family: var(--display); font-weight: 600; font-size: clamp(.9rem, 1.6vw, 1.15rem); color: var(--text); max-width: 820px; }
.hero-sub { font-family: var(--body); color: var(--muted); font-size: 1.05rem; max-width: 720px; margin-top: 12px; line-height: 1.55; }
.chips { display:flex; flex-wrap:wrap; gap:10px; margin-top: 22px; }
.chip { font-family: var(--mono); font-size: .8rem; padding: 7px 12px; border-radius: 999px; border:1px solid var(--line);
  background: rgba(255,255,255,.03); color: var(--muted); }
.chip b { color: var(--text); font-weight: 700; margin-right: 4px; }

/* --- agent pipeline ------------------------------------------------------ */
.pipe { position: relative; display:grid; grid-template-columns: repeat(8, minmax(0,1fr)); gap: 10px; margin: 22px 0 8px; }
.pipe::before { content:""; position:absolute; left:4%; right:4%; top: 27px; height:2px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.14), transparent); }
.pipe::after { content:""; position:absolute; top: 25px; left: 4%; width: 90px; height: 6px; border-radius: 6px;
  background: linear-gradient(90deg, transparent, var(--cyan), var(--pink), transparent); filter: blur(1px);
  animation: pulse-run 3.2s cubic-bezier(.6,0,.4,1) infinite; }
.pipe.done::after { display:none; }
@keyframes pulse-run { from { left: 2%; } to { left: 90%; } }
.node { position: relative; z-index: 1; text-align:center; }
.node .ring { width: 54px; height: 54px; margin: 0 auto; border-radius: 16px; display:grid; place-items:center;
  font-family: var(--mono); font-weight: 700; font-size: .9rem; color: var(--muted);
  background: var(--panel); border: 1px solid var(--line); transition: all .3s; transform: rotate(45deg); }
.node .ring span { transform: rotate(-45deg); }
.node .nm { font-family: var(--display); font-size: .7rem; font-weight: 600; margin-top: 12px; color: var(--text); }
.node .ds { font-family: var(--body); font-size: .68rem; color: var(--muted); line-height: 1.25; margin-top: 2px; }
.node.done .ring { color: #0a0a0f; background: linear-gradient(135deg, var(--cyan), var(--violet)); border-color: transparent; }
.node.active .ring { color: #0a0a0f; background: var(--lime); border-color: transparent;
  box-shadow: 0 0 0 6px rgba(200,255,61,.15), 0 0 32px rgba(200,255,61,.7); animation: throb .8s ease-in-out infinite alternate; }
.node.active .nm { color: var(--lime); }
@keyframes throb { to { transform: rotate(45deg) scale(1.12); } }

/* --- console ------------------------------------------------------------- */
.console { font-family: var(--mono); font-size: .8rem; background: #05060a; border: 1px solid var(--line);
  border-radius: 14px; padding: 14px 16px; color: #b9f6c9; max-height: 300px; overflow: hidden; line-height: 1.6;
  box-shadow: inset 0 0 40px rgba(46,230,255,.05); }
.console .ln { white-space: pre-wrap; opacity: .55; }
.console .ln:last-child { opacity: 1; color: var(--lime); }
.console .ln:last-child::after { content: "█"; margin-left: 4px; animation: blink 1s steps(1) infinite; }
.console .hdr { color: var(--muted); border-bottom: 1px dashed var(--line); margin-bottom: 8px; padding-bottom: 6px; }

/* --- inputs -------------------------------------------------------------- */
[data-testid="stTextArea"] textarea { font-family: var(--mono) !important; font-size: 1.05rem !important;
  background: #0b0d15 !important; border-radius: 14px !important; caret-color: var(--lime); }
[data-testid="stTextArea"] > div, [data-testid="stTextArea"] [data-baseweb="textarea"] { border-radius: 14px !important; }
[data-testid="stBaseButton-primary"] { font-family: var(--display) !important; font-weight: 800 !important;
  letter-spacing: .06em; text-transform: uppercase; border: 0 !important; padding: .8rem 2.2rem !important;
  border-radius: 14px !important; color: #08080c !important;
  background: linear-gradient(100deg, var(--lime), var(--cyan) 50%, var(--violet)) !important; background-size: 200% 100% !important;
  box-shadow: 0 10px 40px -10px rgba(139,108,255,.8), 0 0 0 1px rgba(255,255,255,.08) inset; transition: all .25s; }
[data-testid="stBaseButton-primary"]:hover { background-position: 100% 0 !important; transform: translateY(-2px) scale(1.02);
  box-shadow: 0 16px 50px -10px rgba(46,230,255,.9); }
[data-testid="stBaseButton-primary"] p { font-family: var(--display) !important; font-weight: 800 !important; }
[data-baseweb="tab-list"] { gap: 6px; }
[data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 8px 16px !important; }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--lime) !important; }
[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--lime), var(--cyan)) !important; height: 3px !important; }
[data-testid="stExpander"] details { border-radius: 14px !important; border: 1px solid var(--line) !important; background: rgba(255,255,255,.015); }

/* --- section labels ------------------------------------------------------ */
.sec { display:flex; align-items:center; gap:14px; margin: 34px 0 14px; }
.sec .k { font-family: var(--mono); font-size:.75rem; color: var(--cyan); letter-spacing:.2em; }
.sec .t { font-family: var(--display); font-weight: 800; font-size: 1.35rem; }
.sec .rule { flex:1; height:1px; background: linear-gradient(90deg, var(--line), transparent); }

/* --- scoreboard ---------------------------------------------------------- */
.board { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 14px; }
.tile { position:relative; overflow:hidden; border-radius: 20px; padding: 18px 20px; background: var(--panel);
  border: 1px solid var(--line); animation: rise .6s cubic-bezier(.2,.9,.3,1.3) both; }
.tile::before { content:""; position:absolute; inset:0 0 auto 0; height:4px; background: var(--c); box-shadow: 0 0 24px var(--c); }
.tile::after { content:""; position:absolute; width:140px; height:140px; right:-50px; bottom:-60px; border-radius:50%;
  background: var(--c); opacity:.12; filter: blur(10px); }
.tile .n { font-family: var(--display); font-weight: 900; font-size: 3.2rem; line-height: 1; margin: 8px 0 4px; }
.tile .l { font-family: var(--mono); font-weight:700; font-size:.8rem; letter-spacing:.12em; color: var(--c); }
.tile .d { font-family: var(--body); font-size:.8rem; color: var(--muted); }
@keyframes rise { from { opacity:0; transform: translateY(18px) scale(.96); } }

/* --- trap banner --------------------------------------------------------- */
.trap { position:relative; overflow:hidden; border-radius: 22px; padding: 22px 26px; margin-top: 16px;
  background: repeating-linear-gradient(-45deg, rgba(255,90,90,.10) 0 14px, rgba(255,90,90,.04) 14px 28px), #140a0d;
  border: 1px solid rgba(255,90,90,.45); box-shadow: 0 0 60px -20px rgba(255,90,90,.7); }
.trap .kk { font-family: var(--mono); font-size:.75rem; letter-spacing:.22em; color:#ff8a8a; }
.trap .tt { font-family: var(--display); font-weight:800; font-size:1.35rem; margin: 6px 0 6px; }
.trap .bb { font-family: var(--body); color:#f1d4d4; line-height:1.55; }
.trap .bb b { color: #fff; }

/* --- hypothesis card ----------------------------------------------------- */
.card { position:relative; border-radius: 22px; padding: 22px 24px 18px; margin: 14px 0 6px;
  background: linear-gradient(160deg, var(--panel-2), var(--panel)); border: 1px solid var(--line);
  animation: rise .5s ease both; }
.card::before { content:""; position:absolute; left:0; top:18px; bottom:18px; width:4px; border-radius:4px; background: var(--c); box-shadow: 0 0 18px var(--c); }
.card .top { display:flex; justify-content:space-between; gap: 16px; align-items:flex-start; }
.card .id { font-family: var(--mono); font-size:.78rem; color: var(--muted); letter-spacing:.1em; }
.card .id b { color: var(--cyan); }
.card .pair { font-family: var(--display); font-weight: 800; font-size: clamp(1.05rem, 2.2vw, 1.5rem); margin: 6px 0 4px; line-height:1.2; }
.card .pair .arrow { color: var(--violet); margin: 0 .35em; }
.card .stmt { font-family: var(--body); color: var(--muted); font-size: .95rem; }
.card .why { font-family: var(--body); font-size:.92rem; margin-top: 14px; color: var(--text); }
.pop { display:inline-block; font-family: var(--mono); font-size:.72rem; padding: 3px 9px; border-radius: 999px;
  border:1px solid var(--line); color: var(--muted); margin-left: 8px; vertical-align: middle; }

/* rubber stamp */
.stamp { flex: 0 0 auto; font-family: var(--display); font-weight: 900; font-size: 1.05rem; letter-spacing: .12em;
  color: var(--c); border: 3px solid var(--c); border-radius: 10px; padding: 6px 14px; transform: rotate(-9deg);
  box-shadow: inset 0 0 0 2px rgba(0,0,0,.35), 0 0 22px -6px var(--c); text-transform: uppercase; white-space: nowrap;
  mask-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='120' height='60'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2'/><feColorMatrix values='0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 -1.6 1.25'/></filter><rect width='120' height='60' filter='url(%23n)'/></svg>");
  animation: slam .5s cubic-bezier(.2,1.6,.4,1) both .15s; }
@keyframes slam { from { opacity:0; transform: rotate(-24deg) scale(2.4); } }

/* effect shift */
.shift { margin-top: 18px; }
.shift .cap { font-family: var(--mono); font-size: .72rem; letter-spacing: .14em; color: var(--muted); text-transform: uppercase; }
.track { position: relative; height: 96px; margin: 8px 6px 0; }
.lane { position:absolute; left:0; right:0; height: 2px; background: rgba(255,255,255,.07); }
.lane.l1 { top: 30px; } .lane.l2 { top: 66px; }
.null { position:absolute; top: 8px; bottom: 6px; width: 0; border-left: 2px dashed rgba(255,255,255,.35); }
.null span { position:absolute; top: -6px; left: 6px; font-family: var(--mono); font-size: .65rem; color: var(--muted); white-space: nowrap; }
.ci { position:absolute; height: 8px; border-radius: 8px; opacity: .45; }
.ci.c { top: 27px; background: """ + CRUDE + """; }
.ci.a { top: 63px; background: """ + ADJUSTED + """; animation: grow .9s cubic-bezier(.3,.8,.3,1) both .6s; transform-origin: center; }
@keyframes grow { from { transform: scaleX(0); } }
.pt { position:absolute; width: 18px; height: 18px; margin-left: -9px; border-radius:50%; border: 3px solid #0b0c12; }
.pt.c { top: 22px; background: """ + CRUDE + """; box-shadow: 0 0 16px """ + CRUDE + """; }
.pt.a { top: 58px; background: """ + ADJUSTED + """; box-shadow: 0 0 18px """ + ADJUSTED + """;
  animation: slide 1.4s cubic-bezier(.6,0,.2,1) both .5s; }
@keyframes slide { from { left: var(--from); } to { left: var(--to); } }
.pt b { position:absolute; left: 50%; transform: translateX(-50%); white-space: nowrap; font-family: var(--mono);
  font-size: .72rem; font-weight: 700; color: var(--text); }
.pt.c b { bottom: 20px; } .pt.a b { top: 20px; }
.ghost { position:absolute; top: 31px; height: 36px; border-left: 2px dotted rgba(255,255,255,.25); }
.ticks { display:flex; justify-content:space-between; font-family: var(--mono); font-size:.66rem; color: var(--muted); margin: 18px 6px 0; }

@media (max-width: 760px) {
  .hero { padding: 28px 22px; }
  .pipe { grid-template-columns: repeat(4, minmax(0,1fr)); row-gap: 18px; }
  .pipe::before, .pipe::after { display: none; }
  .board { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .card .top { flex-direction: column-reverse; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; } }
</style>
"""


def hero(n_participants: int, n_vars: int, n_modules: int) -> str:
    return (
        '<div class="hero"><div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div>'
        '<div class="hero-kicker">NHANES 2021–2023 · multi-agent hypothesis lab</div>'
        '<div class="hero-title">AHEAD</div>'
        '<div class="hero-full">AI-powered Hypothesis Exploration &amp; Analysis for Epidemiological Discovery</div>'
        '<div class="hero-sub">Ask a question about population health. Eight agents turn it into hypotheses, '
        'hunt down confounders, stamp a verdict on every claim, then dig deeper on their own.</div>'
        '<div class="chips">'
        f'<span class="chip"><b>{n_participants:,}</b>participants</span>'
        f'<span class="chip"><b>{n_vars}</b>variables</span>'
        f'<span class="chip"><b>{n_modules}</b>NHANES modules</span>'
        '<span class="chip"><b>8</b>agents</span>'
        '<span class="chip"><b>∞</b>curiosity</span>'
        '</div></div>'
    )


def pipeline(active: Optional[int] = None, all_done: bool = False) -> str:
    nodes = []
    for i, (num, name, desc) in enumerate(AGENTS):
        state = "done" if all_done or (active is not None and i < active) else ("active" if i == active else "")
        nodes.append(f'<div class="node {state}"><div class="ring"><span>{num}</span></div>'
                     f'<div class="nm">{name}</div><div class="ds">{desc}</div></div>')
    return f'<div class="pipe {"done" if all_done else ""}">' + "".join(nodes) + "</div>"


def stage_of(msg: str) -> Optional[int]:
    """Map a pipeline progress message to the agent that is working."""
    rules = [("Hypothesis Generator", 1), ("] ", 2), ("Confounder Detector", 3), ("Test Selector", 4),
             ("Analysis Executor", 5), ("Evidence Evaluator", 6), ("Hypothesis Refinement", 7)]
    for key, idx in rules:
        if key in msg:
            return idx
    return None


def console(lines: List[str], title: str = "ahead://run") -> str:
    body = "".join(f'<div class="ln">{esc(l.strip())}</div>' for l in lines)
    return f'<div class="console"><div class="hdr">● ● ●  {esc(title)}</div>{body}</div>'


def section(kicker: str, title: str) -> str:
    return f'<div class="sec"><span class="k">{esc(kicker)}</span><span class="t">{esc(title)}</span><span class="rule"></span></div>'


def scoreboard(counts: Dict[str, int]) -> str:
    tiles = []
    for i, label in enumerate([ACCEPTED, WEAKENED, CONFOUNDED, REJECTED]):
        color, icon, desc = VERDICT[label]
        tiles.append(f'<div class="tile" style="--c:{color};animation-delay:{i * 90}ms">'
                     f'<div class="l">{icon} {label}</div><div class="n">{counts.get(label, 0)}</div>'
                     f'<div class="d">{esc(desc)}</div></div>')
    return '<div class="board">' + "".join(tiles) + "</div>"


def _fmt(x: float) -> str:
    return f"{x:.3g}"


def trap_banner(r: HypothesisResult) -> str:
    s, h = r.stats, r.hypothesis
    culprits = sorted(s.confounder_impact.items(), key=lambda kv: -kv[1])
    culprit = catalog.CATALOG[culprits[0][0]].label.lower() if culprits and culprits[0][1] > 0 else "the confounders"
    ev, ov = catalog.CATALOG[h.exposure].label, catalog.CATALOG[h.outcome].label
    return (
        '<div class="trap"><div class="kk">🪤 CONFOUNDING TRAP CAUGHT · ' + esc(h.id) + '</div>'
        f'<div class="tt">{esc(ev)} → {esc(ov)} looked real. It wasn\'t.</div>'
        f'<div class="bb">Crude {esc(s.effect_measure.lower())} <b>{_fmt(s.crude.estimate)}</b> '
        f'(p = {s.crude.p_value:.2g}) collapses to <b>{_fmt(s.adjusted.estimate)}</b> (p = {s.adjusted.p_value:.2g}) '
        f'once confounders are adjusted for. Biggest culprit: <b>{esc(culprit)}</b>. '
        'A p-value-only system would have published this.</div></div>'
    )


def effect_shift(r: HypothesisResult) -> str:
    s = r.stats
    if not s or not s.adjusted:
        return ""
    odds = "Odds" in s.effect_measure
    null = 1.0 if odds else 0.0
    t = (lambda x: math.log(max(x, 1e-9))) if odds else (lambda x: x)
    vals = [s.crude.ci_low, s.crude.ci_high, s.adjusted.ci_low, s.adjusted.ci_high, null]
    lo, hi = t(min(vals)), t(max(vals))
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad

    def pos(x):
        return (t(x) - lo) / (hi - lo) * 100

    c, a = pos(s.crude.estimate), pos(s.adjusted.estimate)
    measure = s.effect_measure.split(" per")[0].split(" vs")[0]
    tick_vals = [math.exp(lo), null, math.exp(hi)] if odds else [lo, null, hi]
    return (
        f'<div class="shift"><div class="cap">Watch the effect move when confounders are applied · {esc(measure)}</div>'
        '<div class="track"><div class="lane l1"></div><div class="lane l2"></div>'
        f'<div class="null" style="left:{pos(null):.2f}%"><span>no effect</span></div>'
        f'<div class="ci c" style="left:{pos(s.crude.ci_low):.2f}%;width:{pos(s.crude.ci_high) - pos(s.crude.ci_low):.2f}%"></div>'
        f'<div class="ci a" style="left:{pos(s.adjusted.ci_low):.2f}%;width:{pos(s.adjusted.ci_high) - pos(s.adjusted.ci_low):.2f}%"></div>'
        f'<div class="ghost" style="left:{c:.2f}%"></div>'
        f'<div class="pt c" style="left:{c:.2f}%"><b>crude {_fmt(s.crude.estimate)}</b></div>'
        f'<div class="pt a" style="--from:{c:.2f}%;--to:{a:.2f}%;left:{a:.2f}%"><b>adjusted {_fmt(s.adjusted.estimate)}</b></div>'
        '</div>'
        f'<div class="ticks"><span>{_fmt(tick_vals[0])}</span><span>{_fmt(tick_vals[2])}</span></div></div>'
    )


def card(r: HypothesisResult) -> str:
    h, v = r.hypothesis, r.verdict
    color, icon, _ = VERDICT[v.label]
    ev, ov = catalog.CATALOG[h.exposure].label, catalog.CATALOG[h.outcome].label
    lineage = f" · follow-up of <b>{esc(h.parent_id)}</b>" if h.parent_id else ""
    return (
        f'<div class="card" style="--c:{color}"><div class="top"><div>'
        f'<div class="id"><b>{esc(h.id)}</b> · ROUND {h.round} · {esc(h.origin.upper())}{lineage}</div>'
        f'<div class="pair">{esc(ev)}<span class="arrow">→</span>{esc(ov)}<span class="pop">{esc(h.population.description)}</span></div>'
        f'<div class="stmt">{esc(h.statement)}</div></div>'
        f'<div class="stamp" style="--c:{color}">{icon} {esc(v.label)}</div></div>'
        f'{effect_shift(r)}'
        f'<div class="why">{esc(v.reason)}</div></div>'
    )


def discovery_tree(results: List[HypothesisResult]) -> str:
    """Graphviz DOT of how hypotheses branched across rounds."""
    lines = ['digraph G {', 'bgcolor="transparent"; rankdir=LR; nodesep=0.25; ranksep=0.6;',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, penwidth=0, margin="0.18,0.1"];',
             'edge [color="#6b6a80", arrowsize=0.7, penwidth=1.4];']
    for r in results:
        h = r.hypothesis
        color, icon, _ = VERDICT[r.verdict.label]
        font = "#111111" if r.verdict.label == WEAKENED else "#ffffff"
        label = (f"{h.id} · {icon} {r.verdict.label}\\n{catalog.CATALOG[h.exposure].label[:26]} → "
                 f"{catalog.CATALOG[h.outcome].label[:22]}\\n{h.population.description}").replace('"', "'")
        lines.append(f'"{h.id}" [label="{label}", fillcolor="{color}", fontcolor="{font}"];')
    ids = {r.hypothesis.id for r in results}
    for r in results:
        if r.hypothesis.parent_id in ids:
            lines.append(f'"{r.hypothesis.parent_id}" -> "{r.hypothesis.id}";')
    lines.append("}")
    return "\n".join(lines)

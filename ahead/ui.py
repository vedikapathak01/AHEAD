"""Visual layer for the Streamlit app: stylesheet, animated header and HTML pieces.

Palette: black, burnt orange, "dirty" orange and white. Everything here returns
strings; no app logic and no statistics.
"""
import html
from typing import Dict, List

from . import plain
from .models import ACCEPTED, CONFOUNDED, REJECTED, WEAKENED, HypothesisResult

ORANGE, DIRTY, RUST, WHITE = "#e8692c", "#a9552a", "#7c3a16", "#ffffff"
BEFORE, AFTER = "#f3ebe4", ORANGE  # simple comparison = white, fair comparison = orange
MUTED, SURFACE = "#c2b5ab", "#0a0908"


def esc(x) -> str:
    return html.escape(str(x))


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@112,500..800&display=swap');
:root { --o: #e8692c; --d: #a9552a; --r: #7c3a16; --muted: #c2b5ab; --card: #15100d; --line: #3a2519;
  --head: 'Archivo', system-ui, sans-serif; --ease: cubic-bezier(.2,.8,.2,1); }
.block-container { max-width: 940px; padding-top: 2.6rem; padding-bottom: 4rem; }
.stMarkdown p, .stMarkdown li { line-height: 1.6; }
.stMarkdown h3, .stMarkdown h4, .stMarkdown h5 { font-family: var(--head) !important; }
iframe { display: block; border-radius: 18px; }

/* things grow gently under the pointer, like looking through a lens */
[data-testid^="stBaseButton"] { transition: transform .22s var(--ease), box-shadow .22s; }
[data-testid^="stBaseButton"]:hover { transform: scale(1.06); }
[data-testid="stBaseButton-primary"] { color: #0a0908 !important; }
[data-testid="stBaseButton-primary"] p { font-weight: 700; }
[data-testid="stBaseButton-primary"]:hover { box-shadow: 0 8px 30px -8px var(--o); }
[data-testid="stVegaLiteChart"] { transition: transform .35s var(--ease); }
[data-testid="stVegaLiteChart"]:hover { transform: scale(1.035); }

.q { font-family: var(--head); font-size: 1.6rem; font-weight: 700; line-height: 1.25; margin: 12px 0 0;
  text-wrap: balance; animation: focus .8s var(--ease) both; }
@keyframes focus { from { opacity: 0; filter: blur(9px); transform: scale(1.06); } }
.badge { display: inline-block; font-size: .85rem; font-weight: 600; padding: 3px 12px; border-radius: 999px;
  border: 1px solid var(--b); background: var(--f); color: var(--t); }
.badge i { font-style: normal; margin-right: 6px; }
.counts { display: flex; flex-wrap: wrap; gap: 8px; }

/* the three confounding steps */
.steps { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 14px; margin: 6px 0 4px; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px;
  transition: transform .3s var(--ease), border-color .3s; animation: rise .7s var(--ease) both; }
.step:nth-child(2) { animation-delay: .35s; } .step:nth-child(3) { animation-delay: .7s; }
.step:hover { transform: scale(1.07); border-color: var(--o); position: relative; z-index: 3; }
@keyframes rise { from { opacity: 0; translate: 0 26px; } }
.step .t { font-weight: 600; font-size: .95rem; color: var(--muted); }
.step .n { font-family: var(--head); font-weight: 800; font-size: 1.9rem; line-height: 1.1; margin: 8px 0 2px; }
.step .u { font-size: .85rem; color: var(--muted); min-height: 1.3em; }
.bar { height: 8px; border-radius: 8px; background: #2a1c14; margin: 12px 0; overflow: hidden; }
.bar b { display: block; height: 100%; width: var(--w); border-radius: 8px; background: var(--k);
  animation: fill 1.2s var(--ease) both .5s; }
.step:nth-child(2) .bar b { animation-delay: .9s; }
.step:nth-child(3) .bar b { animation: settle 1.5s var(--ease) both 1.3s; }
@keyframes fill { from { width: 0; } }
@keyframes settle { from { width: var(--from); } }
.step p { margin: 0; font-size: .95rem; line-height: 1.5; }

/* trying to prove it wrong */
.trial { list-style: none; margin: 4px 0 0; padding: 0; position: relative; }
.trial li { display: grid; grid-template-columns: 34px 1fr auto; gap: 4px 14px; align-items: start; padding: 0 0 20px; margin: 0;
  position: relative; animation: rise .6s var(--ease) both; animation-delay: calc(var(--i) * .22s); }
.trial li:not(:last-child)::before { content: ""; position: absolute; left: 16px; top: 34px; bottom: 0; width: 2px; background: var(--line); }
.trial .m { width: 34px; height: 34px; border-radius: 50%; display: grid; place-items: center; font-weight: 700;
  background: var(--f); border: 2px solid var(--b); color: var(--t); box-sizing: border-box; transition: transform .25s var(--ease); }
.trial li:hover .m { transform: scale(1.3); }
.trial .h { font-weight: 600; font-size: 1.05rem; line-height: 1.35; padding-top: 5px; }
.trial .s { font-size: .88rem; font-weight: 600; padding-top: 7px; color: var(--muted); }
.trial p { grid-column: 2 / -1; margin: 0; color: var(--muted); font-size: .96rem; line-height: 1.5; }
.trial .off { opacity: .6; }
.round { margin: 22px 0 4px; } .round b { font-family: var(--head); font-size: 1.15rem; }
.round p { margin: 4px 0 0; color: #f0a47c; font-size: 1rem; line-height: 1.5; }

/* searching */
.scan { display: flex; align-items: center; gap: 18px; padding: 16px 20px; border-radius: 16px; background: var(--card);
  border: 1px solid var(--line); font-weight: 600; }
.lens { position: relative; box-sizing: border-box; width: 28px; height: 28px; margin: 6px 14px 12px 8px; flex: none; border: 4px solid var(--o);
  border-radius: 50%; animation: orbit 1.6s linear infinite; }
.lens::after { content: ""; position: absolute; left: 19px; top: 22px; width: 16px; height: 6px; border-radius: 6px; background: var(--d);
  transform: rotate(45deg); }
[data-testid="stAlertContainer"] { background: #2a1a11 !important; color: #fff !important; border: 1px solid var(--d); }
[data-testid="stAlertContainer"] * { color: #fff !important; }
@keyframes orbit { 0% { transform: translate(7px,0); } 25% { transform: translate(0,7px); } 50% { transform: translate(-7px,0); }
  75% { transform: translate(0,-7px); } 100% { transform: translate(7px,0); } }

/* conclusion */
.end { background: var(--r); color: #fff; border-radius: 20px; padding: 30px 32px 26px; margin-top: 10px; }
.end .k { font-weight: 600; }
.end h2 { font-family: var(--head); font-weight: 800; font-size: 1.75rem; line-height: 1.22; margin: 8px 0 14px; padding: 0; color: #fff;
  text-wrap: balance; }
.end ul { margin: 0 0 14px; padding-left: 1.2em; } .end li, .end p { font-size: 1.02rem; line-height: 1.6; margin: 0 0 6px; }
.end .c { border-top: 1px solid rgba(255,255,255,.28); padding-top: 14px; margin-top: 14px; }
@supports (animation-timeline: view()) {
  .end { animation: zoom linear both; animation-timeline: view(); animation-range: entry 0% entry 55%; }
  [data-testid="stVegaLiteChart"] { animation: zoom linear both; animation-timeline: view(); animation-range: entry 0% entry 70%; }
}
@keyframes zoom { from { opacity: .15; scale: .9; } }

@media (max-width: 700px) { .steps { grid-template-columns: 1fr; } .end { padding: 24px 20px; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
"""

HERO_HEIGHT = 300

# A field of survey participants with a magnifying glass that follows the pointer.
_HERO = """<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@112,500..800&display=swap" rel="stylesheet">
<style>html,body{margin:0;background:#0a0908;overflow:hidden}canvas{display:block;width:100%;height:__H__px;cursor:none;touch-action:pan-y}</style>
</head><body><canvas id="c" role="img" aria-label="AHEAD. Ask a health question. See what __N__ people can tell us."></canvas><script>
const c=document.getElementById('c'),x=c.getContext('2d'),H=__H__,ZOOM=1.75;
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
const off=document.createElement('canvas'),o=off.getContext('2d');
let W=0,D=1,dots=[],R=74,lens={x:0,y:0},goal=null,seen=true,frame=0;
const shades=['#e8692c','#a9552a','#7c3a16','#5a2c13','#f3ebe4'];
let s=7;const rnd=()=>(s=(s*16807)%2147483647)/2147483647;
function size(){W=innerWidth;D=Math.min(devicePixelRatio||1,2);R=W<520?52:74;
  for(const k of [c,off]){k.width=W*D;k.height=H*D}
  s=7;dots=Array.from({length:Math.round(W*H/520)},()=>{const q=rnd();
    return{x:rnd()*W,y:rnd()*H,r:1+rnd()*2,p:rnd()*6.28,v:.3+rnd()*.7,c:shades[q<.12?0:q<.4?1:q<.72?2:q<.96?3:4]}});
  if(!goal){lens.x=W*.72;lens.y=H*.45}}
function scene(g,t){g.setTransform(D,0,0,D,0,0);g.fillStyle='#0a0908';g.fillRect(0,0,W,H);
  for(const d of dots){g.fillStyle=d.c;g.beginPath();
    g.arc(d.x+Math.sin(t*d.v+d.p)*7,d.y+Math.cos(t*d.v*.8+d.p)*7,d.r,0,6.29);g.fill()}
  const m=W<520?22:40,f=Math.min(W*.2,132);
  const sh=g.createLinearGradient(0,0,W*.85,0);sh.addColorStop(0,'rgba(10,9,8,.86)');sh.addColorStop(1,'rgba(10,9,8,0)');
  g.fillStyle=sh;g.fillRect(0,0,W,H);
  g.fillStyle='#fff';g.textBaseline='alphabetic';g.font=`800 ${f}px Archivo, system-ui, sans-serif`;
  g.fillText('AHEAD',m-f*.04,H*.56);
  const b=W<520?16:21;g.font=`500 ${b}px Archivo, system-ui, sans-serif`;
  g.fillText('Ask a health question.',m,H*.56+b*2);
  g.fillStyle='#f0a47c';g.fillText('See what __N__ people can tell us.',m,H*.56+b*3.45)}
function draw(ms){const t=still?0:ms/1000;scene(o,t);x.setTransform(1,0,0,1,0,0);x.drawImage(off,0,0);x.setTransform(D,0,0,D,0,0);
  const to=goal||(still?lens:{x:W*(.5+.36*Math.sin(t*.42)),y:H*(.47+.2*Math.sin(t*.84))}),e=goal?.22:.05;
  lens.x+=(to.x-lens.x)*e;lens.y+=(to.y-lens.y)*e;const{x:a,y:b}=lens;
  x.lineCap='round';x.strokeStyle='#7c3a16';x.lineWidth=15;const q=Math.SQRT1_2;
  x.beginPath();x.moveTo(a+(R+9)*q,b+(R+9)*q);x.lineTo(a+(R+62)*q,b+(R+62)*q);x.stroke();
  x.save();x.beginPath();x.arc(a,b,R,0,6.29);x.clip();
  x.translate(a,b);x.scale(ZOOM,ZOOM);x.translate(-a,-b);x.drawImage(off,0,0,W,H);x.restore();
  const g=x.createRadialGradient(a-R*.35,b-R*.45,0,a,b,R);g.addColorStop(0,'rgba(255,255,255,.07)');g.addColorStop(.5,'rgba(255,255,255,0)');
  g.addColorStop(1,'rgba(232,105,44,.2)');x.fillStyle=g;x.beginPath();x.arc(a,b,R,0,6.29);x.fill();
  x.strokeStyle='#e8692c';x.lineWidth=6;x.beginPath();x.arc(a,b,R+1,0,6.29);x.stroke()}
function loop(ms){frame=0;if(!seen||document.hidden)return;draw(ms);frame=requestAnimationFrame(loop)}
function wake(){if(!frame)frame=requestAnimationFrame(loop)}
c.addEventListener('pointermove',e=>{goal={x:e.offsetX,y:e.offsetY};wake()});
c.addEventListener('pointerleave',()=>{goal=null});
addEventListener('resize',()=>{size();wake()});document.addEventListener('visibilitychange',wake);
new IntersectionObserver(e=>{seen=e[0].isIntersecting;if(seen)wake()}).observe(c);
size();wake();
</script></body></html>"""


def hero(n_people: int = 0) -> str:
    return _HERO.replace("__H__", str(HERO_HEIGHT)).replace("__N__", f"{n_people:,}" if n_people else "thousands of")


# label -> (fill, border, text): the icon and the words carry the meaning, shade supports it
_BADGE = {ACCEPTED: (ORANGE, ORANGE, "#0a0908"), WEAKENED: (RUST, DIRTY, WHITE),
          CONFOUNDED: ("transparent", ORANGE, WHITE), REJECTED: ("transparent", "#6b5a4f", WHITE)}


def badge(label: str, text: str = "") -> str:
    fill, border, ink = _BADGE.get(label, _BADGE[REJECTED])
    icon, name, _ = plain.VERDICT[label]
    return (f'<span class="badge" style="--f:{fill};--b:{border};--t:{ink}"><i>{icon}</i>{esc(text or name)}</span>')


def counts(results: List[HypothesisResult]) -> str:
    n: Dict[str, int] = {}
    for r in results:
        n[r.verdict.label] = n.get(r.verdict.label, 0) + 1
    order = [k for k in plain.VERDICT if k in n]
    return '<div class="counts">' + "".join(badge(k, f"{plain.VERDICT[k][1]}: {n[k]}") for k in order) + "</div>"


def heading(r: HypothesisResult) -> str:
    return f'{badge(r.verdict.label)}<div class="q">{esc(plain.question(r))}</div>'


def steps(items: List[dict]) -> str:
    """The three confounding steps; the last bar moves from the first look to the fair comparison."""
    first = items[0]["width"]
    out = []
    for item, color in zip(items, (BEFORE, DIRTY, ORANGE)):
        out.append(f'<div class="step"><div class="t">{esc(item["title"])}</div><div class="n">{esc(item["number"])}</div>'
                   f'<div class="u">{esc(item["unit"])}</div>'
                   f'<div class="bar"><b style="--w:{item["width"]:.0f}%;--from:{first:.0f}%;--k:{color}"></b></div>'
                   f'<p>{esc(item["text"])}</p></div>')
    return '<div class="steps">' + "".join(out) + "</div>"


_MARK = {plain.PASS: ("✓", ORANGE, ORANGE, "#0a0908"), plain.PARTLY: ("◐", RUST, DIRTY, WHITE),
         plain.FAIL: ("✕", "transparent", ORANGE, WHITE), plain.OPEN: ("–", "transparent", "#6b5a4f", MUTED)}


def trial(items: List[dict]) -> str:
    """The list of attempts to prove an idea wrong, with how each one ended."""
    rows = []
    for i, c in enumerate(items):
        icon, fill, border, ink = _MARK[c["status"]]
        off = ' class="off"' if c["status"] == plain.OPEN else ""
        rows.append(f'<li style="--i:{i};--f:{fill};--b:{border};--t:{ink}"><span class="m">{icon}</span>'
                    f'<span class="h">{esc(c["doubt"])}</span><span class="s">{esc(c["status"])}</span>'
                    f'<p{off}>{esc(c["text"])}</p></li>')
    return '<ol class="trial">' + "".join(rows) + "</ol>"


def round_title(number: int, doubt: str) -> str:
    return f'<div class="round"><b>Round {number}</b>' + (f"<p>{esc(doubt)}</p>" if doubt else "") + "</div>"


def searching(text: str) -> str:
    return ('<div class="scan"><span class="lens"></span>'
            f'<span>{esc(text)}</span></div>')


def conclusion(c: dict) -> str:
    points = "".join(f"<li>{esc(p)}</li>" for p in c["points"])
    return (f'<div class="end"><div class="k">Conclusion</div><h2>{esc(c["headline"])}</h2>'
            f'{"<ul>" + points + "</ul>" if points else ""}<p>{esc(c["meaning"])}</p>'
            f'<p class="c">{esc(c["caution"])}</p></div>')

"""Self-contained, offline world replay for notebook and browser review."""

import html
import json
from pathlib import Path

from IPython.display import HTML

from shared.visualization import COLORS


def replay_frames(episode):
    frames = [{"state": episode["initial_state"], "step": 0, "reasoning": "Начальное состояние",
               "action": "—", "executed": "—", "reward": None, "error": None}]
    frames.extend({"state": step["state_after"], "step": step["decision_index"],
                   "reasoning": step.get("reasoning") or step.get("response") or "",
                   "action": step.get("predicted_action"), "executed": step.get("executed_action"),
                   "reward": step.get("reward"), "error": step.get("error")}
                  for step in episode["steps"])
    return frames


def world_replay(episode, output_path=None):
    data = json.dumps({"title": f"{episode['task']} · мир {episode['environment_seed']}",
                       "frames": replay_frames(episode), "colors": COLORS}, ensure_ascii=True)
    data = data.replace("<", "\\u003c").replace("&", "\\u0026")
    page = r'''<!doctype html><html lang="ru"><meta charset="utf-8"><style>
body{font:14px system-ui;margin:12px;background:#f7f8fa;color:#18202b}h3{margin:0 0 10px}
.layout{display:flex;gap:18px;flex-wrap:wrap}canvas{background:white;border:1px solid #ccc;border-radius:8px}
.info{max-width:480px;min-width:250px;flex:1}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:12px;border-radius:8px;min-height:55px}
button,select{font:inherit;padding:6px 10px;margin:6px 5px 6px 0}input{width:min(440px,90%)}
.error{color:#a22020}#counter{font-weight:600}small{color:#465369}</style>
<h3 id="title"></h3><div class="layout"><div><canvas id="world" width="444" height="444"></canvas>
<div><button id="prev">←</button><button id="play">▶ Играть</button><button id="next">→</button>
<select id="speed"><option value="250">Быстро</option><option value="600" selected>Обычно</option><option value="1200">Медленно</option></select></div>
<input id="step" type="range" min="0" value="0"><span id="counter"></span>
<div><small>★ игрок · Z зомби · S скелет · C корова · → стрела</small></div></div>
<div class="info"><div id="stats"></div><h4>Рассуждение модели</h4><pre id="reasoning"></pre>
<h4>Действие и результат</h4><pre id="action"></pre><p class="error" id="error"></p><small id="legend"></small></div></div>
<script>const data=__DATA__;const frames=data.frames;let index=0,timer=null;
const el=id=>document.getElementById(id);const canvas=el('world'),ctx=canvas.getContext('2d');
el('title').textContent=data.title;el('step').max=frames.length-1;
function draw(){const f=frames[index],s=f.state,map=s.map,n=map.length,size=24,offset=28;
 ctx.clearRect(0,0,444,444);ctx.font='11px system-ui';ctx.textAlign='center';
 for(let y=0;y<n;y++)for(let x=0;x<map[y].length;x++){
  ctx.fillStyle=data.colors[map[y][x]]||'#999';ctx.fillRect(offset+x*size,offset+y*size,size,size);
  ctx.strokeStyle='rgba(255,255,255,.3)';ctx.strokeRect(offset+x*size,offset+y*size,size,size);}
 ctx.fillStyle='#253041';for(let p=0;p<n;p++){ctx.fillText(p,offset+(p+.5)*size,18);ctx.fillText(p,14,offset+(p+.67)*size);}
 const symbols={zombies:'Z',skeletons:'S',cows:'C',arrows:'→'};ctx.font='bold 17px system-ui';
 for(const e of s.entities){const [y,x]=e.position;ctx.fillStyle='white';ctx.strokeStyle='#111';ctx.lineWidth=3;
  ctx.strokeText(symbols[e.kind]||'?',offset+(x+.5)*size,offset+(y+.73)*size);ctx.fillText(symbols[e.kind]||'?',offset+(x+.5)*size,offset+(y+.73)*size);}
 const [py,px]=s.position;ctx.fillStyle='#ffea00';ctx.strokeStyle='#111';ctx.font='bold 25px system-ui';ctx.lineWidth=2;
 ctx.strokeText('★',offset+(px+.5)*size,offset+(py+.8)*size);ctx.fillText('★',offset+(px+.5)*size,offset+(py+.8)*size);
 el('step').value=index;el('counter').textContent=' '+index+' / '+(frames.length-1);
 const inventory=Object.entries(s.inventory).filter(([k,v])=>v>0).map(([k,v])=>k+'='+v).join(', ')||'пусто';
 el('stats').textContent='Шаг '+f.step+' · позиция ['+s.position+'] · '+s.facing+' · здоровье '+s.health+' · энергия '+s.energy+' · инвентарь: '+inventory;
 el('reasoning').textContent=f.reasoning||'—';el('action').textContent='Предсказано: '+(f.action||'—')+'\nВыполнено: '+(f.executed||'—')+'\nНаграда: '+(f.reward??'—');
 el('error').textContent=f.error||'';el('legend').textContent='Карта показана для просмотра человеком. Модель получала только локальный обзор 9×9.';}
function stop(){clearInterval(timer);timer=null;el('play').textContent='▶ Играть';}
function play(){if(timer){stop();return;}if(index===frames.length-1)index=0;
 el('play').textContent='❚❚ Пауза';timer=setInterval(()=>{if(index<frames.length-1){index++;draw();}else stop();},Number(el('speed').value));draw();}
el('play').onclick=play;el('prev').onclick=()=>{stop();index=Math.max(0,index-1);draw();};
el('next').onclick=()=>{stop();index=Math.min(frames.length-1,index+1);draw();};
el('step').oninput=e=>{stop();index=Number(e.target.value);draw();};
el('speed').onchange=()=>{if(timer){stop();play();}};draw();</script></html>'''.replace("__DATA__", data)
    if output_path is not None:
        Path(output_path).write_text(page, encoding="utf-8")
    return HTML('<iframe sandbox="allow-scripts" style="border:0;width:100%;height:670px" srcdoc="'
                + html.escape(page, quote=True) + '"></iframe>')

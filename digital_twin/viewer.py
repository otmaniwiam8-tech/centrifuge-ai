"""Viewer Three.js interactif (HTML autonome pour st.components.v1.html). Géométrie procédurale ; un modèle GLB (Blender)
placé dans digital_twin/assets/centrifuge.glb peut remplacer la géométrie (voir README)."""
import json
from utils.config import THEME

COLORS = {"ok": "#22C55E", "watch": "#F59E0B", "critical": "#EF4444", "unknown": "#6B7280"}
INFO = {
    "Corps principal (bol)": "Bol / rotor de la centrifugeuse Sulzer CFG-42. Capteur associé : vibration (accéléromètre sur le carter du rotor).",
    "Moteur": "Moteur d'entraînement. Aucune donnée moteur dans le dataset : état déduit du torque (% de la charge nominale) uniquement.",
    "Arbre de transmission": "Arbre entre moteur et boîte. Torque mesuré sur l'arbre de sortie de la boîte (transducteur).",
    "Accouplement": "Accouplement d'entraînement. État déduit du torque.",
    "Roulement côté solide": "Palier principal côté solide : thermocouple 30-TI-3273 ; vibration globale.",
    "Roulement côté liquide": "Palier principal côté liquide : thermocouple 30-TI-3275 (gris si donnée invalide).",
    "Carter": "Carter et composants visibles. État déduit de la vibration.",
}


def build_html(states: dict, values: dict, hi=None, height=520, mode_label="Valeurs observées"):
    payload = {"states": states, "colors": COLORS, "info": INFO, "values": {k: (None if v != v else round(v, 2)) for k, v in values.items()},
               "hi": None if hi is None else round(hi, 1), "mode": mode_label, "bg": THEME["bg"], "card": THEME["card"], "text": THEME["text"]}
    return f"""<div id="wrap" style="position:relative;width:100%;height:{height}px;background:{THEME['bg']};border-radius:10px;overflow:hidden;font-family:sans-serif">
<div id="panel" style="position:absolute;top:10px;left:10px;max-width:290px;background:{THEME['card']};color:{THEME['text']};padding:10px 12px;border-radius:8px;font-size:13px;z-index:5;line-height:1.4">
<b>Jumeau numérique — CFG-42</b><br><span id="mode" style="color:#94A3B8"></span><br><span id="hi"></span><hr style="border:0;border-top:1px solid #2a3a52"><div id="sel">Cliquez sur un composant.</div></div>
<div id="c" style="width:100%;height:100%"></div></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const P={json.dumps(payload)};
document.getElementById('mode').textContent=P.mode+' (modèle procédural simplifié)';
document.getElementById('hi').innerHTML=P.hi===null?'HI : n/d':'Health Index : <b>'+P.hi+'</b> / 100';
const el=document.getElementById('c'),W=el.clientWidth,H=el.clientHeight;
const scene=new THREE.Scene();scene.background=new THREE.Color(P.bg);
const cam=new THREE.PerspectiveCamera(45,W/H,0.1,200);cam.position.set(9,6,11);
const ren=new THREE.WebGLRenderer({{antialias:true}});ren.setSize(W,H);el.appendChild(ren.domElement);
const ctl=new THREE.OrbitControls(cam,ren.domElement);ctl.enableDamping=true;
scene.add(new THREE.AmbientLight(0xffffff,0.65));const dl=new THREE.DirectionalLight(0xffffff,0.8);dl.position.set(6,10,8);scene.add(dl);
const grid=new THREE.GridHelper(24,24,0x2a3a52,0x1c2a40);grid.position.y=-1.6;scene.add(grid);
const parts={{}};const pick=[];
function mat(n){{return new THREE.MeshStandardMaterial({{color:P.colors[P.states[n]||'unknown'],metalness:0.35,roughness:0.5,transparent:n==='Carter',opacity:n==='Carter'?0.28:1}});}}
function add(n,geo,x,y,z,rx,ry,rz){{const m=new THREE.Mesh(geo,mat(n));m.position.set(x,y,z);m.rotation.set(rx||0,ry||0,rz||0);m.userData.name=n;scene.add(m);pick.push(m);(parts[n]=parts[n]||[]).push(m);}}
const cyl=(r,l,s)=>new THREE.CylinderGeometry(r,r,l,s||40);const Z=Math.PI/2;
add('Moteur',new THREE.BoxGeometry(2.6,1.6,1.6),-6,0,0);
add('Arbre de transmission',cyl(0.18,3.2),-3.6,0,0,0,0,Z);
add('Accouplement',cyl(0.55,0.7),-4.5,0,0,0,0,Z);
add('Corps principal (bol)',cyl(1.35,5,60),0.8,0,0,0,0,Z);
add('Roulement côté solide',cyl(0.62,0.7),-2.2,0,0,0,0,Z);
add('Roulement côté liquide',cyl(0.62,0.7),4.3,0,0,0,0,Z);
add('Carter',new THREE.BoxGeometry(5.6,3.2,3.2),0.8,0,0);
add('Carter',new THREE.BoxGeometry(14,0.3,3.6),-0.5,-1.6,0);
const ray=new THREE.Raycaster(),mp=new THREE.Vector2();
ren.domElement.addEventListener('click',e=>{{const r=ren.domElement.getBoundingClientRect();mp.x=((e.clientX-r.left)/r.width)*2-1;mp.y=-((e.clientY-r.top)/r.height)*2+1;
ray.setFromCamera(mp,cam);const h=ray.intersectObjects(pick);if(!h.length)return;const n=h[0].object.userData.name;
const lab={{ok:'Normal',watch:'Surveillance',critical:'Anomalie importante',unknown:'Données indisponibles'}}[P.states[n]||'unknown'];
const v=P.values;document.getElementById('sel').innerHTML='<b>'+n+'</b><br>État : <b style="color:'+P.colors[P.states[n]||'unknown']+'">'+lab+'</b><br>'+P.info[n]+
'<br><small>Torque '+v.Torque+' | Vib. '+v.Vibration+' | T solide '+v.Temp_Solid+' | T liquide '+v.Temp_Liquid+'</small>';
Object.values(parts).flat().forEach(m=>m.scale.set(1,1,1));(parts[n]||[]).forEach(m=>m.scale.set(1.04,1.04,1.04));}});
(function loop(){{requestAnimationFrame(loop);ctl.update();ren.render(scene,cam);}})();
</script>"""

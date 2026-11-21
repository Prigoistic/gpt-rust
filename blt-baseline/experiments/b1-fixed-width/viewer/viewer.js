const $ = id => document.getElementById(id);
const lanes = ["ar","block","visible"];
const labels = ["Byte at a time","Block of four","Visible first"];
const colors = ["#c4d8ab","#e6af85","#9acbd0"];
let raf=0;
let archive, events=[], key="prose", t=150, playing=false, live=false, liveLane=null, last=0, duration=1800, tracks=[];
const ms = n => n == null ? "—" : n.toFixed(1);
const decode = ids => new TextDecoder().decode(Uint8Array.from(ids.filter(x=>x>=4), x=>x-4),{stream:true});
function rebuild() {
  tracks=lanes.map(lane=>{
    const log=events.filter(e=>e.lane===lane);
    let ids=[], visible=null, first=null, sixteen=null;
    const points=log.filter(e=>e.kind==="commit").map(e=>{
      ids=ids.concat(e.ids);
      const bytes=ids.filter(x=>x>=4).length, text=decode(ids);
      if(bytes && first===null) first=e.ms;
      if(text.trim() && visible===null) visible=e.ms;
      if(bytes>=16 && sixteen===null) sixteen=e.ms;
      return {...e,bytes,text,pending:bytes-new TextEncoder().encode(text).length};
    });
    return {points,first,visible,sixteen,end:log.find(e=>e.kind==="end")?.ms};
  });
  duration=Math.max(1,...tracks.map(r=>r.end||r.points.at(-1)?.ms||0));
  if(live) duration=Math.max(duration,1800);
  $("seek").max=duration;
  $("quotation").textContent=events.find(e=>e.kind==="start")?.text || archive.find(e=>e.kind==="start" && e.prompt===key)?.text || "";
  $("metrics").innerHTML=tracks.map((r,i)=>'<tr><td>'+labels[i]+'</td>'+[r.first,r.visible,r.sixteen,r.end].map(x=>'<td>'+ms(x)+'</td>').join('')+'</tr>').join('');
}
function makeOutputs(){
  $("outputs").replaceChildren(...labels.map((label,i)=>{
    const div=document.createElement("div");div.className="out";
    div.innerHTML='<label class="c'+i+'"></label><pre></pre><div class="hex"></div><small></small>';div.firstChild.textContent=label;
    return div;
  }));
}
function limit(){return $("zoom").value==="startup"&&!live?Math.min(250,duration):duration;}
function domainMs(){return Math.ceil(limit()/250)*250;}
function geometry(){const w=$("raster").clientWidth;return {w,left:w<520?54:94,right:w-18};}
function draw(){
  const canvas=$("raster"),{w,left,right}=geometry(),h=225,dpr=window.devicePixelRatio||1;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
  const c=canvas.getContext("2d");c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
  const domain=domainMs(),x=v=>left+(right-left)*v/domain;
  c.font="10px ui-monospace, monospace";c.textBaseline="middle";
  for(let tick=0;tick<=domain;tick+=domain/(w<520?4:8)){
    c.fillStyle="#30362e";c.fillRect(x(tick),18,1,173);c.fillStyle="#a0a69a";c.textAlign=tick===domain?"right":"center";c.fillText(Math.round(tick)+(tick===domain?" ms":""),x(tick),205);
  }
  tracks.forEach((r,i)=>{
    const y=70+59*i;
    c.textAlign="left";c.fillStyle=colors[i];c.fillText((w<520?["AR","Block","Visible"]:["Bytewise","Block ×4","Visible first"])[i],9,y-23);
    c.fillStyle="#343a31";c.fillRect(left,y+2,right-left,1);
    let n=0;
    for(const pt of r.points){
      if(pt.ms>domain)break;
      c.fillStyle=colors[i];c.globalAlpha=live||pt.ms<=t?1:.36;
      for(const id of pt.ids){if(id>=4){c.fillRect(x(pt.ms)-2,y-++n*1.13,3.6,2.3);}}
    }
    c.globalAlpha=1;
    if(r.visible!=null && r.visible<=domain){c.fillStyle=colors[i];c.beginPath();c.arc(x(r.visible),y+2,3,0,Math.PI*2);c.fill();}
  });
  c.fillStyle="#eeeee2";c.fillRect(x(t),12,1,182);
}
function render(){
  $("seek").max=limit();
  $("clock").textContent=Math.round(t)+" ms";$("seek").value=t;
  $("play").textContent=playing?"Pause":t>=limit()?"Replay":"Play";
  tracks.forEach((r,i)=>{
    const at=live?r.points.at(-1):r.points.findLast(p=>p.ms<=t);
    const box=$("outputs").children[i], s=at?.text||"";
    box.querySelector("pre").textContent=at?s.replace(/^ /,"␣"):"·";
    const hex=at?.ids.filter(id=>id>=4).map(id=>(id-4).toString(16).padStart(2,"0").toUpperCase()).join(" ");
    box.querySelector(".hex").textContent=hex?"Hex  "+hex+(at.pending>0?"  ·  UTF-8 pending":""):"Hex  —";
    const detail = at?.proposed.length ? " · "+at.accepted+"/"+at.proposed.length+" draft IDs matched" : "";
    box.querySelector("small").textContent=(at?.bytes||0)+" / 40 bytes"+detail;
  });draw();
}
function replay(k){
  key=k;live=false;playing=false;events=archive.filter(e=>e.prompt===key);rebuild();
  t=Math.min(k==="hindi"?150:110,limit());$("mode").textContent="Recorded replay";$("status").textContent="";
  $("foot").textContent="Dot = first readable character.  ␣ = space.  One instrumented T4 run per policy, aligned at request start.";
  render();
}
function frame(now){
  if(!playing)return;
  t=Math.min(limit(),t+(now-last)*Number($("rate").value));last=now;
  if(t>=limit())playing=false;render();if(playing)raf=requestAnimationFrame(frame);
}
$("play").onclick=()=>{cancelAnimationFrame(raf);if(playing){playing=false;render();return;}if(t>=limit())t=0;playing=true;last=performance.now();raf=requestAnimationFrame(frame);};
$("seek").oninput=()=>{playing=false;t=Number($("seek").value);render();};
$("raster").onclick=e=>{if(live)return;const {left,right}=geometry();t=Math.max(0,Math.min(limit(),(e.offsetX-left)/(right-left)*domainMs()));playing=false;render();};
$("zoom").onchange=()=>{playing=false;t=Math.min(t,limit());render();};
$("prompt").onchange=()=>replay($("prompt").value);
function controls(disabled){for(const id of ["prompt","play","seek","rate","zoom","live"])$(id).disabled=disabled;}
$("live").onclick=async()=>{
  playing=false;$("zoom").value="full";live=true;t=0;events=[];controls(true);rebuild();render();
  $("mode").textContent="Live capture";$("status").textContent="Connecting to T4…";
  $("foot").textContent="Policies run in sequence on one GPU. Each clock starts with its request.";
  let done=false;
  try{
    const response=await fetch("/capture/"+key,{method:"POST"});
    if(!response.ok)throw Error(response.status===409?"The T4 capture is busy.":"Unable to start capture.");
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();let buffer="";
    while(true){const part=await reader.read();if(part.done)break;
      buffer+=part.value;let newline;
      while((newline=buffer.indexOf("\n"))>=0){
        const e=JSON.parse(buffer.slice(0,newline));buffer=buffer.slice(newline+1);
        if(e.kind==="error")throw Error(e.message);
        if(e.kind==="status")$("status").textContent=e.message+(e.lane?" · "+labels[lanes.indexOf(e.lane)]:"")+"…";
        if(e.kind==="done")done=true;
        if(e.prompt===key && ["start","commit","end"].includes(e.kind)){
          events.push(e);t=e.ms||0;if(e.kind==="start")$("status").textContent="Streaming · "+labels[lanes.indexOf(e.lane)];
          rebuild();render();
        }
      }
    }
    if(!done)throw Error("Capture ended before verification.");
    live=false;rebuild();t=duration;render();$("mode").textContent="Fresh capture · replay";$("status").textContent="All three outputs verified.";
  }catch(err){replay(key);$("status").textContent=err.message+" Recorded replay restored.";}
  finally{controls(false);}
};
async function init(){
  archive=await (await fetch("traces.json")).json();makeOutputs();replay(key);
  const caps=await (await fetch("capabilities")).json();$("live").disabled=!caps.live;
  if(!caps.live)$("status").textContent="Offline replay";
  new ResizeObserver(render).observe($("raster"));
}
init().catch(()=>{$("status").textContent="Trace data unavailable. Start the local viewer again.";});

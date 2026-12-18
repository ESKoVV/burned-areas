"use strict";
const $=id=>document.getElementById(id);
const canvas=$("canvas"), ctx=canvas.getContext("2d");
const nf=new Intl.NumberFormat("ru-RU",{maximumFractionDigits:2});
const df=new Intl.DateTimeFormat("ru-RU",{day:"2-digit",month:"2-digit",year:"numeric",timeZone:"UTC"});
const parsedDate=s=>df.format(new Date(s+"T00:00:00Z"));
const layerNames={before:"До пожара",after:"После пожара",prediction:"Прогноз",truth:"Эталон CAL FIRE",error:"Карта ошибок"};
const colors={prediction:[245,114,49],truth:[65,204,224],tp:[85,196,131],fp:[253,134,54],fn:[194,134,247]};
let scenes=[], scene=null, customFile=null, result=null, worker=null, request=null, generation=0, layer="prediction", scheduled=0;
let predicted=null;
function status(s){$("status").textContent=s;}
function method(){return $("method").value;}
function controls(){
  const hasData=Boolean(result);
  for(const id of ["method","threshold","save"]) $(id).disabled=!hasData;
  for(const btn of document.querySelectorAll("[data-layer]")){
    btn.disabled=!hasData || (["truth","error"].includes(btn.dataset.layer)&&!result?.truth);
    const active=btn.dataset.layer===layer;
    btn.classList.toggle("on",active);btn.setAttribute("aria-pressed",String(active));
  }
}
function configureMethod(){
  const rf=method()==="rf"; const slider=$("threshold");
  slider.min=rf?"0":"-0.20";slider.max="1";slider.value=rf?"0.50":"0.18";
  $("thresholdLabel").textContent=rf?"Порог вероятности":"Порог dNBR";
}
function legend(items){
  $("legend").replaceChildren(...items.map(([name,color])=>{
    const span=document.createElement("span");
    if(color){const dot=document.createElement("i");dot.style.background="rgb("+color.join(",")+")";span.append(dot);}
    span.append(name);return span;
  }));
}
function scaleBar(){
  if(!result)return;
  const px=Math.min(canvas.clientWidth/result.width,canvas.clientHeight/result.height);
  const km=result.width>=100?1:.1;
  $("scale").textContent=km===1?"1 км":"100 м";
  $("scale").style.setProperty("--bar",Math.max(1,km*50*px)+"px");
  $("scale").style.display=px>0?"block":"none";
}
function render(){
  scheduled=0;
  const threshold=Number($("threshold").value);
  $("thresholdValue").textContent=threshold.toFixed(2).replace(".",",");
  if(!result)return;
  const {width,height,valid,p,d,before,after,truth}=result;
  const image=new ImageData(new Uint8ClampedArray(layer==="before"?before:after),width,height);
  const rgb=image.data, rf=method()==="rf";
  let tp=0,fp=0,fn=0,count=0,ref=0;
  for(let i=0;i<valid.length;i++){
    if(!valid[i])continue;
    const guess=rf?p[i]>threshold:d[i]>=Math.fround(threshold);
    const label=truth?.[i]===1;
    predicted[i]=guess?1:0;
    count+=Number(guess);ref+=Number(label);
    if(guess && label)tp++;else if(guess)fp++;else if(label)fn++;
    let color;
    if(layer==="prediction"&&guess)color=colors.prediction;
    if(layer==="truth"&&label)color=colors.truth;
    if(layer==="error")color=guess?(label?colors.tp:colors.fp):(label?colors.fn:null);
    if(color)for(let k=0;k<3;k++)rgb[4*i+k]=rgb[4*i+k]*.40+color[k]*.60;
  }
  ctx.putImageData(image,0,0);canvas.classList.add("ready");
  $("area").textContent=nf.format(count*.04);
  $("ref").textContent=truth?nf.format(ref*.04)+" га":"—";
  $("iou").textContent=truth&&(tp+fp+fn)>0?(tp/(tp+fp+fn)).toFixed(3).replace(".",","):"—";
  $("mapcaption").textContent=(layer==="truth"&&scene?.id==="own"?"Эталон файла":layerNames[layer]);
  $("mapcaption").style.display="block";scaleBar();
  if(layer==="error")legend([["Верно выделено",colors.tp],["Ложная гарь",colors.fp],["Пропуск",colors.fn]]);
  else if(layer==="prediction")legend([["Выделенная гарь",colors.prediction],[rf?"Random Forest":"dNBR"]]);
  else if(layer==="truth")legend([[scene?.id==="own"?"Разметка файла":"Эталон CAL FIRE",colors.truth]]);
  else legend([["Спутниковый снимок · RGB"]]);
}
function queueRender(){if(!scheduled)scheduled=requestAnimationFrame(render);}
async function loadScene(chosen,file=null){
  const token=++generation;
  worker?.terminate();request?.abort();request=new AbortController();
  scene=chosen;result=null;predicted=null;layer="prediction";
  $("maptitle").textContent=chosen.title;$("tile").textContent=chosen.tile||"Свой фрагмент";
  $("beforeDate").textContent=chosen.before?parsedDate(chosen.before):"Из файла";
  $("afterDate").textContent=chosen.after?parsedDate(chosen.after):"Из файла";
  if(file){$("beforeDate").textContent=$("afterDate").textContent="Не указана";}
  $("example").href="data/"+(file?(scenes[0]?.id || "scene-1"):chosen.id)+".npz";
  for(const id of ["area","ref","iou"])$(id).textContent="—";
  canvas.classList.remove("ready");$("scale").style.display=$("mapcaption").style.display="none";
  $("map").style.backgroundImage=chosen.id==="scene-1"?"":"none";
  legend([]);controls();queueRender();status(file?"Читаем файл…":"Загружаем снимки…");
  try{
    if(file && file.size>16*1024*1024)throw new Error("Выберите NPZ размером до 16 МБ.");
    let buffer;
    if(file)buffer=await file.arrayBuffer();
    else {
      const response=await fetch("data/"+(chosen.input || chosen.id+".npz"),{signal:request.signal});
      if(!response.ok)throw new Error("Не удалось загрузить снимки.");
      const total=Number(response.headers.get("content-length"));
      if(response.body && total>0) {
        const reader=response.body.getReader(), chunks=[];
        let size=0;
        while(true){
          const {value,done}=await reader.read();if(done)break;
          chunks.push(value);size+=value.length;
          if(token===generation)status("Загружаем снимки · "+Math.min(100,Math.round(size/total*100))+"%");
        }
        const bytes=new Uint8Array(size);let offset=0;
        for(const chunk of chunks){bytes.set(chunk,offset);offset+=chunk.length;}
        buffer=bytes.buffer;
      } else buffer=await response.arrayBuffer();
    }
    if(token!==generation)return;
    const current=new Worker("worker.js?v=2");worker=current;
    current.onmessage=({data})=>{
      if(token!==generation)return;
      if(data.progress){status(data.progress);return;}
      if(data.error){status("Не удалось открыть фрагмент. "+data.error);current.terminate();return;}
      result=data.result;predicted=new Uint8Array(result.valid.length);
      canvas.width=result.width;canvas.height=result.height;
      status("");controls();queueRender();current.terminate();
    };
    current.onerror=()=>{if(token===generation)status("Ошибка расчёта. Выберите участок повторно.");current.terminate();};
    current.postMessage({buffer,compact:!file && Boolean(chosen.input)},[buffer]);
  }catch(e){if(token===generation)status(e.message+" Выберите другой участок или файл.");}
}
$("scene").addEventListener("change",()=>{
  if($("scene").value==="own")loadScene({id:"own",title:customFile.name},customFile);
  else loadScene(scenes.find(s=>s.id===$("scene").value));
});
$("file").addEventListener("change",()=>{
  const f=$("file").files[0];if(!f)return;
  customFile=f;
  if(!$("scene").querySelector('option[value="own"]'))$("scene").add(new Option("Свой фрагмент","own"));
  $("scene").value="own";$("file").value="";loadScene({id:"own",title:f.name},f);$("map").scrollIntoView({block:"center"});
});
$("method").addEventListener("change",()=>{configureMethod();layer="prediction";controls();queueRender();});
$("threshold").addEventListener("input",queueRender);
for(const button of document.querySelectorAll("[data-layer]"))button.addEventListener("click",()=>{layer=button.dataset.layer;controls();queueRender();});
new ResizeObserver(scaleBar).observe(canvas);
$("save").addEventListener("click",()=>{
  if(!result)return;if(scheduled){cancelAnimationFrame(scheduled);render();}
  const out=document.createElement("canvas");out.width=result.width;out.height=result.height;
  const pixels=new ImageData(result.width,result.height);
  for(let i=0;i<predicted.length;i++){
    if(!result.valid[i])continue;
    const v=predicted[i]*255;pixels.data.set([v,v,v,255],4*i);
  }
  out.getContext("2d").putImageData(pixels,0,0);
  const filename=(scene.id==="own"?"fragment":scene.id)+"-"+method()+"-"+$("threshold").value+".png";
  out.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob),a=document.createElement("a");
    a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);},"image/png");
});
(async()=>{
  try{
    controls();const response=await fetch("data/scenes.json");if(!response.ok)throw Error();
    scenes=await response.json();$("scene").replaceChildren(...scenes.map(s=>new Option(s.title,s.id)));
    $("scene").disabled=false;await loadScene(scenes[0]);
  }catch(e){status("Не удалось загрузить список участков. Обновите страницу.");}
})();

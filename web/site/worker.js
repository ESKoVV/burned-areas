importScripts("vendor/fflate.js");

const pixelsLimit = 512 * 512;
let trees;
let loadingTrees;
async function forest() {
  if (trees) return trees;
  if (!loadingTrees) loadingTrees = (async () => {
    const response = await fetch("data/forest.gz");
    if (!response.ok) throw new Error("Не удалось загрузить модель. Попробуйте ещё раз.");
    const raw = fflate.gunzipSync(new Uint8Array(await response.arrayBuffer()));
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    let cursor = 0;
    const integer = () => { const n = view.getUint32(cursor,true); cursor += 4; return n; };
    function array(Type,n) {
      const length = n * Type.BYTES_PER_ELEMENT;
      const result = new Type(raw.slice(cursor,cursor+length).buffer);
      cursor += length; return result;
    }
    const result = Array.from({length:integer()}, () => {
      const n = integer();
      return {left:array(Int32Array,n),right:array(Int32Array,n),feature:array(Int32Array,n),
              threshold:array(Float64Array,n),p:array(Float64Array,n)};
    });
    if (cursor !== raw.length) throw new Error("Не удалось прочитать модель.");
    trees = result; return trees;
  })().finally(() => { loadingTrees = null; });
  return loadingTrees;
}

function readNpy(bytes, mask=false) {
  function invalid() { throw new Error("Проверьте размер, тип и порядок каналов в файле NPZ."); }
  if (!bytes || bytes[0] !== 147 || String.fromCharCode(...bytes.slice(1,6)) !== "NUMPY") invalid();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = bytes[6];
  if (![1,2,3].includes(version)) invalid();
  const start = version===1 ? 10 : 12;
  const end = start+(version===1 ? view.getUint16(8,true) : view.getUint32(8,true));
  if (end > 65536 || end>bytes.length) invalid();
  const header = new TextDecoder().decode(bytes.subarray(start,end));
  if (!/'fortran_order'\s*:\s*False/.test(header)) invalid();
  const dtype = /'descr'\s*:\s*'([^']+)'/.exec(header)?.[1];
  const shape = /'shape'\s*:\s*\(([\d,\s]+)\)/.exec(header)?.[1].split(",").map(x=>x.trim()).filter(Boolean).map(Number);
  if (!shape || shape.length<2 || !(shape[0]>0 && shape[1]>0 && shape[0]<=512 && shape[1]<=512)) invalid();
  if (mask ? !(shape.length===2 || (shape.length===3 && shape[2]===1)) : !(shape.length===3 && shape[2]===12)) invalid();
  if (mask ? !["|b1","|u1"].includes(dtype) : dtype !== "<u2") invalid();
  const length = shape.reduce((a,b)=>a*b,1);
  if (bytes.length-end !== length*(mask?1:2)) invalid();
  const body = bytes.slice(end);
  if(mask && body.some(n=>n>1)) invalid();
  return {data:mask?body:new Uint16Array(body.buffer), height:shape[0], width:shape[1]};
}

const sub = Math.fround;
function nd(a,b) { return sub((a-b)/(a+b)); }
function limits(a,b,valid) {
  const ranges=[];
  for(const band of [3,2,1]) {
    const hist = new Uint32Array(65536);
    let n=0;
    for(let i=0;i<valid.length;i++) if(valid[i]) {hist[a[i*12+band]]++; hist[b[i*12+band]]++; n+=2;}
    let c=0, low=-1, high=65535;
    for(let v=0;v<hist.length;v++){c+=hist[v]; if(low<0 && c>=n*.02)low=v; if(c>=n*.98){high=v;break;}}
    ranges.push([low,Math.max(1,high-low)]);
  }
  return ranges;
}
function compactScene(buffer) {
  const raw=fflate.gunzipSync(new Uint8Array(buffer));
  const view=new DataView(raw.buffer,raw.byteOffset,raw.byteLength);
  const width=view.getUint16(0,true), height=view.getUint16(2,true), n=width*height;
  if(!n || n>pixelsLimit || raw.length!==4+24*n+Math.ceil(n/8)) throw new Error("Повреждён файл участка.");
  const bands=[1,2,3,7,10,11];
  const frames=[0,1].map(t=>{
    const data=new Uint16Array(n*12);
    for(let b=0;b<bands.length;b++){
      const offset=4+(t*6+b)*n;
      for(let i=0;i<n;i++) data[i*12+bands[b]]=raw[offset+i] | (raw[offset+12*n+i]<<8);
    }
    return {data,width,height};
  });
  const mask=new Uint8Array(n), first=4+24*n;
  for(let i=0;i<n;i++)mask[i]=(raw[first+(i>>3)]>>(7-(i&7)))&1;
  return [...frames,{data:mask,width,height}];
}
function npzScene(buffer) {
    const files = fflate.unzipSync(new Uint8Array(buffer), {filter: ({name,originalSize}) => {
      if (!["pre_fire.npy","post_fire.npy","mask.npy"].includes(name)) return false;
      if(originalSize > (name==="mask.npy"?1:24)*pixelsLimit+65536) throw new Error("Слишком большой массив. Максимум 512 × 512 пикселей.");
      return true;
    }});
    const pre = readNpy(files["pre_fire.npy"]), post = readNpy(files["post_fire.npy"]);
    const m = files["mask.npy"] ? readNpy(files["mask.npy"],true) : null;
    return [pre,post,m];
}
self.onmessage = async ({data:{buffer,compact}}) => {
  try {
    const [pre,post,m] = compact ? compactScene(buffer) : npzScene(buffer);
    if ([post,m].filter(Boolean).some(x=>x.height!==pre.height || x.width!==pre.width)) throw new Error("Размеры снимков и маски должны совпадать.");
    const a=pre.data,b=post.data,n=pre.height*pre.width;
    const valid=new Uint8Array(n), p=new Float64Array(n), d=new Float32Array(n);
    const before=new Uint8ClampedArray(n*4),after=new Uint8ClampedArray(n*4);
    const ft=new Float32Array(10);
    for(let i=0;i<n;i++) {
      const o=i*12;
      valid[i]=[3,7,10,11].every(k=>a[o+k]>0 && b[o+k]>0);
    }
    if(!valid.some(Boolean)) throw new Error("Нет совместно пригодных пикселей на двух датах.");
    const bounds=limits(a,b,valid);
    self.postMessage({progress:"Подключаем модель…"});
    const models=await forest();
    for(let i=0;i<n;i++) {
      if(i%32768===0) self.postMessage({progress:"Расчёт модели · "+Math.round(i/n*100)+"%"});
      const o=i*12;
      before[i*4+3]=after[i*4+3]=255;
      if(!valid[i]) continue;
      for(let j=0;j<3;j++) {
        const [low,span]=bounds[j];
        before[i*4+j]=(a[o+3-j]-low)*255/span;
        after[i*4+j]=(b[o+3-j]-low)*255/span;
      }
      ft[0]=nd(a[o+7],a[o+11]); ft[1]=nd(b[o+7],b[o+11]); ft[2]=ft[0]-ft[1];
      ft[3]=nd(a[o+7],a[o+3]); ft[4]=nd(b[o+7],b[o+3]); ft[5]=ft[3]-ft[4];
      ft[6]=a[o+10]; ft[7]=b[o+10]; ft[8]=a[o+11]; ft[9]=b[o+11]; d[i]=ft[2];
      let total=0;
      for(const tree of models) {
        let k=0;
        while(tree.left[k]!==-1) k=ft[tree.feature[k]]<=tree.threshold[k]?tree.left[k]:tree.right[k];
        total+=tree.p[k];
      }
      p[i]=total/models.length;
    }
    const result={width:pre.width,height:pre.height,valid,p,d,before,after,truth:m?.data};
    self.postMessage({result},Object.values(result).filter(ArrayBuffer.isView).map(x=>x.buffer));
  } catch(e) { self.postMessage({error:e.message || "Не удалось прочитать данные."}); }
};

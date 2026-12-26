// Runs the models off the main thread: YuNet finds faces, MobileGaze reads the direction of the eyes,
// Gaze-LLE judges whether something along that direction is being looked at, or whether it goes on into the distance.
const mode = new URL(self.location.href).searchParams.get('m') === 'gpu' ? 'gpu' : 'cpu';
const SIZE = {'cpu.wasm':14848852,'gpu.wasm':28747738,'gaze.json':6632823,'target.json':17826027,'face.json':310235};
const DET = 640, GAZE = 448, SCENE = 416, MAX_FACES = 8;
const MEAN = [0.485,0.456,0.406], STD = [0.229,0.224,0.225];
let face, gaze, target, busy = Promise.resolve();
const names = [mode + '.wasm', 'gaze.json', 'face.json', 'target.json'];
const total = names.reduce((a,n)=>a+SIZE[n],0); let got = 0;

const SPLIT = {'gpu.wasm':['gpu.wasm.1','gpu.wasm.2']};     // stored in two parts, because GitHub's upload page takes at most 25 MB a file
async function load(name){
  if(SPLIT[name]){ const p = await Promise.all(SPLIT[name].map(load)), u = new Uint8Array(p.reduce((n,x)=>n+x.length,0)); let o = 0; for(const x of p){ u.set(x,o); o += x.length; } return u; }
  const r = await fetch(new URL(name, self.location.href));
  if(!r.ok) throw Error(name + ': ' + r.status);
  const rd = r.body.getReader(), parts = []; let n = 0;
  for(;;){ const {done,value} = await rd.read(); if(done) break;
    parts.push(value); n += value.length; got += value.length;
    postMessage({type:'progress', got:Math.min(got,total), total}); }
  const out = new Uint8Array(n); let o = 0;
  for(const p of parts){ out.set(p,o); o += p.length; }
  return out;
}
function model(bytes){                    // the ONNX file, stored as base64 inside JSON
  const s = atob(JSON.parse(new TextDecoder().decode(bytes)).data), u = new Uint8Array(s.length);
  for(let i=0;i<s.length;i++) u[i] = s.charCodeAt(i);
  return u;
}
const ready = (async()=>{
  importScripts('ort-' + mode + '.js');
  const [wasm, g, f, t] = await Promise.all(names.map(load));
  ort.env.wasm.wasmBinary = wasm.buffer;
  ort.env.wasm.wasmPaths = {mjs:new URL(mode + '-loader.js', self.location.href).href};
  if(!self.crossOriginIsolated) ort.env.wasm.numThreads = 1;
  face = await ort.InferenceSession.create(model(f), {executionProviders:['wasm']});
  gaze = await ort.InferenceSession.create(model(g), {executionProviders:[mode === 'gpu' ? 'webgpu' : 'wasm']});
  target = await ort.InferenceSession.create(model(t), {executionProviders:[mode === 'gpu' ? 'webgpu' : 'wasm']});
  await gaze.run({input:new ort.Tensor('float32', new Float32Array(3*GAZE*GAZE), [1,3,GAZE,GAZE])});
  postMessage({type:'ready', mode});
})().catch(e=>postMessage({type:'fail', mode, message:String(e && e.message || e)}));

const dc = new OffscreenCanvas(DET,DET).getContext('2d',{willReadFrequently:true});
const gc = new OffscreenCanvas(GAZE,GAZE).getContext('2d',{willReadFrequently:true});
gc.imageSmoothingQuality = 'high';

async function findFaces(bmp){
  const k = Math.min(DET/bmp.width, DET/bmp.height);
  dc.fillStyle = '#000'; dc.fillRect(0,0,DET,DET);
  dc.drawImage(bmp,0,0,bmp.width*k,bmp.height*k);
  const px = dc.getImageData(0,0,DET,DET).data, n = DET*DET, t = new Float32Array(3*n);
  for(let i=0;i<n;i++){ t[i]=px[i*4+2]; t[n+i]=px[i*4+1]; t[2*n+i]=px[i*4]; }   // BGR, 0-255
  const o = await face.run({input:new ort.Tensor('float32',t,[1,3,DET,DET])}), c = [];
  for(const s of [8,16,32]){
    const w = DET/s, cls = o['cls_'+s].data, obj = o['obj_'+s].data, b = o['bbox_'+s].data, p = o['kps_'+s].data;
    for(let i=0;i<w*w;i++){
      const score = Math.sqrt(Math.min(1,Math.max(0,cls[i]))*Math.min(1,Math.max(0,obj[i])));
      if(score < .5) continue;
      const x = i%w, y = (i/w)|0, bw = Math.exp(b[i*4+2])*s, bh = Math.exp(b[i*4+3])*s;
      const kp = j => [(p[i*10+j*2]+x)*s/k, (p[i*10+j*2+1]+y)*s/k];
      const e1 = kp(0), e2 = kp(1);
      c.push({score, x:((x+b[i*4])*s-bw/2)/k, y:((y+b[i*4+1])*s-bh/2)/k, w:bw/k, h:bh/k,
              ex:(e1[0]+e2[0])/2, ey:(e1[1]+e2[1])/2, x1:e1[0], y1:e1[1], x2:e2[0], y2:e2[1]});
    }
  }
  c.sort((a,b)=>b.score-a.score);
  const keep = [];
  for(const a of c) if(!keep.some(b=>iou(a,b)>.3)) keep.push(a);
  return keep.sort((a,b)=>b.w*b.h-a.w*a.h).slice(0,MAX_FACES);
}
function iou(a,b){
  const w = Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x), h = Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y);
  return w<=0||h<=0 ? 0 : w*h/(a.w*a.h+b.w*b.h-w*h);
}
function decode(l){                       // 90 bins of 4 degrees, softmax average
  let m = -1/0, s = 0, e = 0; for(const v of l) if(v>m) m = v;
  for(let i=0;i<90;i++){ const q = Math.exp(l[i]-m); s += q; e += q*i; }
  const mean = e/s; let v2 = 0; for(let i=0;i<90;i++) v2 += Math.exp(l[i]-m)/s*(i-mean)**2;
  return [(mean*4-180)*Math.PI/180, Math.sqrt(v2)*4];           // angle, and how spread out the answer is in degrees
}
// Colour signature of head and of clothes, used to recognise the same person again
const lc = new OffscreenCanvas(24,32).getContext('2d',{willReadFrequently:true});
function look(bmp,f){
  lc.fillStyle = '#000'; lc.fillRect(0,0,24,32);
  lc.drawImage(bmp, f.x-f.w*.25, f.y-f.h*.3, f.w*1.5, f.h*2.6, 0,0,24,32);
  const d = lc.getImageData(0,0,24,32).data, h = new Array(54).fill(0), b = v => Math.min(2,v/86|0);
  for(let i=0;i<768;i++) h[(i<384?0:27)+b(d[i*4])*9+b(d[i*4+1])*3+b(d[i*4+2])] += 1/768;
  return h;
}
// Where in the picture each person looks: a heat map per head, plus the chance that the spot is in the picture at all
const sc = new OffscreenCanvas(SCENE,SCENE).getContext('2d',{willReadFrequently:true});
async function readTargets(bmp,faces){
  sc.drawImage(bmp,0,0,SCENE,SCENE);
  const px = sc.getImageData(0,0,SCENE,SCENE).data, n = SCENE*SCENE, t = new Float32Array(3*n), box = [], W = bmp.width, H = bmp.height;
  for(let i=0;i<n;i++){ t[i]=px[i*4+2]; t[n+i]=px[i*4+1]; t[2*n+i]=px[i*4]; }   // BGR, 0-255
  for(const f of faces) box.push(Math.max(0,(f.x-f.w*.22)/W), Math.max(0,(f.y-f.h*.3)/H), Math.min(1,(f.x+f.w*1.22)/W), Math.min(1,(f.y+f.h*1.08)/H));
  const [img,heads] = target.inputNames, o = await target.run({[img]:new ort.Tensor('float32',t,[1,3,SCENE,SCENE]), [heads]:new ort.Tensor('float32',Float32Array.from(box),[1,faces.length,4])});
  const h = o[target.outputNames.find(n=>o[n].dims.length===3)], inn = o[target.outputNames.find(n=>o[n].dims.length!==3)].data, gh = h.dims[1], gw = h.dims[2];
  faces.forEach((f,k)=>{                    // search the heat map only in a cone around the direction of the eyes
    const m = h.data.subarray(k*gh*gw,(k+1)*gh*gw), a = Math.atan2(-Math.sin(f.pitch), -Math.sin(f.yaw)*Math.cos(f.pitch));
    let best=0, bx=f.ex, by=f.ey, top=0, gx=f.ex, gy=f.ey;
    for(let y=0;y<gh;y++) for(let x=0;x<gw;x++){
      const v = m[y*gw+x]; if(v<=best) continue;
      const dx=(x+.5)/gw*W-f.ex, dy=(y+.5)/gh*H-f.ey; if(Math.hypot(dx,dy)<f.w*.75) continue;
      if(v>top){ top=v; gx=f.ex+dx; gy=f.ey+dy; }
      let d = Math.abs(Math.atan2(dy,dx)-a); if(d>Math.PI) d = 2*Math.PI-d;
      const s = v*Math.exp(-((d/.35)**2)); if(s>best){ best=s; bx=f.ex+dx; by=f.ey+dy; }
    }
    f.gx = gx; f.gy = gy; f.scene = inn[k]*Math.min(1,top/.6);    // the likeliest spot in the whole picture, for when the eyes cannot be read
    f.tx = bx; f.ty = by; f.io = inn[k]*Math.min(1,best/.3);     // 1: surely stops there, 0: into the distance
  });
}
async function readGaze(bmp,f){
  const x = Math.max(0,f.x), y = Math.max(0,f.y), w = Math.min(bmp.width,f.x+f.w)-x, h = Math.min(bmp.height,f.y+f.h)-y;
  if(w<8||h<8) return null;
  gc.drawImage(bmp,x,y,w,h,0,0,GAZE,GAZE);
  const px = gc.getImageData(0,0,GAZE,GAZE).data, n = GAZE*GAZE, t = new Float32Array(3*n);
  for(let i=0;i<n;i++) for(let c=0;c<3;c++) t[c*n+i] = (px[i*4+c]/255-MEAN[c])/STD[c];
  const o = await gaze.run({input:new ort.Tensor('float32',t,[1,3,GAZE,GAZE])});
  const [yaw,a] = decode(o.yaw.data), [pitch,b] = decode(o.pitch.data);
  return {yaw, pitch, sure:Math.max(0,Math.min(1,(118-Math.max(a,b))/40))};   // clear eyes score near 1; hidden under a cap near 0
}
onmessage = ({data}) => busy = busy.then(async()=>{
  await ready; const t0 = performance.now(), bmp = data.bmp, faces = [];
  try{
    faces.push(...(await findFaces(bmp)).filter(f=>f.x+f.w>8&&f.y+f.h>8));
    for(const f of faces){ f.look = look(bmp,f); Object.assign(f, await readGaze(bmp,f)); }
    if(faces.length && data.scene) await readTargets(bmp,faces);
    postMessage({type:'result', id:data.id, faces, ms:performance.now()-t0});
  }catch(e){ postMessage({type:'fail', mode, message:String(e && e.message || e)}); }
  finally{ bmp.close(); }
});

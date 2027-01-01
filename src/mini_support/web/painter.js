import {patch,brush,runs} from './geometry.js';
import {View} from './viewport.js';

const $=id=>document.getElementById(id);
const canvas=$('viewport'), stage=$('stage'), badge=$('notice');
const fmt=n=>n.toLocaleString('zh-CN');
const controls=['loadMask','save','apply','generate'];
let view, model, bits, mode='patch', role=1, busy=false, drag=null;
let counts=[0,0,0], areas=[0,0,0], history=[], redo=[], weight=0;
let folderState={folder:'',files:[],index:-1};
const historyLimit=64*1024*1024;

const STR={
  zh:{
    title:'3D 选面 · mini-support',h1:'3D 选面',local:'本地运行',openStudio:'打开工作台 ↗',
    loadPath:'加载路径',openStl:'打开 STL',openFolder:'打开文件夹',phPath:'粘贴本机 .stl 文件或模型文件夹路径',
    emptyTitle:'拖入 STL 开始选面',emptySub:'也可以粘贴本地 STL 或文件夹路径，逐个选面并批量打支撑',
    chooseStl:'选择 STL 文件',emptyHint:'二进制 / ASCII · 最大 150 MB · 选面文件自动保存到模型旁 (.face_mask.json)',
    noModel:'尚未加载模型',secTool:'选面工具',mPatch:'智能选面',mBrush:'画笔',mOrbit:'旋转',
    lblAngle:'折痕夹角',lblRadius:'笔刷半径',lblVisible:'仅涂可见正向面',
    rotateTip:'左键拖动旋转模型，观察视角不会改变打印朝向。',
    secRegion:'标记区域',secRegionSub:'面数 / 面积占比',rSac:'牺牲面',rSacSub:'允许重撑',
    rProt:'保护面',rProtSub:'限制粗尖',rErase:'橡皮擦',lblStrength:'牺牲面强度',
    btnSaveBeside:'存到模型旁',btnSaveNext:'保存并下一个 ▶',btnLoadMask:'导入选面',btnApply:'同步工作台',
    secPrint:'打印设置',secPrintSub:'独立于观察视角',lblPose:'模型朝向',optAuto:'自动选姿',optManual:'手动角度',
    lblTier:'支撑档位',lblLift:'抬升 (mm)',moreOpts:'更多生成与批量选项',lblEpic:'Epic 尺度',
    optEpicAuto:'自动识别',optOn:'开启',optOff:'关闭',lblSparse:'稀疏支撑',lblExport:'同时导出带支撑 STL',
    lblOnlyMasked:'批量时仅处理已选面模型',lblAllowDiag:'批量允许诊断导出(含未锚定)',
    noticeInit:'请先加载 STL 模型或文件夹',btnGen:'仅给当前模型生成支撑',btnBatch:'批量处理当前文件夹',
    helpHtml:'<kbd>左键</kbd> 选面 <kbd>右键</kbd> 旋转 <kbd>Shift + 左键</kbd> 平移 <kbd>滚轮</kbd> 缩放',
    langBtn:'EN',
  },
  en:{
    title:'3D Face Painter · mini-support',h1:'3D Face Painter',local:'Offline Local',openStudio:'Open Studio ↗',
    loadPath:'Load Path',openStl:'Open STL',openFolder:'Open Folder',phPath:'Paste local .stl file or folder path',
    emptyTitle:'Drop STL to Paint Faces',emptySub:'Or paste a local STL / folder path to paint sidecars and batch-support',
    chooseStl:'Choose STL File',emptyHint:'Binary / ASCII · up to 150 MB · Saves <model>.face_mask.json beside STL',
    noModel:'No model loaded',secTool:'Selection Tool',mPatch:'Smart Patch',mBrush:'Brush',mOrbit:'Orbit',
    lblAngle:'Crease Angle',lblRadius:'Brush Radius',lblVisible:'Visible front faces only',
    rotateTip:'Drag with left button to orbit; camera view does not change print orientation.',
    secRegion:'Face Zones',secRegionSub:'Faces / Area %',rSac:'Sacrificial',rSacSub:'Heavy anchors',
    rProt:'Protected',rProtSub:'Fine tips only',rErase:'Eraser',lblStrength:'Sacrificial Strength',
    btnSaveBeside:'Save Beside STL',btnSaveNext:'Save & Next ▶',btnLoadMask:'Import Mask',btnApply:'Sync Studio',
    secPrint:'Print Settings',secPrintSub:'Independent of view',lblPose:'Orientation',optAuto:'Auto Orient',optManual:'Manual Angles',
    lblTier:'Support Tier',lblLift:'Z Lift (mm)',moreOpts:'More & Batch Options',lblEpic:'Epic Scale',
    optEpicAuto:'Auto Detect',optOn:'On',optOff:'Off',lblSparse:'Sparse Supports',lblExport:'Also export supported STL',
    lblOnlyMasked:'Batch: only models with saved mask',lblAllowDiag:'Batch: allow diagnostic export',
    noticeInit:'Load an STL file or folder to begin',btnGen:'Generate for Current Model',btnBatch:'Batch Process Folder',
    helpHtml:'<kbd>LMB</kbd> Paint <kbd>RMB</kbd> Orbit <kbd>Shift+LMB</kbd> Pan <kbd>Wheel</kbd> Zoom',
    langBtn:'中文',
  }
};
let lang=localStorage.getItem('mini_support_lang')||'zh';
const tr=(zh,en)=>lang==='en'?en:zh;
function applyI18n() {
  const d=STR[lang]||STR.zh;
  document.documentElement.lang=lang==='en'?'en':'zh-CN';
  document.title=d.title;
  $('langBtn').textContent=d.langBtn;
  $('path').placeholder=d.phPath;
  $('helpBar').innerHTML=d.helpHtml;
  document.querySelectorAll('[data-i18n]').forEach(el=>{
    const k=el.dataset.i18n;
    if(d[k]!==undefined) el.textContent=d[k];
  });
  renderFolderBar();
}
function toggleLang() {
  lang=lang==='zh'?'en':'zh';
  localStorage.setItem('mini_support_lang',lang);
  applyI18n();
}

function tell(s,error=false) {
  badge.textContent=s;
  badge.classList.toggle('error',error);
}
function refresh() {
  for (const id of controls) $(id).disabled=!model || busy;
  $('saveNext').disabled=!model || busy || folderState.files.length<2;
  $('batchRun').disabled=busy || (!folderState.folder && !model);
  $('prevModel').disabled=busy || folderState.index<=0;
  $('nextModel').disabled=busy || folderState.index<0 || folderState.index>=folderState.files.length-1;
  $('folderSelect').disabled=busy || !folderState.files.length;
  $('undo').disabled=busy || !history.length;
  $('redo').disabled=busy || !redo.length;
  $('clear').disabled=busy || !counts[1] && !counts[2];
  for (const [id,k] of [['red',1],['blue',2]]) {
    const pct=model?.total ? areas[k]*100/model.total : 0;
    $(id).textContent=fmt(counts[k])+' · '+(pct>0?pct.toFixed(1):0)+'%';
  }
  view?.request(true);
}
function renderFolderBar() {
  const bar=$('folderBar');
  if(!folderState.files.length) { bar.hidden=true; return; }
  bar.hidden=false;
  const sel=$('folderSelect');
  sel.replaceChildren();
  let masked=0;
  folderState.files.forEach((f,i)=>{
    if(f.sidecar_valid) masked++;
    const opt=document.createElement('option');
    opt.value=String(i);
    opt.textContent=(f.sidecar_valid?'✓ ':'○ ')+f.name+(f.sidecar_valid?` (${tr('牺牲','S')}:${f.sacrificial}/${tr('保护','P')}:${f.protected})`:'');
    if(i===folderState.index) opt.selected=true;
    sel.append(opt);
  });
  $('folderCount').textContent=`${folderState.index+1}/${folderState.files.length} · ${tr('已选','Masked')} ${masked}`;
}
async function refreshFolder(pathOrDir, currentStl) {
  try {
    const info=await api('folder/list',{path:pathOrDir});
    const cur=(currentStl||'').toLowerCase();
    const idx=info.files.findIndex(f=>f.path.toLowerCase()===cur);
    folderState={folder:info.folder,files:info.files,index:idx>=0?idx:(info.files.length?0:-1)};
    renderFolderBar();
  } catch {
    folderState={folder:'',files:[],index:-1};
    renderFolderBar();
  }
}
async function task(label,fn) {
  if(busy || !view) return;
  busy=true;
  $('busy').hidden=false;
  $('busy').querySelector('b').textContent=label;
  document.querySelectorAll('aside input,aside select,aside button,#open input,#open button').forEach(el=>el.disabled=true);
  refresh();
  try { await fn(); }
  catch (e) { tell(e.message,true); }
  finally {
    busy=false;
    $('busy').hidden=true;
    document.querySelectorAll('aside input,aside select,aside button,#open input,#open button').forEach(el=>el.disabled=false);
    refresh();
  }
}
async function request(url,body,headers={'Content-Type':'application/json'}) {
  const resp=await fetch(url,{method:'POST',headers,body:body instanceof File?body:JSON.stringify(body)});
  if(!resp.ok) throw Error((await resp.json()).error || '请求失败');
  return resp;
}
async function api(url,data) {return (await request('/api/'+url,data)).json();}

function build(buffer) {
  return new Promise((resolve,reject)=>{
    const w=new Worker('/face-painter/mesh-worker.js',{type:'module'});
    w.onmessage=e=>{w.terminate();e.data.error ? reject(Error(e.data.error)) : resolve(e.data);};
    w.onerror=e=>{w.terminate();reject(Error(e.message || '无法构建空间索引'));};
    w.postMessage(buffer,[buffer]);
  });
}
function load(file, explicitPath=null) {
  task(tr('读取原始 STL…','Loading raw STL…'),async()=>{
    let path=(explicitPath ?? $('path').value).trim().replace(/^"|"$/g,'');
    if(!file && path && !/\.stl$/i.test(path)) {
      const info=await api('folder/list',{path});
      if(!info.files.length) throw Error(tr('该文件夹中没有 .stl 文件','No .stl files found in folder'));
      folderState={folder:info.folder,files:info.files,index:0};
      path=info.files[0].path;
      $('path').value=path;
    }
    if (file && (!/\.stl$/i.test(file.name) || file.size>150*1024**2)) throw Error(tr('仅支持 150 MB 以内的 .stl 文件','Only .stl files up to 150 MB are supported'));
    const response=file ? await request('/api/mesh',file,{'Content-Type':'application/octet-stream','X-STL-Name':encodeURIComponent(file.name)})
                        : await request('/api/mesh',{stl_path:path});
    const read=name=>response.headers.get('X-'+name);
    const bbox=JSON.parse(read('BBox')), hash=read('STL-SHA256'), count=Number(read('Face-Count'));
    const source=decodeURIComponent(read('STL-Path'));
    const uploaded=read('STL-Uploaded')==='1';
    const buffer=await response.arrayBuffer();
    if(!hash || !count || buffer.byteLength!==count*36) throw Error(tr('三角面流与文件头不一致','Triangle buffer does not match headers'));
    $('busy').querySelector('b').textContent=tr('构建邻接图与拾取索引…','Building adjacency & BVH…');
    const m=await build(buffer);
    model={path:source,hash,count,total:m.total,uploaded};
    bits=view.load(m,bbox);
    history=[];redo=[];weight=0;counts=[0,0,0];areas=[0,0,0];
    $('strength').value='medium';
    $('snap').value='iso';
    $('path').value=source;
    $('empty').hidden=true;
    $('result').hidden=true;
    $('model').textContent=source.split(/[\\/]/).pop();
    $('model').title=source;
    $('meshStats').textContent=fmt(count)+(lang==='en'?' tris · ':' 面  ·  ')+bbox[1].map((t,i)=>(t-bbox[0][i]).toFixed(2)).join(' × ')+' mm';
    tell(uploaded
      ? tr('拖入为临时副本：建议用「打开 STL / 打开文件夹」以直接存到原模型旁','Dropped copy loaded: use Open STL / Open Folder to save directly beside original STL')
      : tr('模型已加载，左键点选或切换画笔','Model loaded. Left-click to select or switch to Brush'));
    canvas.style.cursor=mode==='orbit'?'grab':'crosshair';
    if(!uploaded) await refreshFolder(source, source);
    else { folderState={folder:'',files:[],index:-1}; renderFolderBar(); }
    const bound=await api('face-mask/status',{stl_path:source,include_mask:true});
    if(bound.bound) {
      restore(bound.face_mask,false);
      tell(bound.source==='sidecar'
        ? tr('已自动加载模型旁的 .face_mask.json 选面文件','Auto-loaded sidecar .face_mask.json beside STL')
        : tr('已恢复工作台绑定的选面','Restored bound face mask from studio'));
    } else if(bound.sidecar_stale) {
      tell(tr('模型旁的 .face_mask.json 与当前 STL 哈希不匹配，请重新选面保存','Sidecar .face_mask.json does not match STL hash; re-save'),true);
    }
  });
}
function setFace(f,next) {
  const old=bits[f], area=view.mesh.areas[f];
  if(old===next) return;
  if(old) {counts[old]--;areas[old]-=area;if(!counts[old]) areas[old]=0;}
  if(next) {counts[next]++;areas[next]+=area;}
  bits[f]=next;
}
function commit(entries) {
  if (!entries.size) return;
  const ids=Uint32Array.from(entries.keys()), before=Uint8Array.from(entries.values()), after=new Uint8Array(ids.length);
  for(let i=0;i<ids.length;i++) after[i]=bits[ids[i]];
  const change={ids,before,after,size:ids.length*6};
  history.push(change);weight+=change.size;
  while (weight>historyLimit || history.length>100) weight-=history.shift().size;
  redo=[];
  modified();
}
function modified() {
  $('result').hidden=true;
  tell('选面已修改，应用后同步至工作台');
  refresh();
}
function reverse(forward=false) {
  if (busy || drag) return;
  const op=(forward?redo:history).pop();
  if(!op) return;
  (forward?history:redo).push(op);
  weight+=forward?op.size:-op.size;
  const value=forward?op.after:op.before;
  op.ids.forEach((f,i)=>setFace(f,value[i]));
  modified();
}
function replaceAll(next,undoable=true) {
  const changes=new Map();
  for(let f=0;f<bits.length;f++) if(next[f]!==bits[f]) {
    if(undoable) changes.set(f,bits[f]);
    setFace(f,next[f]);
  }
  commit(changes);
}
function restore(mask,undoable=true) {
  if(mask.stl_sha256!==model.hash || mask.face_count!==bits.length) throw Error('STL 已变更，请重新加载模型');
  const next=new Uint8Array(bits.length);
  for (const [k,ranges] of [[1,mask.sacrificial_rle],[2,mask.protected_rle]])
    for (const [start,len] of ranges) next.fill(k,start,start+len);
  replaceAll(next,undoable);
  $('strength').value=mask.sacrificial_strength;
}
function payload() {
  const strength=$('strength').value;
  return {stl_path:model.path,face_mask:{schema_version:1,stl_sha256:model.hash,face_count:bits.length,
    sacrificial_rle:runs(bits,1),protected_rle:runs(bits,2),sacrificial_strength:strength}};
}
function sync() {
  const cfg=JSON.parse(localStorage.getItem('mini_support_cfg')||'{}');
  cfg.stlPath=model.path;
  delete cfg.apiKey;
  localStorage.setItem('mini_support_cfg',JSON.stringify(cfg));
  localStorage.setItem('mini_support_binding',JSON.stringify({path:model.path,time:Date.now()}));
}
function showFile(path,label) {
  if(!path) return;
  const b=document.createElement('button');
  b.textContent=label+' ↗  '+path.split(/[\\/]/).pop();
  b.title=path;
  b.onclick=()=>api('reveal',{path}).catch(e=>tell(e.message,true));
  $('result').append(b);
  $('result').hidden=false;
}
function bind(save, advance=false) {
  task(tr('保存选面…','Saving mask…'),async()=>{
    const body=payload();
    if(save && model.uploaded) {
      $('busy').querySelector('b').textContent=tr('请选择原模型所在文件夹…','Choose the original STL folder…');
      const pick=await api('browse',{kind:'folder',initial_dir:folderState.folder||''});
      if(pick.cancelled || !pick.path) { tell(tr('已取消保存','Save cancelled')); return; }
      const stem=model.path.split(/[\\/]/).pop().replace(/\.stl$/i,'');
      const sep=pick.path.includes('\\')?'\\':'/';
      body.face_mask_path=pick.path.replace(/[\\/]+$/,'')+sep+stem+'.face_mask.json';
    }
    const r=await api('face-mask/'+(save?'save':'apply'),body);
    sync();
    if(folderState.folder) await refreshFolder(folderState.folder, model.path);
    $('result').replaceChildren();
    $('result').hidden=true;
    showFile(r.face_mask_path,tr('定位选面','Reveal Mask'));
    tell(save
      ? tr('已保存到：','Saved to: ')+r.face_mask_path
      : tr('已同步到工作台，快捷生成和 AI 对话均可使用','Synced to studio for quick generation & AI chat'));
    if(save && !advance) $('result').scrollIntoView({block:'nearest'});
    if(advance && folderState.index>=0 && folderState.index+1<folderState.files.length) {
      const nextPath=folderState.files[folderState.index+1].path;
      setTimeout(()=>load(null, nextPath), 30);
    }
  });
}
async function nativeBrowse(kind) {
  if(busy) return;
  try {
    const r=await api('browse',{kind,initial_dir:folderState.folder || model?.path || $('path').value});
    if(r.cancelled || !r.path) return;
    $('path').value=r.path;
    load(null, r.path);
  } catch(e) {
    if(kind==='stl') $('file').click();
    else tell(e.message,true);
  }
}
async function runBatch() {
  const target=folderState.folder || model?.path;
  if(!target) return;
  const panel=$('result');
  const btn=$('batchRun');
  btn.disabled=true;
  try {
    const body={
      folder_path:target,
      only_masked:$('onlyMasked').checked,
      allow_unanchored_islands:$('allowDiag').checked,
      tier:$('tier').value,
      z_lift_mm:number('lift'),
      sparse:$('sparse').checked,
      export_stl:$('export').checked,
    };
    if($('epic').value!=='auto') body.epic_scale=$('epic').value==='on';
    if($('pose').value==='manual') Object.assign(body,{rx_deg:number('rx'),ry_deg:number('ry')});
    const start=await api('batch/start',body);
    panel.hidden=false;
    tell(tr(`批量任务已启动（共 ${start.total} 个模型）…`,`Batch started (${start.total} models)…`));
    const poll=async()=>{
      const st=await (await fetch('/api/batch/status?job_id='+encodeURIComponent(start.job_id))).json();
      const head=tr(
        `批量进度 ${st.done}/${st.total} (${st.status})${st.current?' · 正在处理 '+st.current:''}\n用选面 ${st.masked_count} · 导出 ${st.exported_count} · 拦截 ${st.blocked_count}`,
        `Batch ${st.done}/${st.total} (${st.status})${st.current?' · '+st.current:''}\nMasked ${st.masked_count} · Exported ${st.exported_count} · Blocked ${st.blocked_count}`
      );
      const rows=(st.items||[]).map(it=>`• ${it.name}${it.mask_used?' [mask]':''}: ${it.error?'ERR '+it.error:(it.exported?it.audit_status:'BLOCKED')} (${it.total_supports||0}/${it.total_braces||0})`);
      panel.textContent=[head,...rows].join('\n');
      if(st.status==='done' || st.status==='error') {
        btn.disabled=false;
        tell(st.status==='done'
          ? tr(`批量完成：导出 ${st.exported_count}/${st.total}，已自动应用 ${st.masked_count} 个选面文件`,`Batch done: exported ${st.exported_count}/${st.total} (${st.masked_count} masked)`)
          : (st.error || tr('批量任务出错','Batch failed')), st.status==='error');
        showFile(st.out_dir, tr('打开输出文件夹','Open Output Folder'));
        panel.scrollIntoView({block:'nearest'});
      } else {
        setTimeout(poll, 1200);
      }
    };
    setTimeout(poll, 500);
  } catch(e) {
    btn.disabled=false;
    tell(e.message,true);
  }
}
function number(id) {
  const input=$(id);
  if(!input.value || !input.checkValidity() || !Number.isFinite(input.valueAsNumber)) throw Error('请检查角度与抬升高度');
  return input.valueAsNumber;
}
function generate() {
  task('计算支撑并执行工程审计…',async()=>{
    const body={...payload(),action:'generate',tier:$('tier').value,z_lift_mm:number('lift'),
      sparse:$('sparse').checked,export_stl:$('export').checked};
    if($('epic').value!=='auto') body.epic_scale=$('epic').value==='on';
    if($('pose').value==='manual') Object.assign(body,{rx_deg:number('rx'),ry_deg:number('ry')});
    const {result:r}=await api('direct',body);
    sync();
    const m=r.metrics, a=m.engineering_audit, o=r.rotation_deg;
    tell(!r.exported?'审计拦截导出，请查看报告':r.audit_status==='REVIEW'?'已生成，请在切片前复核':'生成完成',!r.exported);
    const panel=$('result');
    panel.hidden=false;
    panel.textContent='v'+r.generator_version+' · '+r.audit_status+' · '+r.total_wall_sec+' s\n'+
      'Rx '+o.rx.toFixed(1)+'°  Ry '+o.ry.toFixed(1)+'°  ·  支撑 '+m.total_supports+'  ·  桁架 '+m.total_truss_braces+
      '\n未锚定孤岛 '+m.island_audit.unanchored_count+'  ·  接触面积 '+m.total_contact_area_mm2+' mm²'+
      (a.errors.length?'\n'+a.errors.join(' / '):'');
    showFile(r.output_chitubox,'定位工程');
    showFile(r.output_stl,'定位 STL');
    showFile(r.report_json,'定位报告');
    panel.scrollIntoView({block:'nearest'});
  });
}

function stamp(x,y) {
  const {hit,dir}=view.hit(x,y);
  if (!hit) return;
  const faces=mode==='patch' ? patch(view.mesh,hit.face,Number($('angle').value))
    : brush(view.mesh,hit,dir,Number($('radius').value),$('visible').checked);
  for (const f of faces) if (bits[f]!==role) {
    if(!drag.changes.has(f)) drag.changes.set(f,bits[f]);
    setFace(f,role);
  }
  refresh();
}
function cursor(e) {
  const circle=$('footprint'),rect=stage.getBoundingClientRect();
  circle.hidden=!model || mode!=='brush' || (drag && drag.kind!=='paint');
  if(!circle.hidden) {
    circle.style.left=(e.clientX-rect.left)+'px';circle.style.top=(e.clientY-rect.top)+'px';
    circle.style.width=circle.style.height=2*view.pixels*Number($('radius').value)+'px';
    circle.style.borderColor=['white','var(--orange)','var(--blue)'][role];
  }
}
function finish(e) {
  if(!drag || drag.id!==e.pointerId) return;
  const entries=drag.changes;
  drag=null;
  commit(entries);
  canvas.style.cursor=mode==='orbit'?'grab':'crosshair';
}
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{
  if (!model || busy || drag) return;
  canvas.setPointerCapture(e.pointerId);
  const kind=e.shiftKey || e.button===1 ? 'pan' : mode==='orbit' || e.button===2 ? 'orbit' : 'paint';
  drag={kind,id:e.pointerId,x:e.clientX,y:e.clientY,changes:new Map()};
  if (kind==='paint') stamp(drag.x,drag.y);
  else canvas.style.cursor=kind==='pan'?'move':'grabbing';
  cursor(e);
};
canvas.onpointermove=e=>{
  cursor(e);
  if(!drag || e.pointerId!==drag.id) return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(drag.kind==='orbit') {
    view.az-=dx*.009;
    view.el=Math.max(-Math.PI/2,Math.min(Math.PI/2,view.el+dy*.009));
    $('snap').value='free';
    view.request();
  } else if(drag.kind==='pan') {
    view.dx+=dx;view.dy+=dy;view.request();
  } else if(mode==='brush') {
    const spacing=Math.max(2,Number($('radius').value)*view.pixels*.55);
    const n=Math.min(24,Math.ceil(Math.hypot(dx,dy)/spacing));
    for(let i=1;i<=n;i++) stamp(drag.x+dx*i/n,drag.y+dy*i/n);
  }
  drag.x=e.clientX;drag.y=e.clientY;
};
canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=finish;
canvas.onpointerleave=()=>{$('footprint').hidden=true;};
canvas.addEventListener('wheel',e=>{
  e.preventDefault();
  if(!model || busy) return;
  view.wheel(e.clientX,e.clientY,Math.exp(-e.deltaY*.0012));cursor(e);
},{passive:false});
$('modes').onclick=e=>{
  const b=e.target.closest('button');
  if(!b || drag) return;
  mode=b.dataset.mode;
  for(const el of $('modes').children) el.setAttribute('aria-pressed',el===b);
  $('flood').hidden=mode!=='patch';$('paint').hidden=mode!=='brush';$('rotateTip').hidden=mode!=='orbit';
  canvas.style.cursor=mode==='orbit'?'grab':'crosshair';
};
$('roles').onclick=e=>{
  const b=e.target.closest('button');
  if(!b || drag) return;
  role=Number(b.dataset.role);
  for(const el of $('roles').children) el.setAttribute('aria-pressed',el===b);
  if(mode==='orbit') $('modes').firstElementChild.click();
};
$('angle').oninput=()=>{$('angleText').textContent=$('angle').value+'°';};
$('radius').oninput=()=>{$('radiusText').textContent=Number($('radius').value).toFixed(2)+' mm';};
$('pose').onchange=()=>{$('angles').hidden=$('pose').value==='auto';};
$('strength').onchange=modified;
$('undo').onclick=()=>reverse();
$('redo').onclick=()=>reverse(true);
$('clear').onclick=()=>replaceAll(new Uint8Array(bits.length));
$('wire').onclick=()=>{
  if(!view) return;
  view.wire=!view.wire;
  $('wire').setAttribute('aria-pressed',view.wire);
  view.request();
};
$('fit').onclick=()=>{$('snap').value='iso';view?.reset();};
$('snap').onchange=()=>{
  const half=Math.PI/2;
  view?.reset(...({iso:[],top:[0,half],bottom:[0,-half],front:[0,0],back:[Math.PI,0],left:[-half,0],right:[half,0]})[$('snap').value]);
};
document.addEventListener('keydown',e=>{
  if(e.target.matches('input,select') || busy) return;
  const k=e.key.toLowerCase();
  if ((e.ctrlKey||e.metaKey) && ['z','y'].includes(k)) {
    e.preventDefault();reverse(k==='y'||e.shiftKey);
  } else if(k==='f') $('fit').click();
});
$('choose').onclick=$('browse').onclick=()=>nativeBrowse('stl');
$('chooseFolder').onclick=$('browseFolder').onclick=()=>nativeBrowse('folder');
$('file').onchange=e=>{if(e.target.files[0]) load(e.target.files[0]); e.target.value='';};
$('open').onsubmit=e=>{e.preventDefault();load();};
$('loadMask').onclick=()=>$('maskFile').click();
$('maskFile').onchange=e=>{
  const file=e.target.files[0];e.target.value='';
  if(!file) return;
  task('校验面数与文件哈希…',async()=>{
    if(file.size>48*1024**2) throw Error('选面文件过大');
    const data=JSON.parse(await file.text());
    if(data.stl_sha256!==model.hash) throw Error('文件不匹配，请选择当前 STL 对应的选面文件');
    const r=await api('face-mask/load',{stl_path:model.path,face_mask:data});
    restore(r.face_mask);sync();tell('已载入选面并应用到工作台');
  });
};
$('save').onclick=()=>bind(true,false);
$('saveNext').onclick=()=>bind(true,true);
$('apply').onclick=()=>bind(false,false);
$('generate').onclick=generate;
$('batchRun').onclick=runBatch;
$('langBtn').onclick=toggleLang;
$('prevModel').onclick=()=>{
  if(folderState.index>0) load(null, folderState.files[folderState.index-1].path);
};
$('nextModel').onclick=()=>{
  if(folderState.index>=0 && folderState.index+1<folderState.files.length) load(null, folderState.files[folderState.index+1].path);
};
$('folderSelect').onchange=()=>{
  const i=Number($('folderSelect').value);
  if(Number.isInteger(i) && folderState.files[i]) load(null, folderState.files[i].path);
};
window.addEventListener('storage',e=>{
  if(e.key==='mini_support_lang') { lang=localStorage.getItem('mini_support_lang')||'zh'; applyI18n(); }
});
window.addEventListener('dragover',e=>{e.preventDefault();if(!busy) $('drop').hidden=false;});
window.addEventListener('dragleave',e=>{if(!e.relatedTarget) $('drop').hidden=true;});
window.addEventListener('drop',e=>{
  e.preventDefault();$('drop').hidden=true;
  const file=e.dataTransfer.files[0];if(file) load(file);
});
try {
  applyI18n();
  view=new View(canvas,$('axes'));
  const saved=JSON.parse(localStorage.getItem('mini_support_cfg')||'{}');
  if(saved.stlPath) {$('path').value=saved.stlPath;load();}
} catch(e) {tell(e.message,true);}

'use strict';
(() => {
const $=id=>document.getElementById(id), on=(id,evt,cb,options)=>$(id).addEventListener(evt,cb,options);
const click=(id,fn)=>on(id,'click',fn), show=(id,yes=true)=>$(id).hidden=!yes;
const set=(id,val)=>$(id).textContent=val, disable=(id,yes=true)=>$(id).disabled=!!yes;
const val=id=>Number($(id).value), clamp=Ink.clamp, deep=x=>JSON.parse(JSON.stringify(x));
const modes={barrel:'浅色圆孔笔尾',color:'彩色双点',color1:'彩色单点',direct:'可见笔尖',dual:'纹理双点',calibrated:'人工精校'};
const count=mode=>['direct','color1'].includes(mode)?1:2;
const delay=ms=>new Promise(r=>setTimeout(r,ms)), last=a=>a[a.length-1];
let v=null, source=null, epoch=-1, items=[], index=-1, draft=null, frame=0, padMode=false;
let selected=-1, reveal=false, full=false, playing=false, playRun=0, dirty=false, busy=false;
let toastTimer, view={zoom:1,cx:.5,cy:.5}, transform=null, photo=null, photoId=-1;
let pen=null,drag=null,pan=null, calibrating=false, linkMode=false, errorNotice='', rankTimer, closed=false;
let pad={strokes:[],future:[],candidates:[],confirmed:'',pick:0,filter:'normal',isPad:true};
const current=()=>padMode?pad:items[index], config=()=>draft||items[index]?.config;
const isVideo=()=>v&&!padMode, hasMedia=()=>!!(v&&v===source);
const timeString=i=>v?.times[clamp(i,0,v.frames-1)].toFixed(3);
function toast(s,error=false){
  if(closed)return;
  clearTimeout(toastTimer);set('toast',s);show('toast');$('toast').classList.toggle('error',error);
  toastTimer=setTimeout(()=>show('toast',false),error?6500:3300);
}
const fail=e=>toast(e.message||String(e),true);
function ask(title,txt,ok='继续'){
  if($('question').open)return Promise.resolve(false);
  set('qTitle',title);set('qText',txt);set('qYes',ok);
  return new Promise(resolve=>{
    const d=$('question');d.returnValue='';d.onclose=()=>resolve(d.returnValue==='yes');
    $('qYes').onclick=()=>d.close('yes');$('qNo').onclick=()=>d.close('no');d.showModal();
  });
}
async function replaceOk(){
  return !dirty||await ask('打开其他文件','当前工程有未保存的调整。继续会清除这些调整，可以先取消并保存工程。','继续打开');
}
async function api(path,data,video=false,review=null){
  const opt={cache:'no-store'};
  if(data!==undefined){
    opt.method='POST';opt.headers={'X-InkTrace':'1'};
    if(video){
      opt.headers['X-File-Name']=encodeURIComponent(data.name);opt.body=data;
      if(review?.closeup===true&&/^[a-f0-9]{24}$/.test(review.fingerprint)){
        const {closeup,frames,turn,proposals,fingerprint}=review;
        opt.headers['X-InkTrace-Review']=JSON.stringify({closeup,frames,turn,proposals,fingerprint});
      }
    }
    else{opt.headers['Content-Type']='application/json';opt.body=JSON.stringify(data)}
  }
  let res;
  try{res=await fetch(path,opt)}catch(e){if(e.name==='AbortError')throw e;throw new Error('本机服务已断开，请先保存工程，再重新打开拾笔。')}
  const out=await res.json();
  if(!res.ok)throw new Error(out.error||'请求未完成，请重试。');
  return out;
}
function progress(f,msg){
  $('progress').value=clamp(f,0,1);set('jobPct',Math.round(f*100)+'%');set('jobNote',msg||'准备中');
}
async function work(name,payload,readyJob,review=null){
  if(busy)throw new Error('请等待当前任务完成。');
  stop();busy=true;
  const titles={open:'读取视频',auto:'一键分析',locate:'寻找定位点',manual:'跟踪与分笔',demo:'准备合成示例'};
  set('jobTitle',titles[name]);progress(0,'正在准备');disable('cancelJob',name==='open');
  $('busy').showModal();
  try{
    let job=readyJob;
    if(!job){
      const res=await api(name,name==='open'?payload:{epoch,...payload},name==='open',review);
      job=res.job;
    }
    disable('cancelJob',false);
    for(;;){
      const q=await api('status');
      if(q.job!==job)throw new Error('另一个窗口已开始处理，请在同一个窗口中操作。');
      if(q.error)throw new Error(q.error);
      progress(q.progress,q.status);
      if(!q.busy)return await api('result?job='+job);
      await delay(240);
    }
  }finally{busy=false;$('busy').close()}
}
on('busy','cancel',e=>e.preventDefault());
click('cancelJob',async()=>{disable('cancelJob');set('jobNote','正在停止处理…');try{await api('cancel',{})}catch(e){fail(e)}});
function defaults(it){
  return {gain:it.gain,correct:1,level:it.config.mode==='barrel'&&it.config.profile!=='closeup'?.21:0,height:1,sigma:.5,rotation:0,mirror:false};
}
function tuneFor(it,raw={}){
  const d=defaults(it);
  for(const [k,l,h] of [['gain',0,7],['correct',0,1.5],['level',-.9,.9],['height',.4,2.1],['sigma',0,3],['rotation',-180,180]]){
    if(Number.isFinite(raw[k]))d[k]=clamp(raw[k],l,h);
  }
  d.mirror=raw.mirror===true;
  return d;
}
function hydrate(it){
  it.tune=tuneFor(it,it.tune||{});it.pick=0;it.confirmed=it.confirmed||'';
  it.his=[];it.future=[];it.candidates=it.candidates||[];
  it.filter=['normal','wide','exact'].includes(it.filter)?it.filter:'normal';
  it.xy=Ink.path(it);it.strokes=it.bounds.map(b=>Ink.slice(it.xy,...b));it.request=0;
  return it;
}
function prepare(it){
  if(!it?.isPad){
    it.xy=Ink.path(it);it.strokes=it.bounds.map(b=>Ink.slice(it.xy,...b));
  }
}
function changed(it){
  if(!it.isPad){dirty=true;poemKey='';poemRequest++;clearTimeout(poemTimer);showAssociation(null,'逐字笔迹更新中…')}
  $('manualChar').value='';
  it.confirmed='';it.pick=0;it.other=null;it.request=(it.request||0)+1;
}
async function rescore(it,refresh=true){
  if(!it||closed)return;
  const id=it.request=(it.request||0)+1;
  const raw=it.isPad?{strokes:it.strokes}:{xy:it.xy,bounds:it.bounds,sigma:it.tune.sigma};
  try{
    const res=await api('rank',{...raw,model:it.meta?.strokeModel,exact:it.filter==='exact',wide:it.filter==='wide'});
    if(id!==it.request||closed)return;
    it.candidates=res.candidates;
    if(!it.isPad)it.strokes=res.strokes;
    if(refresh)it.pick=0;
    if(refresh){if(it===current()){matches();drawTrace();drawTimeline()}if(!it.isPad)segmentRow()}
  }catch(e){if(id===it.request)fail(e)}
}
function update(it,immediate=false){
  changed(it);prepare(it);drawTrace();drawTimeline();editState();
  clearTimeout(rankTimer);
  if(immediate)rescore(it);
  else rankTimer=setTimeout(()=>rescore(it),110);
}
function snapshot(it){return deep({bounds:it.bounds,tune:it.tune,confirmed:it.confirmed})}
function remember(it,before=snapshot(it)){
  it.his.push(before);if(it.his.length>80)it.his.shift();it.future=[];
}
function undo(redo=false){
  const it=current();if(!it||it.isPad)return;
  const a=redo?it.future:it.his,b=redo?it.his:it.future;
  if(!a.length)return;
  stop();b.push(snapshot(it));const prev=a.pop();it.bounds=prev.bounds;it.tune=prev.tune;
  selected=clamp(selected,-1,it.bounds.length-1);update(it,true);it.confirmed=prev.confirmed;
  sliders();editState();
}
function atTime(t){
  let lo=0, hi=v.times.length-1;
  while(lo<hi){const mid=(lo+hi)>>1;if(v.times[mid]<t)lo=mid+1;else hi=mid}
  return lo>0&&Math.abs(v.times[lo-1]-t)<Math.abs(v.times[lo]-t)?lo-1:lo;
}
function unreliable(it){
  const c=it?.candidates||[];
  return !c.length||c[0].score<51||(c[1]&&c[0].score-c[1].score<4)||
         (it.quality&&it.quality.filter(t=>t<.46).length>it.quality.length*.1);
}
function best(it){return it.confirmed||it.candidates?.[0]?.char||'？'}
function matches(){
  const it=current(), list=it?.candidates||[], pick=it?.pick||0;
  const box=$('candidates');box.replaceChildren();
  const need=unreliable(it);
  $('filter').value=it?.filter||'normal';disable('filter',!it);
  const n=it?.strokes?.length||0;
  set('num',n+' 笔');show('num',!!it);
  const manual=it?.other?.char, ch=manual||list[pick]?.char;
  set('choice',ch||'—');set('certainty',!it?'等待分析':!list.length?(n?'没有匹配结果':'等待笔画'):manual?'自填字形':need?'建议人工核对':'首选较突出');
  $('certainty').classList.toggle('warn',!!list.length&&!!need&&!manual);
  const gap=list.length>1?(list[0].score-list[1].score).toFixed(1):'';
  const detail=manual?(it.other.shape.length?'字帖 '+it.other.shape.length+' 笔':'字库中没有此字'):list.length?'第 '+(pick+1)+' 名 · '+list[pick].count+' 笔'+(gap?' · 前两名差 '+gap:''):'按几何相似度排序';
  set('separation',detail);
  if(!list.length){
    const d=document.createElement('div');d.className='none';d.textContent=it?(n?'可尝试放宽笔画数限制':padMode?'请在左侧方格中写一个字':'请在时间轴添加落笔区间'):'分析后在这里查看候选';
    box.append(d);
  }
  list.forEach((k,i)=>{
    const b=document.createElement('button');b.className=i===pick&&!manual?'active':'';
    b.title=k.char+' · '+k.count+' 笔 · 相似度 '+k.score.toFixed(1);
    const name=document.createElement('b');name.textContent=k.char;
    const score=document.createElement('span');score.className='score';score.textContent=k.score.toFixed(1);
    const bar=document.createElement('span');bar.className='barline';
    const fill=document.createElement('em');fill.style.width=k.score+'%';bar.append(fill);
    b.append(name,score,bar);b.onclick=()=>{
      it.pick=i;it.other=null;$('manualChar').value='';$('showRef').checked=true;
      matches();drawTrace();
    };
    box.append(b);
  });
  disable('manualChar',!it);disable('commit',!it||(!ch&&!$('manualChar').value.trim()));
  set('confirmed',it?.confirmed?'已确认　'+it.confirmed:'');show('confirmedRow',!!it?.confirmed);
  set('matchNote',manual?'可将自填汉字保存在工程中。字库外的字无法显示字帖。':'分数是字形相似度（0–100），不代表正确概率。点候选可对照字帖。');
}
on('manualChar','input',()=>{
  const it=current();if(!it)return;
  const s=$('manualChar').value.trim();
  disable('commit',!s&&!it.candidates.length);
  if(!s){it.other=null;matches();drawTrace()}
});
async function otherChar(){
  const it=current(),s=$('manualChar').value.trim();if(!it||!s)return;
  if(!/^\p{Script=Han}$/u.test(s))throw new Error('请只填一个汉字。');
  const r=await api('template?ch='+encodeURIComponent(s));
  if(it!==current()||$('manualChar').value.trim()!==s)return;
  it.other={char:s,shape:r.shape};$('showRef').checked=true;matches();drawTrace();
}
on('manualChar','change',()=>otherChar().catch(fail));
on('manualChar','keydown',e=>{if(e.key==='Enter')$('commit').click()});
click('commit',async()=>{
  try{
    const it=current();if(!it)return;
    if($('manualChar').value.trim())await otherChar();
    const a=it.other?.char||it.candidates[it.pick]?.char;if(!a)return;
    it.confirmed=a;if(!padMode)dirty=true;matches();segmentRow();toast('已确认“'+a+'”');
  }catch(e){fail(e)}
});
click('unconfirm',()=>{current().confirmed='';if(!padMode)dirty=true;matches();segmentRow()});
async function copy(s){
  try{await navigator.clipboard.writeText(s);toast('已复制　'+s)}
  catch{await ask('可直接选中下面的文字复制',s,'关闭')}
}
click('copy',()=>copy(current().confirmed));click('copyAll',()=>copy(items.map(best).join('')));
on('filter','change',()=>{const it=current();if(!it)return;it.filter=$('filter').value;it.other=null;if(!padMode)dirty=true;rescore(it)});
function drawTrace(){
  if(closed||$('studio').hidden)return;
  const {g,w,h}=Ink.surface($('trace')), it=current();
  const shape=it?.other?.shape||it?.candidates?.[it?.pick||0]?.shape||[];
  Ink.chart(g,w,h,it,{pad:padMode,selected:padMode?-1:selected,reveal:!padMode&&reveal,
    lift:$('showLift').checked,at:it&&!padMode?frame-it.config.start:null,nums:$('showNums').checked,
    ref:$('showRef').checked?shape:null});
}
function drawTimeline(){
  const it=current();if(!it||padMode||$('editor').hidden)return;
  Ink.timeline($('timeline'),it,frame-it.config.start,selected,drag);
}
for(const id of ['showLift','showNums','showRef'])on(id,'change',drawTrace);

function resetZoom(){
  view={zoom:1,cx:.5,cy:.5};set('zoom','1×');
}
function fitPen(it){
  if(!hasMedia()||!it||it.config.profile!=='closeup'||!(it.config.turn%2? v.width>v.height:v.width<v.height))return;
  // Keep both markers in view throughout the clip and leave the frame edges
  // accessible in the 1x view. The crop never changes measurement coordinates.
  const canvas=$('cam'),h=Math.max(v.width,v.height),w=Math.min(v.width,v.height);
  if(!canvas.clientHeight)return;
  const ys=it.anchors.flatMap(p=>p.slice(0,2).map(q=>q[1]));
  if(!ys.length)return;
  const lo=Math.min(...ys),hi=Math.max(...ys);
  const z=Math.min(2.4,canvas.clientWidth*h/(w*canvas.clientHeight),h/(hi-lo+.20*h));
  if(z<1.2)return;
  view={zoom:z,cx:.5,cy:clamp((lo+hi)/(2*h),.5/z,1-.5/z)};
  set('zoom',parseFloat(z.toFixed(1))+'×');drawVideo();
}
function drawVideo(){
  if(closed||!isVideo()||!hasMedia())return;
  const it=current(),c=config(), turn=c?.turn??v.turn;
  const f=frame-(it?.config.start||0);
  const points=draft?(frame===draft.ref?draft.points:[]):it?.anchors?.[f]||[];
  const weak=it?.quality?.[f]<.46;
  transform=Ink.camera($('cam'),photoId===frame?photo:null,v,turn,points,count(c?.mode),weak,view);
}
const frameCache=new Map();
let loading=false, wanted=-1, session=0;
function resetMedia(){
  frameCache.clear();photoId=-1;photo=null;session++;wanted=-1;
}
async function loadFrame(){
  if(closed||!isVideo()||!hasMedia())return;
  wanted=frame;
  if(frameCache.has(frame)){
    photo=frameCache.get(frame);photoId=frame;drawVideo();return;
  }
  if(loading)return;
  loading=true;
  const j=wanted, st=session;
  try{
    const img=new Image();
    img.src='frame?epoch='+epoch+'&id='+j;
    await img.decode();
    if(st!==session)return;
    frameCache.set(j,img);
    if(frameCache.size>20)frameCache.delete(frameCache.keys().next().value);
    if(j===wanted){photo=img;photoId=j;drawVideo()}
  }catch(e){if(st===session&&j===wanted)toast('这一帧未能读取，请检查本机窗口或重新关联视频。',true)}
  finally{
    loading=false;
    if(isVideo()&&hasMedia()&&(j!==wanted||st!==session)&&photoId!==frame)loadFrame();
  }
}
function refreshVideo(){
  if(!isVideo())return;
  const c=config(), inClip=c&&frame>=c.start&&frame<=c.end;
  const limits=c&&!full?[c.start,c.end]:[0,v.frames-1];
  $('scrub').min=limits[0];$('scrub').max=limits[1];$('scrub').value=frame;
  set('frameInfo','#'+frame+' / '+(v.frames-1));
  set('stamp',timeString(frame)+' s');set('scope',full?'仅片段':'看全片');
  $('rangeInfo').replaceChildren();
  const times=document.createElement('span'),note=document.createElement('span');
  times.textContent=(full?'全片 ':'片段 ')+timeString(limits[0])+' – '+timeString(limits[1])+' s';
  if(draft)note.textContent=draft.points.length?'定位帧 #'+draft.ref:'选择定位帧';
  else if(!inClip)note.textContent='片段外';
  else{
    const it=current(), k=frame-c.start;
    if(it){
      const i=it.bounds.findIndex(b=>k>=b[0]&&k<=b[1]);
      const weak=it.quality[k]<.46;
      note.textContent=(weak?'跟踪偏弱 · ':'')+(i===-1?'提笔 / 等待':'第 '+(i+1)+' 笔');
      note.className=weak?'warn':'';
    }
  }
  $('rangeInfo').append(times,note);
  loadFrame();drawTrace();drawTimeline();
}
function seek(k,global=false){
  if(!v)return;
  const c=config();
  if(global&&c&&(k<c.start||k>c.end))full=true;
  frame=clamp(Math.round(k),!c||full?0:c.start,!c||full?v.frames-1:c.end);
  refreshVideo();
}
function stop(){playing=false;playRun++;set('play','播放');set('replay','逐笔回放')}
function play(ink=false){
  if(playing){stop();return}
  const c=config();if(!v||!c)return;
  if(ink){full=false;reveal=true;selected=-1;editState();seek(c.start)}
  const end=full?v.frames-1:c.end;
  if(frame>=end)seek(full?0:c.start);
  playing=true;const id=++playRun;
  set('play','暂停');if(ink)set('replay','暂停回放');
  const t=performance.now(),begin=v.times[frame],speed=val('speed');
  function run(now){
    if(!playing||id!==playRun)return;
    const pts=begin+(now-t)*speed/1000;
    const nxt=clamp(atTime(pts),0,end);
    if(frame!==nxt)seek(nxt);
    if(nxt>=end){stop();return}
    requestAnimationFrame(run);
  }
  requestAnimationFrame(run);
}
click('back',()=>{stop();seek(frame-1)});click('forward',()=>{stop();seek(frame+1)});
on('scrub','input',()=>{stop();seek(val('scrub'))});
click('scope',()=>{stop();full=!full;seek(frame)});
click('play',()=>play());click('replay',()=>play(true));
click('allInk',()=>{stop();reveal=false;selected=-1;drawTrace();drawTimeline();editState()});
on('speed','change',()=>{if(playing){stop();play()}});
function zoomTo(z,evt){
  if(!transform)return;
  const t=transform;z=clamp(z,1,7);
  if(z<=1.02){resetZoom();drawVideo();return}
  const b=$('cam').getBoundingClientRect();
  if(evt){
    const ratio=1-view.zoom/z;
    view.cx+=ratio*(evt.clientX-b.x-b.width/2)/(t.z*t.dw);
    view.cy+=ratio*(evt.clientY-b.y-b.height/2)/(t.z*t.dh);
  }else if(view.zoom===1){
    const p=draft?.points?.[0]||current()?.anchors[frame-current()?.config.start]?.[0];
    if(p){view.cx=p[0]/t.dw;view.cy=p[1]/t.dh}
  }
  view.cx=clamp(view.cx,0,1);view.cy=clamp(view.cy,0,1);view.zoom=z;
  set('zoom',parseFloat(z.toFixed(1))+'×');drawVideo();
}
click('zoom',()=>zoomTo(view.zoom<1.9?2:view.zoom<3.9?4:1));
on('cam','wheel',e=>{if(hasMedia()){e.preventDefault();zoomTo(view.zoom*(e.deltaY<0?1.22:.82),e)}},{passive:false});
on('cam','contextmenu',e=>e.preventDefault());
on('cam','pointerdown',e=>{
  if(!hasMedia()||!transform)return;
  stop();const t=transform;
  if(e.button===2||e.shiftKey||!draft){
    if(view.zoom<=1){if(!draft)toast('可点“重新定位”调整标记，或用滚轮放大画面。');return}
    pan={x:e.clientX,y:e.clientY,cx:view.cx,cy:view.cy};$('cam').setPointerCapture(e.pointerId);return;
  }
  if(photoId!==frame){toast('等画面加载后再点击。');return}
  if(frame<draft.start||frame>draft.end){toast('请选择片段内的一帧。',true);return}
  if(draft.profile==='closeup'){toast('近景模式自动跟踪背景。点“重选”可切回手动定位。');return}
  if(draft.points.length&&draft.ref!==frame){toast('请先返回定位帧，或点“重选”更换定位帧。');return}
  if(!calibrating&&draft.points.length>=count(draft.mode)+2){toast('点数已满，可以撤一点或重选。');return}
  const b=$('cam').getBoundingClientRect(),x=(e.clientX-b.x-t.left)/t.z-.5,y=(e.clientY-b.y-t.top)/t.z-.5;
  if(x<0||y<0||x>=t.dw||y>=t.dh){toast('请点在视频画面内。');return}
  if(calibrating){
    const [a,b]=draft.points,u=b[0]-a[0],w=b[1]-a[1],d=u*u+w*w;
    const m=((x-a[0])*u+(y-a[1])*w)/d;
    const deviation=Math.abs((x-a[0])*w-(y-a[1])*u)/d;
    if(!Number.isFinite(m)||m<1||m>7||deviation>.13){
      toast('请点在 A 沿 B 向前延长线上的笔尖，比例需在 1 至 7 之间。',true);return;
    }
    draft.gain=+m.toFixed(3);calibrating=false;manualState();
    toast('已按可见笔尖估算距离比例为 '+draft.gain+' 倍。');return;
  }
  draft.ref=frame;draft.points.push([+x.toFixed(3),+y.toFixed(3)]);manualState();refreshVideo();
});
on('cam','pointermove',e=>{
  if(!pan||!transform)return;
  view.cx=clamp(pan.cx-(e.clientX-pan.x)/(transform.z*transform.dw),0,1);
  view.cy=clamp(pan.cy-(e.clientY-pan.y)/(transform.z*transform.dh),0,1);drawVideo();
});
for(const ev of ['pointerup','pointercancel','lostpointercapture'])on('cam',ev,()=>pan=null);
function segmentButton(label,n,a,b,active,fn,weak=false){
  const btn=document.createElement('button');btn.className=active?'active':'';
  const ch=document.createElement('span');ch.className='segmentChar'+(n?'':' muted');ch.textContent=n||'＋';
  const tag=document.createElement('span');tag.className='segmentName'+(weak?' warn':'');tag.textContent=label;
  const t=document.createElement('small');t.textContent=v.times[a].toFixed(2)+' – '+v.times[b].toFixed(2)+' s';
  btn.append(ch,tag,t);btn.onclick=fn;$('segments').append(btn);
}
// Sentence suggestions never feed back into ranking or confirmation.
let association=null, poemKey='', poemTimer, poemRequest=0;
function showAssociation(row,note){
  association=row;
  set('verse',row?.line||'');set('poet',row?row.author+'《'+row.title+'》':'');
  set('poemNote',row?'诗句仅供核对，逐字排名独立计算':note);
  show('copyVerse',!!row);
  $('poem').classList.toggle('plain',!row);
}
function updateAssociation(){
  const visible=isVideo()&&!errorNotice&&[5,7].includes(items.length);
  show('poem',visible);
  if(!visible||!$('poemUse').checked){
    clearTimeout(poemTimer);poemKey='';poemRequest++;
    showAssociation(null,'已关闭，仅显示逐字候选');
    return;
  }
  const payload={items:items.map(it=>({xy:it.xy,bounds:it.bounds,sigma:it.tune.sigma})),confirmed:items.map(it=>it.confirmed||'')};
  const key=JSON.stringify(payload);
  if(key===poemKey)return;
  poemKey=key;
  clearTimeout(poemTimer);
  const id=++poemRequest;
  showAssociation(null,'正在本机比对《唐诗三百首》…');
  poemTimer=setTimeout(async()=>{
    try{
      const reply=await api('association',payload);
      if(id!==poemRequest||closed)return;
      showAssociation(reply.association,'没有足够接近的诗句，保留逐字结果');
    }catch(e){
      if(id===poemRequest&&!closed){poemKey='';showAssociation(null,'暂时无法比对，逐字结果不受影响')}
    }
  },160);
}
on('poemUse','change',updateAssociation);
click('copyVerse',()=>{if(association)copy(association.line)});
function segmentRow(){
  updateAssociation();
  if(!isVideo())return;
  set('copyAll',items.some(i=>i.confirmed)?'复制确认字及首选':'复制全部首选');
  $('segments').replaceChildren();
  items.forEach((it,i)=>{
    const c=it.config,flag=unreliable(it)&&!it.confirmed;
    const label='第 '+(i+1)+' 字 · '+(it.confirmed?'已确认':flag?'待核对':it.bounds.length+' 笔');
    segmentButton(label,best(it),c.start,c.end,i===index,()=>select(i),flag);
  });
  if(hasMedia()){
    for(const [i,[a,b]] of v.proposals.entries()){
      if(items.some(t=>{
        const c=t.config;
        return Math.min(b,c.end)-Math.max(a,c.start)>.58*(b-a);
      }))continue;
      segmentButton('建议片段 '+(i+1),'',a,b,draft&&draft.start===a&&draft.end===b,()=>newDraft(a,b));
    }
  }
}
function showStudio(){
  show('home',false);show('studio');if(padMode)show('poem',false);
  $('studio').classList.toggle('pad',padMode);$('goVideo').classList.toggle('active',!padMode);$('goPad').classList.toggle('active',padMode);
  calibrating=false;
  const it=current(),a=!!it,media=hasMedia(),demo=v?.synthetic||it?.meta?.demo;
  for(const id of ['sourcePanel','videoBtns','segments','showLiftWrap','traceOps','traceLegend'])show(id,!padMode);
  for(const id of ['padOps','padTip'])show(id,padMode);
  show('exports',padMode||items.length>0);show('csv',!padMode&&items.length>0);
  show('manual',!padMode&&!!draft);show('params',false);show('editor',!padMode&&a);
  show('bottomLine',!padMode&&a);show('boardBlank',!a);show('notice',!padMode&&!!errorNotice);
  set('notice',errorNotice);set('traceTitle',padMode?'手写一个字':'还原笔迹');
  set('title',padMode?'手写测试':v.name);$('title').title=$('title').textContent;
  set('sourceType',padMode?'独立字形匹配':media?(demo?'合成演示':'视频'):'离线工程');
  if(!padMode){
    const kind=demo?'模拟摩擦声':v.audio?'含摩擦声线索':'仅画面';
    set('fileInfo',v.original.join(' × ')+'  ·  '+v.frames+' 帧  ·  '+v.fps.toFixed(2)+' fps  ·  '+last(v.times).toFixed(2)+' 秒  ·  '+kind+(v.highlights?'  ·  高光保留':v.highDepth?'  ·  高光可能丢失，请检查 FFmpeg':'')+(v.closeup?'  ·  近景防抖':''));
    const linked=!!media;
    show('noMedia',!linked);show('cam',linked);
    for(const id of ['auto','rotate','zoom','newSegment','editSetup'])disable(id,!linked);
    disable('save',!items.length);
    autoMode();
    for(const id of ['replay','allInk','check','adjust'])disable(id,!it);
    $('cam').classList.toggle('clickable',!!draft);
    set('copyAll',items.some(i=>i.confirmed)?'复制确认字及首选':'复制全部首选');
    if(it){
      const w=[(it.config.profile==='closeup'?'圆孔笔尾 · 近景防抖':modes[it.config.mode])+' · '+it.bounds.length+' 笔'];
      if(it.meta?.demo)w.push('合成示例使用预设定位点和模拟摩擦声。轨迹从画面重新跟踪，笔尖位于画面左侧以外。');
      w.push(...it.warnings);set('warnings',w.join('　'));
      show('variant',!!it.alternate);
      set('variant',it.config.mode==='calibrated'?'看自动结果':'看精校轨迹');
      $('sensitivity').value=it.sensitivity??.5;
      show('depthKey',['barrel','calibrated'].includes(it.config.mode));show('soundKey',it.hasSound);
      set('spanLabel','第 '+(index+1)+' 字 · '+v.times[it.config.start].toFixed(2)+' – '+v.times[it.config.end].toFixed(2)+' 秒');
    }
    segmentRow();if(draft)manualState();editState();refreshVideo();
  }else set('fileInfo','直接用鼠标、触控笔试写，查看笔顺与字形对排名的影响。');
  $('manualChar').value='';matches();drawTrace();drawTimeline();
}
function select(i){
  if(!items[i])return;
  stop();index=i;draft=null;padMode=false;full=false;reveal=false;selected=-1;drag=null;
  resetZoom();const it=items[i];frame=it.config.ref;
  it.other=null;$('showRef').checked=false;
  showStudio();fitPen(it);rescore(it);
}
function newDraft(a,b,orig=null,replace=-1){
  if(!hasMedia())return;
  stop();index=-1;selected=-1;padMode=false;full=true;reveal=false;drag=null;
  const turn=orig?.turn??draft?.turn??v.turn;
  draft={mode:'barrel',turn,points:[],start:a,end:b,ref:Math.round((a+b)/2),gain:2,size:1,diameters:14.85,focal:1.35,...(orig?deep(orig):{}),replace};
  if(draft.mode==='calibrated')draft.mode='barrel';
  resetZoom();frame=draft.ref;showStudio();
}
function autoMode(){
  const c=config(),red=c?.mode==='color';
  const available=red||['barrel','calibrated'].includes(c?.mode);
  disable('auto',!hasMedia()||!available);
  $('auto').lastChild.textContent=red?'一键分析红蓝点':'一键分析';
  $('auto').title=available?'处理全部 '+v.proposals.length+' 个建议片段，自动定位'+(red?'笔尾红点和前方蓝点':'浅色圆孔笔尾'):'该模式需手动点选，再点“分析这段”。';
}
click('calibrate',()=>{
  calibrating=!calibrating;
  if(calibrating){stop();seek(draft.ref)}
  manualState();
});
function manualState(){
  if(!draft)return;
  const d=draft,k=count(d.mode), n=d.points.length;
  if(n<2)calibrating=false;
  autoMode();
  $('mode').value=d.mode;$('start').value=timeString(d.start);$('end').value=timeString(d.end);
  $('mult').value=d.gain||2;$('size').value=d.size??1;$('diam').value=d.diameters??14.85;$('focal').value=d.focal??1.35;
  set('manualRange','#'+d.start+' – #'+d.end+' · '+(d.end-d.start+1)+' 帧 · 顺时针 '+d.turn*90+'°');
  const box=$('pointList');box.replaceChildren();
  for(let i=0;i<k+2;i++){
    const a=document.createElement('span');a.className='point '+(i<n?'filled':i<k?'needed':'');
    a.textContent='ABCD'[i];a.title=i<k?'笔上的定位点':'可选的纸面参照点';box.append(a);
  }
  const hints={
    barrel:['点浅色笔尾中央的小孔。','沿笔杆轴线向笔尖方向，点距 A 较远的杆身中线。'],
    color:['点靠笔尾的鲜艳色点。红尾蓝前可自动寻找。','点靠近笔尖的另一种颜色的色点中心。'],
    dual:['点靠近笔尾的清晰纹理。','点靠近笔尖的另一处清晰纹理。'],
    direct:['点清晰可见的笔尖或要跟随的固定特征。'],
    color1:['点要跟随的鲜艳标记中心。']
  };
  set('pointTip',n<k?('下一点 '+ 'ABCD'[n]+' · '+hints[d.mode][n]):n===k+2?'定位完成，可开始分析。':'已可分析。可再点纸面上固定的十字或印字作防抖参照，最多两个。');
  disable('undoPoint',!n);disable('clearPoint',!n);disable('toRef',!n);disable('run',n<k);
  if(d.profile==='closeup')set('pointTip','已按笔杆轮廓定位，并自动跟踪背景。点“重选”可改为手动定位。');
  if(calibrating)set('pointTip','请在同一帧点击笔尖末端，测量投影比例。笔尖在画面外时请手填。');
  set('calibrate',calibrating?'取消标定':'点笔尖标定');
  disable('calibrate',n<2||d.profile==='closeup');disable('run',n<k||calibrating);
  show('locate',['color','barrel'].includes(d.mode));set('locate',d.mode==='color'?'自动找红蓝点':'自动找笔尾');
  show('gainWrap',['color','dual'].includes(d.mode));
  show('sizeWrap',!['color','color1'].includes(d.mode)&&d.profile!=='closeup');document.querySelectorAll('.lens').forEach(x=>x.hidden=d.mode!=='barrel');
  show('cancelDraft',!!items.length);set('run',d.replace>=0?'重新分析':'分析这段');
}
function rangeTo(a,b){
  if(!draft)return;
  if(b-a<2){toast('选择范围至少要有 3 帧。',true);manualState();return}
  draft.start=a;draft.end=b;
  if(draft.ref<a||draft.ref>b){
    if(draft.points.length)toast('原定位帧在新范围外，请重新点选。');
    delete draft.profile;draft.points=[];draft.ref=clamp(frame,a,b);
  }
  manualState();segmentRow();seek(frame);
}
on('start','change',()=>rangeTo(atTime(val('start')),draft.end));
on('end','change',()=>rangeTo(draft.start,atTime(val('end'))));
click('startHere',()=>rangeTo(frame,frame+2>draft.end?v.frames-1:draft.end));
click('endHere',()=>rangeTo(frame-2<draft.start?0:draft.start,frame));
click('whole',()=>rangeTo(0,v.frames-1));
click('toRef',()=>{stop();seek(draft.ref)});
click('clearPoint',()=>{delete draft.profile;draft.points=[];manualState();refreshVideo()});
click('undoPoint',()=>{delete draft.profile;draft.points.pop();manualState();refreshVideo()});
on('mode','change',()=>{draft.mode=$('mode').value;delete draft.profile;draft.points=[];manualState();refreshVideo()});
for(const [id,key] of [['mult','gain'],['size','size'],['diam','diameters'],['focal','focal']]){
  on(id,'change',()=>{draft[key]=clamp(val(id),+$(id).min,+$(id).max);$(id).value=draft[key]});
}
click('rotate',()=>{
  if(!draft){
    const c=config();newDraft(c.start,c.end,{turn:c.turn,ref:frame},index);
  }
  delete draft.profile;draft.points=[];draft.turn=(draft.turn+1)%4;resetZoom();manualState();refreshVideo();
});
click('newSegment',()=>newDraft(0,v.frames-1,{ref:frame,turn:config()?.turn??v.turn}));
click('variant',async()=>{
  const it=current();if(!it?.alternate)return;
  const alt=it.alternate;
  delete it.alternate;
  const saved=serialize(it);
  items[index]=hydrate({...alt,alternate:saved});
  select(index);
  toast(items[index].config.mode==='calibrated'?'正在查看人工校准的轨迹和分笔，确认字由人工提供。':'已切回程序自动测量的结果。');
});
click('editSetup',()=>{
  const it=current(), c={...it.config};
  if(!['barrel','calibrated'].includes(c.mode)&&it.tune.gain)c.gain=it.tune.gain;
  newDraft(c.start,c.end,c,index);
});
click('cancelDraft',()=>select(draft.replace>=0?draft.replace:items.length-1));
click('locate',async()=>{
  try{
    calibrating=false;
    const {config:c}=await work('locate',{start:draft.start,end:draft.end,turn:draft.turn,mode:draft.mode,gain:draft.gain});
    delete draft.profile;Object.assign(draft,c);resetZoom();manualState();seek(c.ref);if(c.profile==='closeup')fitPen({config:c,anchors:[c.points]});toast(c.mode==='color'?'已标出红点 A 和蓝点 B。请核对距离比例，必要时加纸面参照。':c.profile==='closeup'?'近景笔尾已定位，核对 A、B 后点“分析这段”。':'已找到可能的笔尾。核对 A、B 和纸面参照后点“分析这段”。');
  }catch(e){fail(e)}
});
click('run',async()=>{
  try{
    const {replace,...c}=draft;
    if(replace<0&&items.length>=80){toast('每个工程最多 80 段，请先保存后分开分析。',true);return}
    if(replace>=0&&(items[replace].confirmed||items[replace].alternate||items[replace].his.length)&&!await ask('重新分析这一段','会替换本段的分笔、笔形、确认字和对照轨迹。原工程文件保持不变。','替换'))return;
    const result=await work('manual',{config:c});
    const it=hydrate(result.items[0]);if(replace>=0)items.splice(replace,1);
    items.push(it);items.sort((a,b)=>a.config.start-b.config.start);errorNotice='';dirty=true;select(items.indexOf(it));
  }catch(e){fail(e)}
});
click('auto',async()=>{
  try{
    const red=config()?.mode==='color';
    const gain=draft?.gain||current()?.tune?.gain||2;
    if(items.length&&!await ask('重新分析整段视频','按建议片段重新找'+(red?'笔尾红点和前方蓝点':'浅色笔尾')+'。成功后会替换已有片段和修改，请先保存需要保留的工程。','重新分析'))return;
    const result=await work('auto',{turn:config()?.turn??v.turn,mode:red?'color':'barrel',gain});
    errorNotice=result.errors.join('　');
    if(!result.items.length){
      errorNotice=errorNotice||'未发现可用笔尾，请选择单字区间并手动定位。';
      set('notice',errorNotice);show('notice');toast('请改用手动定位。');return;
    }
    items=result.items.map(hydrate);dirty=true;select(0);
    toast('分析完毕 · '+items.length+' 个片段'+(items.some(unreliable)?'，'+items.filter(unreliable).length+' 个建议复核':''));
  }catch(e){fail(e)}
});

click('checkExit',()=>$('checkDlg').close());
click('check',async()=>{
  const it=current();if(!it||!it.bounds.length){toast('请先分出有效笔画。');return}
  stop();const dlg=$('checkDlg');
  const trio=$('checkTrials'),alts=$('checkVariants');trio.replaceChildren();alts.replaceChildren();
  set('checkInfo','正在比较不同的分笔方案…');disable('useTrial');
  set('checkTip','复检会保留当前结果。选一行查看详情，应用后可撤销。');
  dlg.showModal();
  try{
    const q=await api('compare',{model:it.meta?.strokeModel,xy:it.xy,bounds:it.bounds,sigma:it.tune.sigma,exact:it.filter==='exact',wide:it.filter==='wide'});
    if(!dlg.open||it!==current())return;
    const base=q.base.top[0]?.char||'暂无',votes=q.votes.map(k=>k[0]+' '+k[1]+' 次').join('，');
    set('checkInfo','当前首选为“'+base+'”。把落笔或提笔移动半帧，得到 '+q.trials.length+' 组不同的分笔。'+(votes?'各组首选为'+votes+'。':'')+'频次反映分笔敏感性，不能换算成正确概率。');
    let trial=null;
    function opt(a,holder){
      const b=document.createElement('button'),s=document.createElement('span'),c=document.createElement('b'),score=document.createElement('span');
      s.textContent=a.reason;s.className='flex';
      c.textContent=a.top[0]?.char||'—';score.textContent=a.top[0]?.score.toFixed(1)||'';
      score.className='mono';b.append(s,c,score);holder.append(b);
      b.onclick=()=>{
        for(const el of dlg.querySelectorAll('.compareGrid button'))el.classList.remove('active');
        trial=a;b.classList.add('active');disable('useTrial',false);
        set('checkTip',a.reason+' · '+a.bounds.length+' 笔\n'+(a.top.map(k=>k.char+' '+k.score.toFixed(1)).join('　')||'无匹配')+'　应用后可撤销。');
      };
    }
    for(const a of q.trials)opt(a,trio);
    for(const a of q.alternatives)opt(a,alts);
    const txt=document.createElement('small');
    txt.textContent=q.alternatives.length?'右侧另试去掉首尾、短笔或合并邻笔。请结合画面判断，删除真笔画也可能提高分数。':'当前没有合适的合笔或去笔方案。';
    alts.append(txt);
    $('useTrial').onclick=()=>{
      if(!trial||it!==current())return;
      remember(it);it.bounds=trial.bounds;selected=-1;dlg.close();update(it,true);toast('已应用“'+trial.reason+'”，可撤销。');
    };
  }catch(e){set('checkInfo',e.message)}
});
function sliders(){
  const it=current();if(!it||it.isPad)return;
  const list=$('sliders');list.replaceChildren();
  const defs=[
    ['gain',it.config.mode==='barrel'?'笔杆投影倍率':'距离比例',it.config.mode==='barrel'?.65:1,it.config.mode==='barrel'?1.35:7,.005],
    ['level','水平倾斜修正',-.9,.9,.01],
    ['height','纵向伸缩',.4,2.1,.01],
    ['correct','纸面防抖权重',0,1.5,.05],
    ['sigma','平滑程度',0,3,.05],
    ['rotation','顺时针旋转',-180,180,1],
    ['mirror','左右镜像',0,1,1]
  ];
  for(const [key,title,l,h,step] of defs){
    if(key==='gain'&&!it.gain||key==='correct'&&!it.meta?.stabilization)continue;
    const label=document.createElement('label'),output=document.createElement('output'),inp=document.createElement('input');
    const formatted=()=>key==='mirror'?(it.tune[key]?'开':'关'):key==='rotation'?it.tune[key]+'°':Number(it.tune[key].toFixed(3));
    output.textContent=formatted();label.textContent=title;inp.type='range';inp.min=l;inp.max=h;inp.step=step;inp.value=+it.tune[key];
    inp.setAttribute('aria-label',title);
    let before=null;
    inp.oninput=()=>{
      if(!before){before=snapshot(it);remember(it,before)}
      it.tune[key]=key==='mirror'?Boolean(+inp.value):+inp.value;output.textContent=formatted();update(it);
    };
    inp.onchange=()=>{before=null;update(it,true)};
    label.append(output,inp);list.append(label);
  }
}
click('adjust',()=>{sliders();show('params',$('params').hidden)});
click('hideParams',()=>show('params',false));
click('resetShape',()=>{const it=current();remember(it);it.tune=defaults(it);sliders();update(it,true)});
function editState(){
  const it=current();if(!it||it.isPad)return;
  const b=it.bounds[selected],start=it.config.start;
  set('num',it.bounds.length+' 笔');
  const w=[(it.config.profile==='closeup'?'圆孔笔尾 · 近景防抖':modes[it.config.mode])+' · '+it.bounds.length+' 笔'];
  if(it.meta?.demo)w.push('合成示例使用预设定位点和模拟摩擦声。轨迹从画面重新跟踪，笔尖位于画面左侧以外。');
  w.push(...it.warnings);set('warnings',w.join('　'));
  set('selectedLabel',b?'第 '+(selected+1)+' 笔  #'+(b[0]+start)+' – #'+(b[1]+start):'未选笔画');
  show('strokeBtns',!!b);disable('join',!b||selected===it.bounds.length-1);
  disable('undo',!it.his.length);disable('redo',!it.future.length);
  disable('add',it.bounds.length>=40);
}
function boundary(it,i,k,t){
  const b=it.bounds[i];if(!b)return;
  const lo=k===0?(i===0?0:it.bounds[i-1][1]):b[0]+.5;
  const hi=k===0?b[1]-.5:(i===it.bounds.length-1?it.time.length-1:it.bounds[i+1][0]);
  b[k]=clamp(Math.round(t*2)/2,lo,hi);
}
function editBoundary(k,by){
  const it=current(),b=it.bounds[selected];if(!b)return;
  stop();const before=snapshot(it),old=b[k];
  boundary(it,selected,k,by==null?frame-it.config.start:b[k]+by);
  if(old===b[k]){toast('已到当前笔画的可调边界。');return}
  remember(it,before);seek(it.config.start+b[k]);update(it,true);
}
function addStroke(a,b){
  const it=current();if(it.bounds.length>=40){toast('单字最多 40 笔。');return}
  const i=it.bounds.filter(p=>p[1]<=a).length;
  const lo=i===0?0:it.bounds[i-1][1],hi=i===it.bounds.length?it.time.length-1:it.bounds[i][0];
  a=clamp(Math.round(a*2)/2,lo,hi);b=clamp(Math.round(b*2)/2,lo,hi);
  if(b-a<.5){toast('请在已有笔画之外，从空白处向右拖动。');return}
  remember(it);it.bounds.splice(i,0,[a,b]);selected=i;seek(a+it.config.start);update(it,true);
}
function delStroke(){
  const it=current();if(!it||it.isPad||!it.bounds[selected])return;
  stop();remember(it);it.bounds.splice(selected,1);selected=Math.min(selected,it.bounds.length-1);update(it,true);
}
function timelinePoint(e){
  const box=$('timeline').getBoundingClientRect(),n=current().time.length;
  const t=clamp((e.clientX-box.x-12)/(box.width-24)*(n-1),0,n-1);
  return {x:e.clientX-box.x,y:e.clientY-box.y,t,w:box.width,n};
}
function hit(e){
  const it=current(),p=timelinePoint(e);let best=null,dist=Infinity;
  if(p.y<46||p.y>82)return {...p,type:'seek'};
  it.bounds.forEach(([a,b],i)=>{
    const left=Ink.tx(a,p.n,p.w),right=Ink.tx(b,p.n,p.w);
    const zone=clamp((right-left)*.26,2.5,8);
    if(p.x>=left&&p.x<=right&&Math.min(p.x-left,right-p.x)>zone){best={i,type:'pick'};dist=-1}
    for(const [side,z] of [[0,left],[1,right]]){
      const d=Math.abs(z-p.x);
      if(d<zone+1&&d<dist){dist=d;best={i,side,type:'edge'}}
    }
  });
  return {...p,...(best||{type:'new'})};
}
on('timeline','pointerdown',e=>{
  if(e.button!==0)return;
  const it=current();if(!it||it.isPad)return;
  stop();reveal=false;
  const p=hit(e);$('timeline').setPointerCapture(e.pointerId);selected=p.i??-1;
  drag={...p,a:p.t,b:p.t,orig:snapshot(it),moved:false};
  if(p.type==='edge')seek(it.config.start+it.bounds[p.i][p.side]);
  else seek(it.config.start+p.t);
  editState();drawTimeline();drawTrace();
});
on('timeline','pointermove',e=>{
  const it=current();if(!it||it.isPad)return;
  if(!drag){
    const type=hit(e).type;$('timeline').style.cursor={seek:'crosshair',edge:'ew-resize',pick:'pointer',new:'crosshair'}[type];return;
  }
  const p=timelinePoint(e),d=drag;
  if(!d.moved&&Math.abs(d.x-p.x)<2)return;
  d.moved=true;d.b=p.t;
  if(d.type==='edge'){
    boundary(it,d.i,d.side,p.t);prepare(it);editState();seek(it.config.start+it.bounds[d.i][d.side]);
  }else seek(it.config.start+p.t);
  drawTimeline();drawTrace();
});
function endDrag(cancel=false){
  if(!drag)return;
  const d=drag,it=current();drag=null;
  if(cancel){it.bounds=d.orig.bounds;prepare(it);rescore(it);return}
  if(d.moved&&d.type==='edge'){remember(it,d.orig);update(it,true)}
  if(d.moved&&d.type==='new')addStroke(Math.min(d.a,d.b),Math.max(d.a,d.b));
  editState();drawTimeline();drawTrace();
}
on('timeline','pointerup',()=>endDrag());on('timeline','pointercancel',()=>endDrag(true));
for(const [id,k,by] of [['startLess',0,-.5],['startMore',0,.5],['endLess',1,-.5],['endMore',1,.5],['setA',0,null],['setB',1,null]])click(id,()=>editBoundary(k,by));
click('split',()=>{
  const it=current(),b=it.bounds[selected],at=frame-it.config.start;if(!b)return;
  if(at<=b[0]||at>=b[1]){toast('请在选中笔画的中间定位一帧再拆分。');return}
  if(it.bounds.length>=40){toast('单字最多 40 笔。');return}
  remember(it);it.bounds.splice(selected,1,[b[0],at],[at,b[1]]);update(it,true);
});
click('join',()=>{
  const it=current(),b=it.bounds[selected],c=it.bounds[selected+1];if(!b||!c)return;
  remember(it);it.bounds.splice(selected,2,[b[0],c[1]]);update(it,true);
});
click('drop',delStroke);
click('add',()=>{
  const it=current(),t=frame-it.config.start;stop();
  addStroke(t,t+Math.max(2,Math.round(v.fps*.16)));
});
click('undo',()=>undo());click('redo',()=>undo(true));
click('segment',async()=>{
  try{
    stop();const it=current(),{time,quality,depth,audio,motion,hasSound,xy}=it;
    const sensitivity=val('sensitivity');
    const r=await api('segment',{profile:it.config.profile,time,quality,depth,audio,motion,hasSound,xy,sensitivity,mode:it.config.mode==='calibrated'?'barrel':it.config.mode});
    if(current()!==it)return;
    if(!r.bounds.length){toast('未发现清晰笔画，请提高灵敏度或手动添加。');return}
    remember(it);it.sensitivity=sensitivity;it.bounds=r.bounds;selected=-1;update(it,true);
    toast('重新分出 '+it.bounds.length+' 笔，可撤销。');
  }catch(e){fail(e)}
});
click('remove',async()=>{
  if(!hasMedia()&&items.length<2){toast('这是工程中唯一的片段，可先关联视频。');return}
  if(!await ask('删除片段','从当前工程移除第 '+(index+1)+' 个片段及其调整。原视频不受影响。','删除片段'))return;
  const c=current().config;items.splice(index,1);dirty=true;
  if(items.length)select(Math.min(items.length-1,index));else newDraft(c.start,c.end);
});
function padPoint(e){
  const b=$('trace').getBoundingClientRect(),s=Math.max(5,Math.min(b.width,b.height)-22);
  return [clamp(Math.round(((e.clientX-b.x-b.width/2)/s+.5)*1000),0,1000),clamp(Math.round(((e.clientY-b.y-b.height/2)/s+.5)*1000),0,1000)];
}
on('trace','pointerdown',e=>{
  if(!padMode||e.button!==0||pen)return;
  if(pad.strokes.length>=40){toast('单字最多 40 笔。');return}
  $('trace').setPointerCapture(e.pointerId);pen=[padPoint(e)];pad.strokes.push(pen);pad.future=[];changed(pad);drawTrace();
});
on('trace','pointermove',e=>{
  if(!padMode||!pen||pen.length>=1800)return;
  const p=padPoint(e),q=last(pen);
  if(Math.hypot(q[0]-p[0],q[1]-p[1])>=1.8){pen.push(p);drawTrace()}
});
function finishPad(){
  if(!pen)return;pen=null;update(pad,true);
}
on('trace','pointerup',finishPad);on('trace','pointercancel',finishPad);
function undoPad(redo=false){
  const a=redo?pad.future:pad.strokes,b=redo?pad.strokes:pad.future;
  if(a.length){b.push(a.pop());update(pad,true)}
}
click('undoPad',()=>undoPad());click('redoPad',()=>undoPad(true));
click('clearPad',()=>{pad.future=[];pad.strokes=[];pen=null;pad.candidates=[];$('manualChar').value='';update(pad,true);matches()});
function goPad(){
  stop();padMode=true;$('showRef').checked=false;showStudio();
}
function goVideo(home=false){
  stop();padMode=false;
  if(v&&!home)showStudio();
  else{
    show('studio',false);show('home');$('goVideo').classList.add('active');$('goPad').classList.remove('active');
  }
}
click('goVideo',()=>goVideo());click('goPad',goPad);click('brand',()=>goVideo(true));
click('help',()=>{stop();$('guide').showModal()});click('dismiss',()=>$('guide').close());

function download(data,name,type='application/octet-stream'){
  const blob=data instanceof Blob?data:new Blob([data],{type});
  const a=document.createElement('a'),u=URL.createObjectURL(blob);
  a.href=u;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),30000);
}
const stem=()=>padMode?'手写测试':v.name.replace(/\.[^.]+$/,'').replace(/[<>:"/\\|?*\x00-\x1F]/g,'_').slice(0,96);
function serialize(it){
  const {xy,strokes,pick,request,his,future,other,...data}=it;
  return data;
}
function makeProject(){
  return {format:'inktrace-1',version:'1.1',video:v,association,enableAssociation:$('poemUse').checked,items:items.map(serialize),errors:errorNotice?[errorNotice]:[]};
}
click('save',async()=>{
  stop();
  if(!$('live').classList.contains('off'))for(const it of items)await rescore(it,false);
  download(JSON.stringify(makeProject()),stem()+'.ink.json','application/json;charset=utf-8');dirty=false;toast('已生成工程文件，不含视频或录音。');
});
click('csv',()=>{
  const rows=['片段序号,确认字,首选,首选相似度,视频帧号,时间_秒,落笔编号,轨迹X,轨迹Y,跟踪质量,运动强度,高频声音,接触线索,A_x,A_y,B_x,B_y,C_x,C_y,D_x,D_y'];
  for(const [j,it] of items.entries()){
    it.time.forEach((t,i)=>{
      const s=it.bounds.findIndex(b=>i>=b[0]&&i<=b[1]);
      const p=it.anchors[i]?.flat()||[],c=it.candidates[0];
      const r=[j+1,it.confirmed,c?.char||'',c?.score??'',i+it.config.start,t.toFixed(6),s+1,...it.xy[i].map(x=>x.toFixed(4)),it.quality[i],it.motion[i],it.hasSound?it.audio[i]:'',['barrel','calibrated'].includes(it.config.mode)?it.depth[i]:'',...p.map(x=>x.toFixed(4))];
      while(r.length<21)r.push('');
      rows.push(r.join(','));
    });
  }
  download('\ufeff'+rows.join('\r\n'),stem()+'-逐帧轨迹.csv','text/csv;charset=utf-8');
});
click('png',async()=>{
  try{
    const group=padMode?[pad]:items;
    if(!group.length||padMode&&!pad.strokes.length){toast('请先写一个字。');return}
    for(const it of group)await rescore(it,false);
    const c=Ink.sheet(group,padMode?'手写测试':v.name,padMode?null:association);
    c.toBlob(b=>{if(b)download(b,stem()+'-笔迹核对.png');else toast('核对图生成失败。',true)},'image/png');
  }catch(e){fail(e)}
});
function validProject(r){
  const check=ok=>{if(!ok)throw new Error('无法读取工程。请使用本工具导出的完整 .ink.json 文件。')};
  const real=x=>Number.isFinite(x)&&Math.abs(x)<1e7;
  const validPoint=x=>Array.isArray(x)&&x.length===2&&x.every(real);
  const int=Number.isInteger;
  const validSpan=(p,n)=>validPoint(p)&&int(p[0])&&int(p[1])&&p[0]>=0&&p[1]<n&&p[1]>p[0];
  check(r?.format==='inktrace-1'&&r.video&&Array.isArray(r.items)&&r.items.length>0&&r.items.length<=80);
  const m=r.video;
  check(typeof m.name==='string'&&m.name.length<512&&real(m.fps)&&m.fps>0&&int(m.frames)&&m.frames>=3&&m.frames<=18000&&validPoint(m.original));
  check(real(m.width)&&real(m.height)&&Math.min(m.width,m.height)>0&&[0,1,2,3].includes(m.turn));
  check(Array.isArray(m.times)&&m.times.length===m.frames&&m.times.every((x,i)=>real(x)&&x>=0&&(!i||x>m.times[i-1])));
  check(Array.isArray(m.proposals)&&m.proposals.length<=50&&m.proposals.every(p=>validSpan(p,m.frames)));
  const variants=r.items.filter(it=>it?.alternate!=null).map(it=>it.alternate);
  check(variants.every(a=>a&&typeof a==='object'&&!a.alternate));
  for(const it of [...r.items,...variants]){
    const c=it?.config;check(c&&Object.hasOwn(modes,c.mode)&&[0,1,2,3].includes(c.turn)&&validSpan([c.start,c.end],m.frames));
    const n=c.end-c.start+1;check(n>=3&&n<=2400&&int(c.ref)&&c.ref>=c.start&&c.ref<=c.end);
    check(Array.isArray(c.points)&&c.points.length<=4&&c.points.every(validPoint));
    check(Array.isArray(it.anchors)&&it.anchors.length===n&&it.anchors.every(q=>Array.isArray(q)&&q.length<=4&&q.every(validPoint)));
    for(const k of ['time','audio','motion','depth','quality'])check(Array.isArray(it[k])&&it[k].length===n&&it[k].every(real));
    check(it.time.every((t,i)=>Math.abs(t-m.times[c.start+i])<.005));
    for(const k of ['vector','base','rawBase','rawVector'])check(Array.isArray(it[k])&&it[k].length===n&&it[k].every(validPoint));
    check(real(it.gain)&&it.gain>=0&&it.gain<=7&&Array.isArray(it.bounds)&&it.bounds.length<=40);
    check(it.bounds.every(([a,b],i)=>real(a)&&real(b)&&a>=0&&b<n&&b<=n-1&&b-a>=.49&&(!i||it.bounds[i-1][1]<=a)));
    check(!it.confirmed||typeof it.confirmed==='string'&&/^\p{Script=Han}$/u.test(it.confirmed));
    check(Array.isArray(it.warnings)&&it.warnings.every(x=>typeof x==='string'));
    it.candidates=[];it.meta=it.meta||{};it.isPad=false;it.hasSound=!!it.hasSound;
  }
  return r;
}
function sameVideo(a,b){
  if(!a||!b||a.frames!==b.frames||a.width!==b.width||a.height!==b.height)return false;
  if(a.fingerprint&&b.fingerprint&&a.fingerprint!==b.fingerprint)return false;
  if(a.times.some((t,i)=>Math.abs(t-b.times[i])>.035))return false;
  if(a.motion?.length===b.motion?.length&&a.motion?.length===a.frames){
    const d=a.motion.reduce((s,t,i)=>s+Math.abs(t-b.motion[i]),0)/a.frames;
    if(d>.08)return false;
  }
  return true;
}
async function loadProject(r){
  validProject(r);
  stop();const match=sameVideo(source,r.video);v=match?source:r.video;
  $('poemUse').checked=r.enableAssociation!==false;poemKey='';
  items=r.items.map(hydrate);dirty=false;errorNotice=Array.isArray(r.errors)?r.errors.filter(s=>typeof s==='string').join('　'):'';
  select(0);
  const old=items;
  for(const it of old.slice(1)){if(old!==items)break;await rescore(it,false)}
  segmentRow();
  toast('已载入 '+old.length+' 个片段。'+(match?'已关联原视频。':'可以直接查看笔迹，或关联原视频。'));
}
function setVideo(r,attach=false){
  resetMedia();source=r.video;epoch=r.epoch;
  if(attach){
    if(!sameVideo(v,source)){
      toast('帧数、时间或画面特征不一致。已保留原工程，请选择匹配的原片。',true);
      return;
    }
    v=source;showStudio();fitPen(current());toast('已关联原视频，工程中的轨迹和修改保持不变。');return;
  }
  v=source;items=(r.items||[]).map(hydrate);index=-1;draft=null;
  dirty=false;errorNotice=v.highDepth&&!v.highlights?'当前未保留高光细节，浅色笔尾可能定位不准。请确认本机可使用 FFmpeg 后重新打开原片。':'';
  if(items.length)select(0);
  else{
    newDraft(...(v.proposals[0]||[0,v.frames-1]));
    toast('已读取 '+v.frames+' 帧，可直接点“一键分析”，或为单字手动定位。');
  }
}
async function consumePair(project,video){
  try{
    if(!await replaceOk())return;
    if(project.size>48*1024*1024||video.size>2147483648)throw new Error('原视频或工程超出大小限制。');
    const info=validProject(JSON.parse((await project.text()).replace(/^\uFEFF/,'')));
    const result=await work('open',video,null,info.video);
    setVideo(result);
    await loadProject(info);
    if(!hasMedia())toast('原片指纹与工程不一致，已单独打开工程。',true);
  }catch(e){fail(e)}
}
async function consume(file,attach=false){
  if(!file||busy)return;
  try{
    const isProject=/\.json$/i.test(file.name);
    if(!isProject&&(file.size>2147483648||file.size===0))throw new Error('请选择非空且不超过 2 GB 的视频。');
    if(!isProject&&v&&!hasMedia()&&!attach&&file.name===v.name)attach=true;
    if(!attach&&!await replaceOk())return;
    if(isProject){
      if(file.size>48*1024*1024)throw new Error('工程文件超过 48 MB。');
      let r;
      try{r=JSON.parse((await file.text()).replace(/^\uFEFF/,''))}catch{throw new Error('工程不是完整的 JSON 文件。')}
      await loadProject(r);
    }else{
      const r=await work('open',file,null,attach?v:null);setVideo(r,attach);
    }
  }catch(e){fail(e)}
}
function choose(attach=false){linkMode=attach;$('videoFile').value='';$('videoFile').click()}
click('change',()=>choose());click('openHome',()=>choose());click('attach',()=>choose(true));
click('restore',()=>{$('projectFile').value='';$('projectFile').click()});
on('videoFile','change',e=>consume(e.target.files[0],linkMode));
on('projectFile','change',e=>consume(e.target.files[0]));
click('demo',async()=>{
  try{if(await replaceOk())setVideo(await work('demo',{}))}catch(e){fail(e)}
});
let dragDepth=0;
window.addEventListener('dragenter',e=>{if(e.dataTransfer.types.includes('Files')){e.preventDefault();dragDepth++;if(!busy)show('dropLayer')}});
window.addEventListener('dragover',e=>{e.preventDefault();e.dataTransfer.dropEffect='copy'});
window.addEventListener('dragleave',e=>{if(--dragDepth<=0){show('dropLayer',false);dragDepth=0}});
window.addEventListener('drop',e=>{
  e.preventDefault();show('dropLayer',false);dragDepth=0;
  if(busy||document.querySelector('dialog[open]'))return;
  const files=Array.from(e.dataTransfer.files);
  if(files.length===2){
    const pr=files.find(f=>/\.json$/i.test(f.name)),video=files.find(f=>!/\.json$/i.test(f.name));
    if(pr&&video){consumePair(pr,video);return}
  }
  const f=files[0];if(f)consume(f);
});
document.addEventListener('keydown',e=>{
  if(busy||document.querySelector('dialog[open]')||$('studio').hidden)return;
  if(e.target.matches('input,textarea,select,[contenteditable]'))return;
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'&&!padMode){e.preventDefault();$('save').click();return}
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();padMode?undoPad(e.shiftKey):undo(e.shiftKey);return}
  if(padMode||!isVideo())return;
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();stop();seek(frame+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?5:1))}
  else if(e.code==='Space'){e.preventDefault();play()}
  else if(draft&&e.key==='[')$('startHere').click();
  else if(draft&&e.key===']')$('endHere').click();
  else if(!draft&&e.key==='Delete')delStroke();
  else if(!draft&&e.key==='Escape'){selected=-1;reveal=false;editState();drawTrace();drawTimeline()}
});
const observer=new ResizeObserver(()=>{if(!closed){drawTrace();drawVideo();drawTimeline()}});
for(const id of ['board','view','timeline'])observer.observe($(id));
window.addEventListener('beforeunload',e=>{if(dirty&&!closed){e.preventDefault();e.returnValue=''}});
click('quit',async()=>{
  if(!await ask('退出拾笔',dirty?'有未保存的修改。退出后将清空本次内存中的视频和轨迹。':'将停止本机服务并清空本次内存中的画面。','退出'))return;
  stop();closed=true;observer.disconnect();clearTimeout(toastTimer);clearTimeout(rankTimer);clearTimeout(poemTimer);
  try{await api('close',{})}catch{}
  resetMedia();items=[];v=source=null;pad.strokes=[];dirty=false;
  document.body.replaceChildren();
  const n=document.createElement('main');n.style='display:grid;place-items:center;font-size:20px';n.textContent='拾笔已退出，可以关闭此标签页。';document.body.append(n);
});
async function ping(){
  if(closed)return;
  try{await api('ping');$('live').classList.remove('off');$('live').lastElementChild.textContent='本机离线处理'}
  catch{$('live').classList.add('off');$('live').lastElementChild.textContent='服务已断开'}
}
setInterval(ping,20000);
async function startup(){
  try{
    let s=await api('state');
    if(s.busy)s=await work('open',null,s.job);
    if(s.error)toast(s.error,true);
    if(s.video)setVideo(s);
    if(s.project){
      await loadProject(s.project);
      if(s.video&&!hasMedia())toast('原片指纹与工程不一致，已单独打开工程。',true);
    }
  }catch(e){fail(e)}
}
startup();
})();






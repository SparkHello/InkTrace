'use strict';
// All display coordinates use the same axes as the analysis (right and down).
const Ink = (() => {
  const green='#185b49', orange='#c26029', muted='#718278', light='#d9e2d8';
  const clamp=(n,l,h)=>Math.max(l,Math.min(h,n));
  const lerp=(a,b,f)=>a+(b-a)*f;
  function point(p,t){
    t=clamp(t,0,p.length-1);
    const i=Math.floor(t), a=p[i], b=p[i+1]||a;
    return [lerp(a[0],b[0],t-i),lerp(a[1],b[1],t-i)];
  }
  function slice(x,a,b) {
    const r=[point(x,a)];
    for(let i=Math.floor(a)+1;i<b;i++)r.push(x[i]);
    if(a<b)r.push(point(x,b)); return r;
  }
  function path(it) {
    const o=it.tune, v=it.vector, raw=it.rawBase, axis=it.rawVector;
    const theta=o.rotation*Math.PI/180, cs=Math.cos(theta), sn=Math.sin(theta);
    const p=it.base.map((q,i)=>[0,1].map(j=>lerp(raw[i][j]+axis[i][j]*o.gain,q[j]+v[i][j]*o.gain,o.correct)));
    const m=[0,1].map(j=>p.map(q=>q[j]).sort((a,b)=>a-b)[Math.floor(p.length/2)]);
    return p.map(q=>{
      const x=(q[0]-m[0])*(o.mirror?-1:1), y=((q[1]-m[1])+o.level*x)*o.height;
      return [cs*x-sn*y,sn*x+cs*y];
    });
  }
  function surface(el) {
    const w=el.clientWidth,h=el.clientHeight;
    const ratio=clamp(window.devicePixelRatio||1,1,2.5);
    if(el.width!==Math.round(w*ratio)||el.height!==Math.round(h*ratio)){
      el.width=Math.round(w*ratio);el.height=Math.round(h*ratio);
    }
    const g=el.getContext('2d');
    g.setTransform(ratio,0,0,ratio,0,0); g.clearRect(0,0,w,h);
    return {g,w,h};
  }
  function line(g,p,c,width,dash=[]){
    if(!p?.length)return;
    g.beginPath();g.moveTo(...p[0]);
    if(p.length===1)g.lineTo(p[0][0]+.05,p[0][1]);
    else for(let i=1;i<p.length;i++)g.lineTo(...p[i]);
    g.lineCap=g.lineJoin='round';g.strokeStyle=c;g.lineWidth=width;g.setLineDash(dash);g.stroke();g.setLineDash([]);
  }
  function dot(g,x,y,r,c,ring=null,w=1.3){
    g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle=c;g.fill();
    if(ring){g.strokeStyle=ring;g.lineWidth=w;g.stroke()}
  }
  function box(g,x,y,w,h,r,c){
    g.beginPath();
    if(g.roundRect)g.roundRect(x,y,Math.max(.2,w),h,r);
    else g.rect(x,y,w,h);
    g.fillStyle=c;g.fill();
  }
  function text(g,s,x,y,font,color,align='left'){
    g.fillStyle=color;g.font=font;g.textAlign=align;g.textBaseline='middle';g.fillText(String(s),x,y);
  }
  function bounds(strokes){
    const p=strokes.flat();
    let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
    for(const [x,y] of p){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
    return p.length?{x:(x0+x1)/2,y:(y0+y1)/2,w:x1-x0,h:y1-y0}:{x:0,y:0,w:1,h:1};
  }
  function grid(g,cx,cy,s){
    const l=cx-s/2,t=cy-s/2,r=cx+s/2,b=cy+s/2;
    g.strokeStyle='#dbe4da';g.lineWidth=1;g.strokeRect(l,t,s,s);
    for(const p of [[[l,cy],[r,cy]],[[cx,t],[cx,b]],[[l,t],[r,b]],[[l,b],[r,t]]]){
      line(g,p,'#dfe7df',.9,[5,6]);
    }
  }
  function chart(g,w,h,it,opts={}){
    const isPad=opts.pad, s=Math.max(5,Math.min(w,h)-22);
    const cx=w/2,cy=h/2;
    grid(g,cx,cy,s);
    if(!it)return;
    const strokes=it.strokes||[], x=it.xy||[];
    const b=bounds(strokes.length?strokes:[x]);
    const scale=s*.78/Math.max(1,b.w,b.h);
    const unit=q=>[cx+(q[0]/1000-.5)*s,cy+(q[1]/1000-.5)*s];
    const screen=isPad?unit:q=>[cx+(q[0]-b.x)*scale,cy+(q[1]-b.y)*scale];
    const wire=Math.max(3.4,s*.016);
    const shape=opts.ref;
    if(shape?.length){
      const info=bounds(shape),sz=s*.78/Math.max(1,info.w,info.h);
      for(const f of shape)line(g,f.map(q=>[cx+(q[0]-info.x)*sz,cy+(q[1]-info.y)*sz]),'#cfdad2',Math.max(9,s*.046));
    }
    if(opts.lift && x.length && it.bounds?.length){
      for(let i=1;i<it.bounds.length;i++){
        line(g,slice(x,it.bounds[i-1][1],it.bounds[i][0]).map(screen),'#8b9e969e',1.45,[4,4]);
      }
    }
    const labels=[];
    strokes.forEach((a,i)=>{
      if(!a.length)return;
      const ink=i===opts.selected?orange:green, p=a.map(screen);
      let part=p;
      if(opts.reveal && it.bounds && it.bounds[i]){
        const [start,end]=it.bounds[i];
        if(opts.at<end){
          line(g,p,'#dfe9df',wire*.85);
          if(opts.at<start)return;
          const t=clamp((opts.at-start)/Math.max(.01,end-start),0,1);
          part=slice(p,0,t*(p.length-1));
        }
      }
      line(g,part,ink,wire);
      const [px,py]=p[0];
      dot(g,px,py,wire*.63,ink,'#fffef8',1.25);
      if(opts.nums){
        const j=Math.min(2,p.length-1), angle=Math.atan2(py-p[j][1],px-p[j][0]);
        let off=clamp(s*.053,12,22);
        const rad=clamp(s*.029,7.5,12.5);
        let best, high=-1e9;
        for(const da of [0,.62,-.62,1.28,-1.28,2,-2,2.8]){
          const xx=clamp(px+off*Math.cos(angle+da),rad+1,w-rad-1);
          const yy=clamp(py+off*Math.sin(angle+da),rad+1,h-rad-1);
          let ok=-Math.abs(da);
          for(const [a1,b1] of labels)if(Math.hypot(a1-xx,b1-yy)<2.07*rad)ok-=8;
          for(const stroke of strokes)for(const q of stroke){
            const [a1,b1]=screen(q);
            if(Math.hypot(a1-xx,b1-yy)<rad+2)ok-=1.1;
          }
          if(ok>high){high=ok;best=[xx,yy,ink,i+1,rad]}
        }
        labels.push(best);
      }
    });
    for(const [xx,yy,col,index,rad] of labels){
      dot(g,xx,yy,rad,'#fffef7f5',col,1.05);
      text(g,index,xx,yy+.35,'bold '+(rad*(index>9?1.05:1.33))+'px Arial',col,'center');
    }
    if(x.length && Number.isFinite(opts.at) && opts.at>=0 && opts.at<x.length){
      const [a1,b1]=screen(point(x,opts.at));
      if(a1>=0&&b1>=0&&a1<w&&b1<h){
        dot(g,a1,b1,8,'#faa4393a','#fff9e5',1.6);
        dot(g,a1,b1,4.4,'#ffae40','#99511b',1.2);
      }
    }
  }
  function camera(el,img,video,turn,points,baseCount,bad,view){
    const {g,w,h}=surface(el);
    if(!video||!w||!h)return null;
    const dw=turn%2?video.height:video.width, dh=turn%2?video.width:video.height;
    const z=Math.min(w/dw,h/dh)*view.zoom;
    const left=w/2-view.cx*dw*z, top=h/2-view.cy*dh*z;
    if(img){
      g.save();
      g.translate(left+dw*z/2,top+dh*z/2);g.rotate(turn*Math.PI/2);
      g.drawImage(img,-video.width*z/2,-video.height*z/2,video.width*z,video.height*z);
      g.restore();
    }
    if(points?.length){
      const displayed=points.map(([x,y])=>[left+(x+.5)*z,top+(y+.5)*z]);
      if(baseCount===2 && points.length>1){
        line(g,displayed.slice(0,2),'#193932b0',3);
        line(g,displayed.slice(0,2),'#ffefbc',1.55,[5,4]);
      }
      displayed.forEach(([x,y],i)=>{
        const c=i>=baseCount?'#407261':bad?'#b94a20':i===0?'#bb4a20':'#155c88';
        const r=8.5;
        dot(g,x,y,r,'#ffffff12','#123729aa',3.1);dot(g,x,y,r,'#ffffff08','#fff',1.65);
        dot(g,x,y,2.3,c,'white',1.15);
        const u=clamp(x+15,12,w-12),v=clamp(y-15,12,h-12);
        if(x<0||y<0||x>w||y>h)return;
        dot(g,u,v,9.4,c,'#faf8ec',1.05);
        text(g,'ABCD'[i],u,v+.25,'bold 12px Arial','#fff','center');
      });
    }
    return {left,top,z,dw,dh};
  }
  const tx=(id,n,w)=>12+(w-24)*id/(n-1);
  function timeline(el,it,at,selected,drag){
    const {g,w,h}=surface(el);
    if(!w||!h||!it)return;
    const n=it.time.length, x=t=>tx(t,n,w);
    const f=(w-24)/(n-1);
    for(let i=0;i<n;i++)if(it.quality[i]<.46){
      g.fillStyle='#e89e625c';g.fillRect(x(i)-.5*f,5,Math.max(f,.8),h-26);
    }
    const maxTicks=Math.max(1,Math.floor(w/105));
    for(let i=0;i<=maxTicks;i++){
      const k=Math.round((n-1)*i/maxTicks);
      line(g,[[x(k),5],[x(k),h-18]],'#e0e7de',.9);
      text(g,it.time[k].toFixed(2)+'s',x(k),h-9,'11px Consolas, monospace',muted,i===0?'left':i===maxTicks?'right':'center');
    }
    function curve(a,c){line(g,a.map((m,i)=>[x(i),44-35*m]),c,1.34)}
    if(it.hasSound)curve(it.audio,'#b48648b5');
    if(it.config.mode==='barrel'||it.config.mode==='calibrated')curve(it.depth,'#70669ca5');
    curve(it.motion,'#337862');
    box(g,12,51,w-24,27,4,'#e9efe6');
    it.bounds.forEach(([u,r],i)=>{
      const a=x(u),b=x(r),ww=b-a,sel=i===selected;
      box(g,a,51,ww,27,3,sel?orange:'#47816e');
      if(ww>21)text(g,i+1,(a+b)/2,65,'bold 12px Arial','#fff','center');
      if(ww>10)for(const dx of [a+3,b-3])line(g,[[dx,59],[dx,70]],'#ffffff9c',1.25);
    });
    if(drag?.type==='new')box(g,x(Math.min(drag.a,drag.b)),51,Math.abs(drag.a-drag.b)*f,27,3,'#da6c2eab');
    if(at>=0&&at<n){
      line(g,[[x(at),5],[x(at),81]],'#18382e',1.4);
      dot(g,x(at),6,4,'#18382e','#fff');
    }
  }
  function sheet(items,name,association=null){
    const cols=Math.min(items.length,4),rows=Math.ceil(items.length/cols);
    const c=document.createElement('canvas'),width=420*cols+72,height=112+504*rows+70;
    c.width=width;c.height=height;
    const g=c.getContext('2d');
    g.fillStyle='#f5f5ef';g.fillRect(0,0,width,height);
    text(g,'拾笔    /    笔迹核对图',40,39,'bold 25px "Microsoft YaHei UI", sans-serif','#173a32');
    text(g,String(name).slice(0,Math.min(91,23*cols)),40,78,'17px "Microsoft YaHei UI", sans-serif',muted);
    items.forEach((it,j)=>{
      const x=40+420*(j%cols),y=107+504*Math.floor(j/cols);
      box(g,x,y,404,488,14,'#fffefa');
      const ch=it.confirmed||it.candidates[0]?.char||'？';
      text(g,(j+1)+'    '+ch,x+21,y+34,'bold 29px "Microsoft YaHei UI", sans-serif',green);
      text(g,(it.confirmed?'已确认  ':'首选  ')+it.strokes.length+' 笔',x+380,y+33,'16px "Microsoft YaHei UI", sans-serif',it.confirmed?green:orange,'right');
      g.save();g.translate(x+32,y+56);chart(g,340,340,it,{nums:true});g.restore();
      const timing=it.time?it.time[0].toFixed(2)+' – '+it.time.at(-1).toFixed(2)+' 秒':'手写测试';
      text(g,timing,x+22,y+416,'16px "Microsoft YaHei UI", sans-serif',muted);
      text(g,it.candidates.slice(0,3).map(q=>q.char+' '+q.score.toFixed(1)).join('    '),x+22,y+455,'bold 19px "Microsoft YaHei UI", sans-serif','#21483c');
    });
    if(association&&items.length%cols&&association.line.length===items.length){
      const left=40+420*(items.length%cols),y=107+504*(rows-1),w=420*(cols-items.length%cols)-16;
      const body='17px "Microsoft YaHei UI", sans-serif',title='bold 32px "SimSun", serif';
      box(g,left,y,w,488,14,'#e4f0e8');
      const x=left+26;
      text(g,'逐字首选',x,y+45,body,muted);
      text(g,items.map(it=>it.candidates[0]?.char||'？').join(' '),x,y+94,title,green);
      line(g,[[x,y+142],[left+w-26,y+142]],'#bbd4c8',1.3);
      text(g,'唐诗联想',x,y+192,body,muted);
      text(g,association.line,x,y+250,'bold 38px "SimSun",serif',green);
      const author=association.author+'《'+association.title+'》';
      text(g,author.length>19?author.slice(0,18)+'…':author,x,y+300,body,green);
      text(g,'逐字候选仅根据笔迹排序。',x,y+391,body,muted);
      text(g,'诗句仅供核对，未自动确认。',x,y+424,body,muted);
    }
    text(g,'数值为字形相似度，不能作为正确概率。',40,height-39,'16px "Microsoft YaHei UI", sans-serif',muted);
    return c;
  }
  return {clamp,point,slice,path,surface,chart,camera,timeline,sheet,tx};
})();

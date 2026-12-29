const kf= data.kalman;
let stream='relative', interval='stable';
function fusion(){
 const choices=[['relative','相对偏差'],['joint','关节角'],['scene','全局相机'],['wrist','腕部相机'],['live','插入仿真']];
 const actual=stream==='live',s=actual?kf.sim:kf.synthetic[stream];
 const range=actual?[0,s.raw.length]:({stable:[0,60],moving:[60,120],jump:[118,180],all:[0,200]})[interval];
 const [start,end]=range,unit=s.unit;
 const series=[['raw','原始观测','var(--muted)'],['filtered','滤波估计','var(--teal)']];
 if(!actual)series.unshift(['truth','已知真值','var(--accent)']);
 const values=series.flatMap(([k])=>s[k].slice(start,end).filter(num));
 const min=Math.min(...values),max=Math.max(...values),span=Math.max(.0001,max-min);
 const X=i=>76+838*(i-start)/(end-start-1),Y=v=>20+(max-v)*202/span;
 const d=unit==='°'?4:3;
 let svg='<svg viewBox="0 0 940 263" class="chart" role="img" aria-label="观测和滤波时序">';
 for(let i=0;i<5;i++){
  const v=max-span*i/4,y=Y(v);
  svg+='<line class="hr" x1="76" x2="914" y1="'+y+'" y2="'+y+'"/><text class="axis" x="67" y="'+(y+4)+'" text-anchor="end">'+fmt(v,d)+'</text>';
 }
 for(let i=0;i<7;i++){
   const n=Math.round(start+(end-start-1)*i/6);
   svg+='<text class="axis" x="'+X(n)+'" y="245" text-anchor="middle">'+n+'</text>';
 }
 for(const [k,label,color] of series){
  let path='',fresh=true;
  for(let i=start;i<end;i++){
   const v=s[k][i];
   if(!num(v)){fresh=true;continue}
   path+=(fresh?'M':'L')+X(i)+','+Y(v)+' ';fresh=false
  }
  svg+='<path d="'+path+'" stroke="'+color+'" stroke-width="'+(k==='filtered'?2.5:1.3)+'" stroke-linejoin="round" fill="none" '+(k==='truth'?'stroke-dasharray="4 3"':'')+'/>';
 }
 for(let i=start;i<end;i++){
   if(!num(s.filtered[i]))svg+='<circle cx="'+X(i)+'" cy="'+Y(s.raw[i])+'" r="5" fill="var(--card)" stroke="#ce7106" stroke-width="2"/>';
   svg+='<rect x="'+(X(i)-420/(end-start))+'" y="10" width="'+840/(end-start)+'" height="218" fill="transparent"><title>样本 '+i+'　'+series.map(([k,label])=>label+' '+fmt(s[k][i],d)).join('　')+'</title></rect>'
 }
 svg+='</svg>';
 const key=interval==='moving'?['moving_raw','moving_kf']:['raw_rms','kalman_rms'];
 let caption=actual?'单次插入仿真，共 '+s.raw.length+' 次双标记测量。横轴按曝光顺序排列，纵轴为长边偏差。没有独立实物真值。':interval==='jump'||interval==='all'?'第 132 帧加入孤立尖峰。除关节角外，第 156 帧改变真实目标。橙圈表示未采纳，曲线断开，不用预测补作实测。':
  (interval==='stable'?'静止':'匀速段')+'均方根误差　'+fmt(s[key[0]],d)+' → '+fmt(s[key[1]],d)+' '+unit+'　·　'+(interval==='stable'?'取前 60 帧':'取第 70–117 帧，避开启停边界');
 const h=kf.history;
 $('body').innerHTML='<div class="page stack"><div class="row"><div><h1>卡尔曼滤波复盘</h1><small>独立离线对照　·　不发送设备指令</small></div><div class="actions" id="streams">'+buttons(choices,stream,'stream')+'</div></div>'+
 '<div class="card"><div class="row"><h2>'+choices.find(x=>x[0]===stream)[1]+'　<small>'+unit+' · '+(actual?'仿真记录':'合成信号 · 25 Hz')+'</small></h2><div class="actions" id="intervals">'+(actual?'':buttons([['stable','静止'],['moving','移动'],['jump','跳变'],['all','整段']],interval,'part'))+'</div></div>'+
 '<div class="h sub">'+series.map(([k,l,c])=>'<span style="color:'+c+'">━ '+l+'</span>').join('　')+'</div>'+svg+'<div class="note">'+caption+'</div></div>'+
 '<div class="score"><div class="card"><h2>历史关节反馈</h2><strong>'+kf.encoder.reduce((a,e)=>a+e.samples,0).toLocaleString('en-US')+'</strong>6 份历史采样，滤波估计与编码器角度最大差 '+fmt(Math.max(...kf.encoder.map(e=>e.max_delta_deg)),4)+'°。此差值不能代表实物精度。</div>'+
 '<div class="card"><h2>旧日志中的位置跳变</h2><strong>'+h.jumps+' / '+h.near_static+'</strong>在间隔小于 300 ms、各轴变化不超过 0.05° 的观测对中，'+h.jumps+' 对位置差超过 2 mm。目标也可能真实移动。</div></div>'+
 '<div class="card"><h2>放行依据</h2><p class="sub">短暂遮挡用黄色标记，最长 90 ms，不作为接触依据。仅在孔外使用同向、同一曝光的误差修正。保持原始入孔、力矩、就位和松爪检查。历史基础运动验收仍未通过。</p></div></div>';
 $('streams').querySelectorAll('button').forEach(b=>b.onclick=()=>{stream=b.dataset.stream;fusion()});
 $('intervals').querySelectorAll('button').forEach(b=>b.onclick=()=>{interval=b.dataset.part;fusion()});
}

#ifndef CALIB17_WEB_UI_H
#define CALIB17_WEB_UI_H

#include <pgmspace.h>

static const char PAGE_HTML[] PROGMEM = R"rawliteral(<!DOCTYPE html>
<html lang="vi"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calib17 — Hiệu chỉnh 17DOF</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#101418;color:#e6edf3}
 header{position:sticky;top:0;background:#161b22;padding:10px 14px;border-bottom:1px solid #2d333b;z-index:9}
 .status{font:12px monospace;color:#8b949e}
 h1{font-size:18px;margin:0}
 .wrap{max-width:920px;margin:0 auto;padding:12px}
 .card{background:#161b22;border:1px solid #2d333b;border-radius:8px;padding:10px;margin-bottom:10px}
 .card h2{font-size:14px;margin:0 0 8px}
 table{width:100%;border-collapse:collapse}
 td{padding:4px 6px;vertical-align:middle;border-bottom:1px solid #21262d}
 th{font-size:11px;color:#8b949e;text-align:left}
 .sci{color:#7ee787;font:11px monospace}
 .vn{color:#d2a8ff;font-size:12px;font-weight:600}
 input[type=range]{width:100%}
 .btn{margin:2px;padding:4px 8px;border:1px solid #333;border-radius:5px;background:#21262d;color:#e6edf3;cursor:pointer;font-size:12px;user-select:none}
 .btn:hover{background:#30363d}
 .btn.warn{background:#462a1a;border-color:#7a4a1f}
 .btn.danger{background:#5c1a1a;border-color:#8a2a2a}
 .pulse{font:12px monospace;color:#79c0ff}
 .hmx{font:11px monospace;color:#8b949e;white-space:nowrap}
 textarea{width:100%;height:180px;background:#0d1117;color:#7ee787;font:11px monospace;border:1px solid #2d333b;border-radius:5px}
 .kv{color:#8b949e;font-size:13px}
 .box input{background:#0d1117;border:1px solid #2d333b;color:#e6edf3;padding:3px 6px;border-radius:4px;width:70px;text-align:center}
 #toast{position:fixed;bottom:10px;left:50%;transform:translateX(-50%);background:#1f6feb;color:#fff;padding:6px 14px;border-radius:20px;display:none;font-size:13px;z-index:10}
 .ok{color:#7ee787}
 .no{color:#f85149}
</style></head><body>
<header>
 <h1>Calib17 — ESP32-S3 · 17DOF</h1>
 <div class="status" id="st-status">đang nạp…</div>
</header>
<div class="wrap">
 <div class="card"><h2>Chung</h2>
  <span class="btn" onclick="doSave()">SAVE (NVS)</span>
  <span class="btn" onclick="doReset()">RESET tất cả</span>
  <span class="btn" onclick="doExport()">EXPORT JSON</span>
  <span class="btn" onclick="toggleCam()">Bật/Tắt Live Cam</span>
  <span class="btn" onclick="window.open('/api/cam/snapshot','_blank')">Chụp ảnh tĩnh</span>
  <span style="float:right" class="kv">AP: <b id="st-ip">?</b> · client: <b id="st-cli">?</b></span>
 </div>

 <div class="card" id="cam-card" style="display:none;text-align:center"><h2>Camera trực tiếp (OV3660 Stream :81/stream)</h2>
  <img id="cam-live" src="" style="max-width:100%;max-height:280px;border:1px solid #2d333b;border-radius:6px;background:#000">
 </div>

 <div class="card"><h2>Khớp (PCA9685 + LEDC trực tiếp)</h2>
  <div style="margin-bottom:8px">
   <span class="btn" onclick="adjustAllServos('plus10_home')">+10° · 16 servo từ HOME</span>
   <span class="btn" onclick="adjustAllServos('minus10_current')">−10° · 16 servo từ vị trí hiện tại</span>
  </div>
  <table id="tbl"></table>
 </div>

 <div class="card box"><h2>Sweep tự động</h2>
  Kênh <input inputmode="numeric" id="sw-ch" value="0"> · Đến <input inputmode="numeric" id="sw-to" value="600">
  · Bước <input inputmode="numeric" id="sw-step" value="5"> · Giữ (ms) <input inputmode="numeric" id="sw-hold" value="120">
  <span class="btn" onclick="doSweep()">RUN</span> <span class="btn danger" onclick="stopSweep()">STOP</span>
 </div>

 <div class="card box"><h2>Động tác (giữ robot trên giá đỡ)</h2>
  Tham số <input inputmode="decimal" id="mo-param" value="" placeholder="mặc định"> · Nghỉ (ms) <input inputmode="numeric" id="mo-rest" value="1500">
  <div class="kv">Wave/Bow/Squat: thời gian (s) · Walk: quãng đường (m) · Turn: góc (độ). Mỗi động tác tự về HOME trước/sau và nghỉ giữa các lệnh.</div>
  <span class="btn" onclick="doMotion('wave')">Vẫy tay phải</span>
  <span class="btn" onclick="doMotion('wave_left')">Vẫy tay trái</span>
  <span class="btn" onclick="doMotion('bow')">Cúi chào</span>
  <span class="btn" onclick="doMotion('squat')">Squat</span>
  <span class="btn" onclick="doMotion('walk')">Đi bộ</span>
  <span class="btn" onclick="doMotion('turn_left')">Quay trái</span>
  <span class="btn" onclick="doMotion('turn_right')">Quay phải</span>
  <span class="btn" onclick="doMotion('home')">Về HOME</span>
  <span class="btn danger" onclick="stopSweep()">STOP</span>
 </div>

 <div class="card"><h2>Pose-test IMU (MPU6050)</h2>
  <div id="imuz" class="kv">đang đọc…</div>
  <div style="font-size:12px;color:#8b949e;margin-top:6px">
   Đặt robot trên sàn phẳng. MPU nằm ngang trong thân, mặt LED quay xuống → đứng yên thì <b>az ≈ -1 g</b>.
   Nghiêng về trước/sau (pitch), trái/phải (roll) để kiểm tra dấu từng trục. Ghi lại trục nào là "forward" cho PID sau này.
  </div>
 </div>

 <div class="card box"><h2>Cân bằng MPU (Pitch PID @ 50Hz)</h2>
  <div id="bal-st" class="kv">trạng thái: OFF</div>
  <div style="margin:6px 0">
   Kp <input inputmode="decimal" id="b-kp" value="0.014">
   Ki <input inputmode="decimal" id="b-ki" value="0.002">
   Kd <input inputmode="decimal" id="b-kd" value="0.0012">
   Target° <input inputmode="decimal" id="b-tgt" value="0.0">
  </div>
  <div style="margin:6px 0">
   Cổ chân <input inputmode="decimal" id="b-aw" value="1.0">
   Hông <input inputmode="decimal" id="b-hw" value="0.5">
   Chiều <input inputmode="numeric" id="b-dir" value="-1">
  </div>
  <span class="btn" onclick="setBal(true)">BẬT CÂN BẰNG</span>
  <span class="btn danger" onclick="setBal(false)">TẮT</span>
  <span class="btn warn" onclick="zeroPitch()">Zero Pitch</span>
  <span class="btn" onclick="applyBal()">Áp dụng PID</span>
 </div>

 <div class="card box"><h2>Walk CPG / Residual RL v9 (Deep-Crouch + Virtual Encoder, 50Hz)</h2>
  <div id="walk-st" class="kv">walk: idle</div>
  <div style="margin:6px 0">
   vx <input inputmode="decimal" id="w-vx" value="0.10" style="width:58px">
   vy <input inputmode="decimal" id="w-vy" value="0.00" style="width:58px">
   wz <input inputmode="decimal" id="w-wz" value="0.00" style="width:58px">
   <span class="btn" style="background:#1d6f42;color:#fff" onclick="walkStart(true)">CHẠY RL WALK (v9)</span>
   <span class="btn" onclick="walkStart(false)">CHẠY CPG WALK</span>
   <span class="btn danger" onclick="walkStop()">STOP &amp; Đứng lên HOME</span>
  </div>
  <div style="margin:6px 0">
   <span class="btn" onclick="rlQuick(0.00,0.00,0.00)">RL Đứng (0)</span>
   <span class="btn" onclick="rlQuick(0.10,0.00,0.00)">RL Tiến (0.10)</span>
   <span class="btn" onclick="rlQuick(0.05,0.00,0.25)">RL Rẽ Trái</span>
   <span class="btn" onclick="rlQuick(0.05,0.00,-0.25)">RL Rẽ Phải</span>
  </div>
  <div style="margin:6px 0">
   <span class="btn warn" onclick="poseTest('crouch')">1. Test Khuỵu</span>
   <span class="btn" onclick="poseTest('lean_left')">2. Nghiêng Trái</span>
   <span class="btn" onclick="poseTest('lift_right')">3. Nhấc Phải</span>
   <span class="btn" onclick="poseTest('lean_right')">4. Nghiêng Phải</span>
   <span class="btn" onclick="poseTest('lift_left')">5. Nhấc Trái</span>
  </div>
  <div style="margin:6px 0">
   crouch_trim (rad) <input inputmode="decimal" id="w-trim" value="0.0" style="width:70px">
   <span class="btn" onclick="applyWalkCfg()">Áp dụng trim</span>
   <span class="btn" onclick="flipImu('roll')">Đảo IMU Roll</span>
   <span class="btn" onclick="flipImu('pitch')">Đảo IMU Pitch</span>
   <span class="kv">IMU dir: R=<b id="w-imu-r">+1</b> P=<b id="w-imu-p">+1</b></span>
  </div>
  <div class="kv" style="margin:4px 0">Đảo dấu phần cứng từng khớp chân (joint_dir, áp dụng cho RL/pose-test):</div>
  <div id="joint-dir-row" style="line-height:2">
   <span class="btn" onclick="flipJoint(0)">0 ankle_roll_l <b id="jd0">+1</b></span>
   <span class="btn" onclick="flipJoint(1)">1 ankle_roll_r <b id="jd1">+1</b></span>
   <span class="btn" onclick="flipJoint(2)">2 ankle_pitch_l <b id="jd2">-1</b></span>
   <span class="btn" onclick="flipJoint(3)">3 ankle_pitch_r <b id="jd3">+1</b></span>
   <span class="btn" onclick="flipJoint(4)">4 knee_l <b id="jd4">+1</b></span>
   <span class="btn" onclick="flipJoint(5)">5 knee_r <b id="jd5">+1</b></span>
   <span class="btn" onclick="flipJoint(6)">6 hip_pitch_l <b id="jd6">+1</b></span>
   <span class="btn" onclick="flipJoint(7)">7 hip_pitch_r <b id="jd7">+1</b></span>
   <span class="btn" onclick="flipJoint(8)">8 shoulder_l <b id="jd8">+1</b></span>
   <span class="btn" onclick="flipJoint(9)">9 shoulder_r <b id="jd9">+1</b></span>
   <span class="btn" onclick="flipJoint(14)">14 hip_yaw_l <b id="jd14">+1</b></span>
   <span class="btn" onclick="flipJoint(15)">15 hip_yaw_r <b id="jd15">+1</b></span>
  </div>
  <div class="kv" style="margin-top:6px;color:#f0c36a">Lưu ý: test trên giá đỡ/treo chân. "Nghiêng trái" = đổ trọng tâm sang chân trái. Nếu khớp nào đi ngược, bấm nút đảo dấu khớp đó rồi test lại.</div>
 </div>

 <div class="card"><h2>EXPORT JSON (dán vào features/configs/calib/robot17_calib.json)</h2>
  <textarea id="expout" placeholder="bấm EXPORT JSON…"></textarea><br>
  <span class="btn" onclick="copyExp()">Copy</span>
 </div>
</div>
<div id="toast"></div>

<script>
let state=null, draggingCh=-1;

const $=id=>document.getElementById(id);
const toast=m=>{let t=$('toast');t.textContent=m;t.style.display='block';setTimeout(()=>t.style.display='none',1500)};
const post=async(url,obj)=>{try{let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj||{})});return await r.json()}catch(e){return{}}};

function renderTable(){
 let h='<tr><th>Kênh</th><th>Khớp</th><th>Góc (0-180)</th><th>pulse cur→tgt</th><th>home/min/max</th><th>Thao tác</th></tr>';
 for(let i=0;i<state.channels.length;i++){
  const c=state.channels[i];
  h+='<tr id="row-'+c.ch+'">'
    +'<td>'+c.ch+'</td>'
    +'<td><span class="vn">'+c.vn+'</span><br><span class="sci">'+c.name+'</span></td>'
    +'<td style="min-width:140px"><input type="range" min="0" max="180" value="'+c.angle+'" data-ch="'+c.ch
    +'" oninput="sliderMove(this)" onblur="endDrag()" onmouseup="endDrag()" ontouchend="endDrag()"></td>'
    +'<td class="pulse">'+c.pulse_cur+' → '+c.pulse_target+'</td>'
    +'<td class="hmx">H '+c.home+' · M '+c.min+' · X '+c.max+'</td>'
    +'<td nowrap>'
    +'<span class="btn" onclick="nudge('+c.ch+',-10)">-10</span>'
    +'<span class="btn" onclick="nudge('+c.ch+',-1)">-1</span>'
    +'<span class="btn" onclick="goHome('+c.ch+')">HOME</span>'
    +'<span class="btn warn" onclick="mark('+c.ch+',\'home\')">Ghi HOME</span>'
    +'<span class="btn warn" onclick="mark('+c.ch+',\'min\')">MIN</span>'
    +'<span class="btn warn" onclick="mark('+c.ch+',\'max\')">MAX</span>'
    +'<span class="btn" onclick="nudge('+c.ch+',1)">+1</span>'
    +'<span class="btn" onclick="nudge('+c.ch+',10)">+10</span>'
    +'</td></tr>';
 }
 $('tbl').innerHTML=h;
}

function updateRows(){
 for(let i=0;i<state.channels.length;i++){
  const c=state.channels[i], row=$('row-'+c.ch);
  if(!row)continue;
  const sl=row.querySelector('input[type=range]');
  if(draggingCh!==c.ch && sl){ sl.value=c.angle; }
  row.querySelector('.pulse').innerHTML=c.pulse_cur+' → '+c.pulse_target;
  row.querySelector('.hmx').innerHTML='H '+c.home+' · M '+c.min+' · X '+c.max;
 }
}

function sliderMove(el){
 draggingCh=parseInt(el.dataset.ch,10);
 const angle=parseInt(el.value,10);
 state.channels[draggingCh].angle=angle;
 state.channels[draggingCh].pulse_target=Math.round(150+(angle/180)*(600-150));
 post('/api/servo',{ch:draggingCh,angle:angle});
}
function endDrag(){draggingCh=-1}
function nudge(ch,dp){
 const tgt=Math.max(80,Math.min(720,(state.channels[ch]?.pulse_target||0)+dp));
 state.channels[ch].pulse_target=tgt; state.channels[ch].angle=Math.round((tgt-150)/(600-150)*180);
 updateRows(); post('/api/servo',{ch:ch,pulse:tgt});
}
function goHome(ch){post('/api/servo',{ch:ch,pulse:state.channels[ch].home})}
async function adjustAllServos(action){
 const r=await post('/api/servo/group',{action:action});
 toast(r.ok?'đã gửi lệnh cho 16 servo':'không chạy: '+(r.err||'lỗi'));
}
function mark(ch,edge){post('/api/mark',{ch:ch,edge:edge}).then(()=>toast('đã ghi '+edge+' kênh '+ch))}
function stopSweep(){post('/api/stop').then(()=>toast('STOP sweep'))}
async function doSweep(){
 const ch=parseInt($('sw-ch').value||0), to=parseInt($('sw-to').value||600),
       step=parseInt($('sw-step').value||5), hold=parseInt($('sw-hold').value||120);
 await post('/api/sweep',{ch:ch,to:to,step:step,hold:hold});
 toast('sweep kênh '+ch+' → '+to);
}
async function doMotion(name){
 const r=await post('/api/motion',{name:name,param:parseFloat($('mo-param').value||0),rest:parseInt($('mo-rest').value||1500)});
 toast(r.ok?'chạy '+name:'không chạy: '+(r.err||'lỗi'));
}
function doSave(){post('/api/save').then(()=>toast('đã lưu NVS'))}
function doReset(){if(confirm('Reset toàn bộ calibration?'))post('/api/reset').then(()=>toast('đã reset'))}
async function doExport(){let r=await fetch('/api/export');$('expout').value=await r.text();toast('đã export')}
function copyExp(){const t=$('expout');t.select();document.execCommand('copy');toast('đã copy')}
let camShown=false;
function toggleCam(){
 camShown=!camShown;
 $('cam-card').style.display=camShown?'block':'none';
 $('cam-live').src=camShown?(location.protocol+'//'+location.hostname+':81/stream?t='+Date.now()):'';
}
function balPayload(en){
 const o={kp:parseFloat($('b-kp').value||0),ki:parseFloat($('b-ki').value||0),kd:parseFloat($('b-kd').value||0),
  target:parseFloat($('b-tgt').value||0),ankle_w:parseFloat($('b-aw').value||1),hip_w:parseFloat($('b-hw').value||0.5),
  dir:parseInt($('b-dir').value||-1,10)};
 if(en!==undefined)o.enabled=en;
 return o;
}
function setBal(en){post('/api/balance',balPayload(en)).then(()=>toast(en?'BẬT cân bằng Pitch':'TẮT cân bằng'))}
function applyBal(){post('/api/balance',balPayload()).then(()=>toast('đã cập nhật PID'))}
function zeroPitch(){post('/api/balance',{zero_pitch:true}).then(()=>toast('đã đặt Target = Pitch hiện tại'))}

async function walkStart(useRl){
 const vx=parseFloat($('w-vx').value||0);
 const vy=parseFloat($('w-vy').value||0);
 const wz=parseFloat($('w-wz').value||0);
 const r=await post('/api/walk',{action:'start',vx:vx,vy:vy,wz:wz,use_rl:!!useRl});
 toast(r.ok?(useRl?'Đang chạy RL WALK (v9)':'Đang chạy CPG WALK'):('Lỗi walk: '+(r.err||'lỗi')));
}
async function rlQuick(vx,vy,wz){
 $('w-vx').value=vx.toFixed(2);
 $('w-vy').value=vy.toFixed(2);
 $('w-wz').value=wz.toFixed(2);
 await walkStart(true);
}
async function poseTest(pose){
 const r=await post('/api/walk',{action:'pose_test',pose:pose});
 toast(r.ok?('Pose test: '+pose):('Pose lỗi: '+(r.err||'lỗi')));
}
async function walkStop(){
 const r=await post('/api/walk',{action:'stop'});
 toast(r.ok?'Đã STOP walk/pose':'STOP lỗi');
}
async function applyWalkCfg(){
 const trim=parseFloat($('w-trim').value||0);
 const r=await post('/api/walk',{action:'config',crouch_trim:trim});
 toast(r.ok?('Đã áp dụng crouch_trim='+trim.toFixed(2)):'Lỗi config');
}
async function flipImu(axis){
 const payload={action:'config'};
 if(axis==='roll'){
  const cur=parseInt(($('w-imu-r').textContent||'1'),10);
  payload.imu_roll_dir = (cur>=0)?-1:1;
 } else {
  const cur=parseInt(($('w-imu-p').textContent||'1'),10);
  payload.imu_pitch_dir = (cur>=0)?-1:1;
 }
 const r=await post('/api/walk',payload);
 toast(r.ok?('Đã đảo IMU '+axis):'Lỗi đảo IMU');
}
async function flipJoint(idx){
 const r=await post('/api/walk',{action:'config',flip_joint:idx});
 toast(r.ok?('Đảo dấu khớp '+idx):('Lỗi đảo khớp: '+(r.err||'')));
}

const yn=b=>b?'<span class="ok">●</span>':'<span class="no">●</span>';

async function refresh(){
 try{
  let r=await fetch('/api/state'); state=await r.json();
  $('st-ip').textContent=state.wifi.ap_ip;
  $('st-cli').textContent=state.wifi.clients;
  const s=state.status;
  $('st-status').innerHTML='PCA '+yn(s.pca)+' MPU '+yn(s.mpu)+' CAM '+yn(s.cam)+' KILL '+yn(!s.kill)
   +' · calib '+(s.cal_loaded?'NVS':'default')+' · sweep '+(s.sweep?'RUN':'nghỉ')+' · motion '+s.motion;
  if(state.balance){
   const b=state.balance;
   $('bal-st').innerHTML=(b.enabled?(b.fall_cutoff?'<span class="no">FALL CUTOFF</span>':'<span class="ok">ACTIVE</span>'):'OFF')
    +' · pitch '+b.pitch.toFixed(2)+'° · err '+b.error.toFixed(2)+'° · out '+b.output_deg.toFixed(2)+'°';
  }
  if(state.walk){
   const w=state.walk;
   const mode = !w.active ? 'idle' : (w.pose_test ? ('POSE TEST: '+w.pose) : (w.use_rl ? 'RL WALK' : 'CPG WALK'));
   $('walk-st').innerHTML='walk: <b>'+mode+'</b> · active '+(w.active?'YES':'NO')+' · phase '+(w.phase||0).toFixed(2)
    +' · crouch_trim '+(w.crouch_trim||0).toFixed(2)+' rad';
   if(document.activeElement!==$('w-trim')) $('w-trim').value=(w.crouch_trim||0).toFixed(2);
   $('w-imu-r').textContent=(w.imu_roll_dir>=0?'+1':'-1');
   $('w-imu-p').textContent=(w.imu_pitch_dir>=0?'+1':'-1');
   if(w.joint_dir){
    const ids=[0,1,2,3,4,5,6,7,8,9,14,15];
    for(const id of ids){
     const el=$('jd'+id);
     if(el && w.joint_dir[id]!==undefined) el.textContent=(w.joint_dir[id]>=0?'+1':'-1');
    }
   }
  }
  if(!$('tbl').rows.length) renderTable(); else updateRows();
 }catch(e){}
}

async function refreshIMU(){
 try{
  let r=await fetch('/api/imu'); let d=await r.json();
  $('imuz').innerHTML='ax '+d.ax.toFixed(2)+' · ay '+d.ay.toFixed(2)+' · az <b>'+d.az.toFixed(2)+'</b> g'
   +'<br>roll '+d.roll.toFixed(1)+'° · pitch '+d.pitch.toFixed(1)+'°'
   +(d.ok?' · <span class="ok">MPU OK</span>':' · <span class="no">MPU KHÔNG THẤY</span>');
 }catch(e){}
}
setInterval(refresh,400);
setInterval(refreshIMU,300);
refresh(); refreshIMU();
</script>
</body></html>)rawliteral";

#endif  // CALIB17_WEB_UI_H

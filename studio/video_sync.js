// The server owns all analysis and graphics. Present an HTML5 video, transmit
// its frame clock, and acknowledge the first paint of each inference result.
export function connect(token) {
  const video = document.querySelector('.stage video');
  const overlay = document.querySelector('.tracking');
  const pitch = document.querySelector('.pitch');
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', {alpha:false});
  let socket, g=0, lost=0, previous, jump=false, cancel, capture=false, network, busy=false;
  const send = data => {
    if (socket?.readyState === 1) socket.send(JSON.stringify({g,...data}));
  };
  function open() {
    const ws = socket = new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/sync/${token}`);
    ws.onclose = e => {if (e.code!==1008 && video.isConnected) setTimeout(open,800)};
    ws.onmessage = e => {
      const frame = JSON.parse(e.data);
      if (frame.g!==g || (video.seeking && !video.paused)) return;
      overlay.innerHTML = frame.overlay;
      pitch.innerHTML = frame.pitch;
      if (frame.serial) requestAnimationFrame(()=>send({g:frame.g,ack:frame.serial,delay:performance.now()-frame.stamp}));
    };
  }
  function post(meta,blob) {
    if (meta.g!==g || !blob || socket.readyState!==1 || socket.bufferedAmount>150000) {lost++;return}
    const header = new TextEncoder().encode(JSON.stringify(meta));
    const size = new DataView(new ArrayBuffer(4));
    size.setUint32(0,header.length,true);
    socket.send(new Blob([size,header,blob]));
  }
  function frame(now,m) {
    video.requestVideoFrameCallback(frame);
    if (!g || !video.videoWidth || video.seeking ||
        (video.paused && Math.abs(video.currentTime-m.mediaTime)>.09)) return;
    if (previous && m.presentedFrames>previous+1) lost+=m.presentedFrames-previous-1;
    previous=m.presentedFrames;
    const data={g,t:m.mediaTime,s:m.presentationTime||now,w:video.videoWidth,h:video.videoHeight,
                play:!video.paused,d:video.duration,jump,lost};
    jump=false;
    if (!capture) return send(data);
    if (network) {
      data.s=network.stamp;
      data.lost+=network.lost;
      return post(data,network.blob);
    }
    if (busy) {lost++;return}
    busy=true;
    const scale=Math.min(1,1280/data.w,800/data.h);
    canvas.width=data.w=Math.round(scale*data.w);
    canvas.height=data.h=Math.round(scale*data.h);
    ctx.drawImage(video,0,0,data.w,data.h);
    canvas.toBlob(b=>{busy=false;post(data,b)},'image/jpeg',.87);
  }
  for (const state of ['playing','pause','ended','seeking']) video.addEventListener(state,()=>{
    if (state==='seeking') jump=true;
    send({state});
  });
  // Paused seeks can finish without a new presentation callback in Chromium.
  video.addEventListener('seeked',()=>{
    if (!capture && video.paused && g && video.videoWidth && jump) {
      send({t:video.currentTime,s:performance.now(),w:video.videoWidth,h:video.videoHeight,
            d:video.duration,play:false,jump:true,present:false,lost});
      jump=false;
    }
  });
  video.addEventListener('error',()=>{if (video.hasAttribute('src')) send({error:'Lecture vidéo impossible.'})});
  video.addEventListener('click',e=>send({point:[e.offsetX/video.clientWidth,e.offsetY/video.clientHeight]}));
  video.requestVideoFrameCallback(frame);
  function stop() {
    cancel?.abort();
    video.srcObject?.getTracks().forEach(t=>t.stop());
    video.srcObject=null;
    video.removeAttribute('src');
    video.load();
    network=null;
    overlay.replaceChildren();
    pitch.replaceChildren();
  }
  window.addEventListener('pagehide',stop);
  open();
  return async ({op,value,source,url,id,at,play,rate}) => {
    try {
      if (op==='load') {
        stop();
        g=id; lost=0; previous=null; jump=false;
        cancel=new AbortController();
        const signal=cancel.signal;
        video.muted=true;
        capture=!!source;
        if (source) {
          const media=source==='network'?
            await mjpeg(url,signal,frame=>network=frame,send):
            await (source==='window'?navigator.mediaDevices.getDisplayMedia({video:true}):
              navigator.mediaDevices.getUserMedia({video:true}));
          if (signal.aborted) return media.getTracks().forEach(t=>t.stop());
          media.getVideoTracks()[0].onended=()=>send({state:'ended'});
          video.srcObject=media;
        } else {
          video.src=url;
          if (at) video.currentTime=at;
        }
        video.playbackRate=rate||1;
        if (play) await video.play();
      }
      if (op==='stop') {g=0;stop()}
      if (op==='play') await video.play();
      if (op==='pause') video.pause();
      if (op==='seek') video.currentTime=value;
      if (op==='offset') video.currentTime=Math.max(0,Math.min(video.duration-.001,video.currentTime+value));
      if (op==='rate') video.playbackRate=value;
      if (op==='full') {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.querySelector('.player').requestFullscreen();
      }
    } catch(e) {
      if (e.name!=='AbortError') send({error:e.name==='NotAllowedError'?'Accès à la source refusé.':'Source ou commande vidéo indisponible.'});
    }
  };
}

// Keep MJPEG in the browser to preserve CORS and match the displayed JPEG to
// its source timestamp. Decode at most one image plus one waiting replacement.
async function mjpeg(address,signal,update,send) {
  const url=new URL(address,location.href);
  if (!['http:','https:'].includes(url.protocol)||url.username||url.password) throw Error();
  const result=await fetch(url,{signal,credentials:'omit',cache:'no-store',referrerPolicy:'no-referrer'});
  if (!result.ok) throw Error();
  const reader=result.body.getReader(),decoder=new TextDecoder();
  const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');
  let stream,resolve,waiting,busy=false,lost=0;
  const ready=new Promise(r=>resolve=r);
  async function render() {
    busy=true;
    while (waiting&&!signal.aborted) {
      const item=waiting; waiting=null;
      const bmp=await createImageBitmap(item.blob);
      if (!stream) {
        canvas.width=bmp.width;canvas.height=bmp.height;
        stream=canvas.captureStream(0);resolve(stream);
      }
      ctx.drawImage(bmp,0,0);bmp.close();
      update({...item,lost});stream.getVideoTracks()[0].requestFrame();
    }
    busy=false;
  }
  async function read() {
    let buf=new Uint8Array(),start=-1,i=0;
    while (!signal.aborted) {
      const {value,done}=await reader.read();
      if (done||buf.length+value.length>5000000) throw Error();
      const bytes=new Uint8Array(buf.length+value.length);
      bytes.set(buf);bytes.set(value,buf.length);buf=bytes;
      while (i+1<buf.length) {
        if (buf[i]===255&&buf[i+1]===216) start=i;
        if (start>=0&&buf[i]===255&&buf[i+1]===217) {
          const stamp=/X-Onze-Time:\s*([\d.]+)/i.exec(decoder.decode(buf.subarray(0,Math.min(start,1024))));
          if (waiting) lost++;
          waiting={blob:new Blob([buf.subarray(start,i+2)],{type:'image/jpeg'}),
            stamp:stamp&&url.origin===location.origin?Number(stamp[1])-performance.timeOrigin:performance.now()};
          if (!busy) render().catch(()=>reader.cancel());
          buf=buf.slice(i+2);i=0;start=-1;
        } else i++;
      }
    }
  }
  read().catch(()=>{if (!signal.aborted) send({error:'Flux MJPEG interrompu. Vérifiez la source et les autorisations CORS.'})});
  return ready;
}

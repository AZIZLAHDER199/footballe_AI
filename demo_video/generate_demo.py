"""Record ONZE's real, private studio with Playwright and finish a silent 1080p demo with FFmpeg.

From the existing football_analysis environment: python generate_demo.py
The approved studio must already be running on 127.0.0.1:8766 with the validated
wide, TV and campus replay entries. This script never starts an analysis, changes
the compute preference, runs live detection, or sends an asset to a cloud service.
Completed shots are cached outside demo_video for local editing or resuming.
Use --render to reuse the recorded browser frames. --retake NAME replaces just one shot.
"""
from __future__ import annotations
import argparse,base64,bisect,contextlib,hashlib,html,json,math,os,re,subprocess,sys,time
from pathlib import Path
from datetime import datetime
from fractions import Fraction
from playwright.sync_api import sync_playwright

OUT=Path(__file__).resolve().parent
PROJECT=OUT.parent
QA=PROJECT/'outputs'/'phase0-local-8766'
ROOT=QA/'local'
WORK=QA/'demo-takes'
WORK.mkdir(parents=True,exist_ok=True)
BASE='http://127.0.0.1:8766'
REPO='github.com/AZIZLAHDER199/footballe_AI'
CHROME=Path(os.environ.get('CHROME',r'C:\Program Files\Google\Chrome\Application\chrome.exe'))
FPS=30
W,H=1440,720
VIDEO=OUT/'ONZE_Demonstration.mp4'
SRT=OUT/'subtitles_en.srt'
def read(p):return Path(p).read_text(encoding='utf-8')
def load(p):return json.loads(read(p))
def save(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=1),encoding='utf-8')
def stamp():return datetime.now().strftime('%H:%M:%S')
def log(*a):print(stamp(),*a,flush=True)
def app_data(path):
    assert path.startswith('/') and '://' not in path
    r=page.request.get(BASE+path,timeout=12000)
    if not r.ok:raise RuntimeError((path,r.status))
    return r.json()
def tid(k):return page.get_by_test_id(k)
def wait(s):page.wait_for_timeout(round(s*1000))
def visible(k,ms=9500):tid(k).wait_for(state='visible',timeout=ms)
def gone(k):tid(k).wait_for(state='hidden',timeout=9500)
def vid(expr,arg=None):return tid('video').evaluate('(v,a)=>'+expr,arg)
def until(expr,ms=12000):page.wait_for_function(expr,timeout=ms)
def seek(t):
    vid('{v.pause();v.currentTime=a}',t)
    until("()=>{const v=document.querySelector('.stage video');return !v.seeking&&v.readyState>=2&&Math.abs(v.currentTime-"+str(t)+")<.12}")
    wait(.38)
def start():
    vid('v.play()')
def pause():vid('v.pause()')
def scroll(y,seconds=.66,container=None):
    el=page.locator(container or 'html').first
    el.evaluate("""(el,a)=>{let s=el.scrollTop, end=a[0]<0?el.scrollHeight:Math.min(a[0],el.scrollHeight-el.clientHeight);
    let z=performance.now();function step(n){let f=Math.min(1,(n-z)/a[1]);el.scrollTop=s+(end-s)*(.5-.5*Math.cos(Math.PI*f));if(f<1)requestAnimationFrame(step)}requestAnimationFrame(step)}""",[y,seconds*1000])
    wait(seconds+.1)
def top():page.evaluate('window.scrollTo(0,0)');wait(.1)
def pointer_init():
    # A capture-only cursor mirrors the real Playwright pointer. The app DOM and its
    # real data remain the source of every control, label, number and overlay.
    page.evaluate("""()=>{if(document.getElementById('pointer-demo'))return;
    const el=document.createElement('div');el.id='pointer-demo';el.setAttribute('aria-hidden','true');
    el.style.cssText='position:fixed;left:0;top:0;pointer-events:none;z-index:2147483600;opacity:0;transform:translate(-80px,-80px);transition:opacity .14s;will-change:transform;width:0;height:0;';
    el.innerHTML='<div style="position:absolute;left:-16px;top:-16px;width:32px;height:32px;border:1.4px solid #35efbd98;border-radius:50%;background:#20dea724"></div><svg width="25" height="29" viewBox="0 0 25 29" style="position:absolute;left:-3px;top:-3px;filter:drop-shadow(0 1px 2px #0009)"><path d="M3 3 L3.6 23 L9.5 17.8 L13.8 26.2 L18 24.1 L13.7 15.9 L21.7 15.7 Z" fill="#fff" stroke="#0a1720" stroke-width="1.55" stroke-linejoin="round"/></svg>';
    document.body.appendChild(el);let x=-60,y=-60;
    window.demoMove=(u,v,d)=>{el.getAnimations().filter(a=>a.id=='move').forEach(a=>a.cancel());
      const from='translate('+x+'px,'+y+'px)',to='translate('+u+'px,'+v+'px)';
      if(el.style.opacity=='0'){el.style.transform=to;el.style.opacity='1'}else if(d){let a=el.animate([{transform:from},{transform:to}],{duration:d,easing:'cubic-bezier(.36,0,.21,1)'});a.id='move'}
      el.style.transform=to;x=u;y=v;};
    window.addEventListener('pointerdown',()=>el.firstChild.animate([{transform:'scale(.56)',opacity:.95,background:'#34f4b99c'},{transform:'scale(1.55)',opacity:0}],{duration:420,easing:'ease-out'}),true);
    }""")
def hide():
    page.evaluate("()=>{const e=document.getElementById('pointer-demo');if(e)e.style.opacity='0'}")
    page.mouse.move(6,H-6)
def move(x,y,d=.41):
    x,y=max(2,min(W-3,x)),max(2,min(H-3,y))
    page.evaluate("a=>window.demoMove(...a)",[x,y,d*1000])
    wait(d)
    page.mouse.move(x,y)
    wait(.065)
def aim(loc,fx=.5,fy=.5,d=.43):
    if isinstance(loc,str):loc=tid(loc)
    loc.wait_for(state="visible",timeout=9000)
    box=loc.bounding_box()
    if box['y']<0 or box['y']+box['height']>H:
        loc.scroll_into_view_if_needed();wait(.15);box=loc.bounding_box()
    x=box['x']+box['width']*fx
    y=box['y']+box['height']*fy
    move(x,y,d)
    return x,y
def click(loc,fx=.5,fy=.5,d=.42,after=.29):
    x,y=aim(loc,fx,fy,d)
    page.mouse.down();wait(.075);page.mouse.up()
    wait(after)
def close_panel():
    click('close',after=.38);gone('panel-title')
def pick(k,txt,d=.35):
    click(k,d=d)
    item=page.locator('.q-menu .q-item').filter(has_text=txt).first
    click(item,d=.42,after=.43)
def reset_ui():
    if tid('panel-title').is_visible():tid('close').click();gone('panel-title')
    if page.locator('.q-menu').count():page.keyboard.press('Escape');wait(.35)
    if tid('ruler').is_visible():tid('review').click();wait(.3)
    pause()
    tid('nav-studio').click()
    tid('reset').click()
    top();hide();wait(.22)
def select_match(label,key):
    reset_ui()
    if not vid("v.currentSrc.endsWith(a)",'/api/match/'+key+'/media'):
        pick('library',label,.15)
    until("""()=>{const v=document.querySelector('.stage video');return v.readyState>=2&&v.currentSrc.endsWith('/api/match/"""+key+"""/media')}""")
    hide();pause();top();wait(.32)
def backend_clock():return time.time()
# CDP sends the actual composited browser surface. Its presentation timestamps,
# rather than the timing of Python writes, drive the 30 fps output.
class Camera:
    def __init__(self,p):
        self.p=p
        self.cdp=p.context.new_cdp_session(p)
        self.cdp.on('Page.screencastFrame',self.frame)
        self.on=False
        self.frames=[]
    def frame(self,msg):
        if not self.on:return
        try:self.cdp.send('Page.screencastFrameAck',{'sessionId':msg['sessionId']})
        except Exception:
            if self.on:raise
            return
        if not self.on:return
        ts=msg['metadata'].get('timestamp',backend_clock())
        if self.frames and ts-self.frames[-1][0]<.021:return
        data=base64.b64decode(msg['data'])
        f='%06d.jpg'%(len(self.frames)+1)
        (self.folder/f).write_bytes(data)
        self.frames.append((ts,f))
    def begin(self,name):
        self.folder=WORK/name
        self.folder.mkdir(exist_ok=True)
        self.frames=[]
        self.cues=[]
        self.p.bring_to_front()
        self.p.wait_for_timeout(120)
        self.p.screenshot(path=self.folder/'000000.jpg',type='jpeg',quality=96,timeout=15000)
        self.frames.append((backend_clock(),'000000.jpg'))
        self.on=True
        self.cdp.send('Page.startScreencast',{'format':'jpeg','quality':94,'maxWidth':1920,'maxHeight':960,'everyNthFrame':1})
        self.p.wait_for_timeout(120)
    @contextlib.contextmanager
    def cue(self,seconds,words,section=None):
        before=backend_clock()
        yield
        # Cut loading gaps outside the scene, and time only the demonstrated action.
        left=seconds-(backend_clock()-before)
        if left>0:self.p.wait_for_timeout(round(left*1000))
        end=backend_clock()
        if end-before>max(14,seconds*2.6):raise RuntimeError("Capture interrupted. Resume at this shot.")
        self.cues.append(dict(s=round(seconds*FPS),a=before,b=end,text=words,section=section or self.section))
    def finish(self,name):
        self.p.wait_for_timeout(110)
        self.on=False
        self.cdp.send('Page.stopScreencast')
        self.on=False
        self.p.wait_for_timeout(130)
        self.frames.sort()
        ts=[t for t,f in self.frames]
        timeline=[]
        for cue in self.cues:
            for i in range(cue['s']):
                t=cue['a']+(cue['b']-cue['a'])*(i+.5)/cue['s']
                timeline.append(self.frames[max(0,bisect.bisect_right(ts,t)-1)][1])
        if len(self.frames)<2:raise RuntimeError('Empty browser capture')
        save(self.folder/'shot.json',dict(name=name,frames=timeline,cues=self.cues))
        log(name,'saved',round(len(timeline)/FPS,2),'s,',len(set(timeline)),'distinct browser frames')
    def abort(self):
        if self.on:
            try:self.cdp.send('Page.stopScreencast')
            except Exception:pass
            self.on=False
def shot(name,section,fn,p=None):
    if (WORK/name/'shot.json').exists() and args.retake!=name:return
    log('Recording',name)
    p=p or page
    camera=main_camera if p==page else Camera(p)
    camera.section=section
    try:fn(camera,name)
    except BaseException:
        camera.abort()
        try:p.screenshot(path=WORK/(name+'-interruption.png'))
        except Exception:pass
        raise
    if p!=page:camera.cdp.detach()
def first_screen(p):
    p.goto(BASE+'/',wait_until='domcontentloaded',timeout=55000)
    p.locator('.tracking [data-player]').first.wait_for(state='attached',timeout=55000)
    p.evaluate("document.fonts.ready.then(()=>true)")
    pointer_init()
    hide()
    wait(.45)
def card(c,name):
    ending=name=='finish'
    mark=(PROJECT/'studio'/'onze.svg').read_text(encoding='utf8')
    icon='data:image/svg+xml;base64,'+base64.b64encode(mark.encode()).decode()
    info=REPO if ending else 'Football video analysis'
    template="""<!doctype html><meta charset="utf-8"><style>
    *{box-sizing:border-box}body{margin:0;height:100vh;background:radial-gradient(ellipse at 75% 70%,#07332f 0%,#0a1d21 33%,#081016 72%);overflow:hidden;color:#f6f9fb;font-family:'Segoe UI',sans-serif}
    .field{position:absolute;inset:0;opacity:.34}.field svg{height:100%;width:100%}
    .centre{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;align-items:center}
    .logo{display:flex;align-items:center;gap:32px}
    .logo img{width:118px;height:118px}.type{font-family:'Arial Black','Segoe UI',sans-serif;font-weight:1000;font-size:126px;transform:skewX(-10deg);letter-spacing:-8px;line-height:.96;padding-right:15px}
    .foot{font-weight:650;letter-spacing:8px;color:#2ae5ad;margin-top:26px;font-size:19px}
    .rule{height:2px;width:58px;margin:36px auto 29px;background:#2be4ad}
    .info{font-size:36px;font-weight:500;letter-spacing:-.5px}
    .corner{position:absolute;inset:46px;border:1px solid #4d9f8e23;border-radius:22px}
    </style><div class=field><svg viewBox="0 0 1440 720" fill="none" stroke="#42c5a4" stroke-width="1.5">
    <g opacity=".5" transform="translate(1140 360) rotate(-16)"><path d="M-64 -800V800M220 -440V440H-620V-440Z"/><circle r="183" cx="-64"/><circle r="7" cx="-64" fill="#42c5a4"/>
    <path d="M220 -252H-10V252H220M220 -121H145V121H220M-10 -93A129 129 0 0 0 -10 93"/><circle cx="65" r="4" fill="#42c5a4"/></g>
    <g opacity=".55" transform="translate(-168 358) rotate(-16)"><circle r="456"/><circle r="380"/><circle r="284"/><path d="M220 -500V500M0 0H510"/></g></svg></div>
    <div class=corner></div><div class=centre><div class=logo><img src="ICON"><div class=type>ONZE</div></div>
    <div class=foot>FOOTBALL AI</div><div class=rule></div><div class=info>INFO</div></div>"""
    c.p.set_content(template.replace('ICON',icon).replace('INFO',html.escape(info)),wait_until="load")
    c.p.evaluate('document.fonts.ready.then(()=>true)')
    c.begin(name)
    with c.cue(5 if ending else 3.4,('Find the source code and setup guide on GitHub.' if ending else 'From match footage to a coaching report.' )):
        c.p.evaluate("""()=>{let e=document.querySelector('.field');e.animate([{transform:'scale(1.02) translateX(-1%)'},{transform:'scale(1.12) translateX(2%)'}],{duration:5700,fill:'forwards'});
        document.querySelector('.centre').animate([{opacity:0,transform:'translateY(14px)'},{opacity:1,transform:'translateY(0)'}],{duration:640,easing:'ease-out',fill:'forwards'})}""")
    c.finish(name)


def home(c,n):
    select_match('Plan large','clean')
    seek(1.4)
    c.begin(n)
    with c.cue(5,'ONZE pairs match footage with player tracks and a tactical map.'):
        click('play',d=.23);hide()
    with c.cue(4.6,'Choose a match from the library. The side panel follows the play.'):
        click('play');click('library',fx=.76)
        wait(1.45);page.keyboard.press('Escape');wait(.36);hide()
    c.finish(n)
def importing(c,n):
    select_match('Plan large','clean')
    seek(6.4)
    preference=app_data('/api/device')['mode']
    already=load(QA/'evidence'/'upload.json')['key']
    c.begin(n)
    with c.cue(4.8,'Import an MP4 from this computer or choose a section of a YouTube video.'):
        click('import',d=.25,after=.46);visible('panel-title')
        aim(page.locator('[data-testid="upload"] .q-uploader__header'),.68)
        wait(.85);aim('youtube',.78);hide()
    with c.cue(4.6,'Select TV for a moving broadcast camera or fixed for a static view.'):
        click('import-mode',fx=.8)
        wait(1.6)
        click(page.locator('.q-menu .q-item').filter(has_text='Diffusion TV').first)
    with c.cue(4.8,'Choose a detector, then select the match file to import.'):
        click('import-model',fx=.8)
        wait(.8)
        click(page.locator('.q-menu .q-item').filter(has_text='précision').first)
        up=tid('upload').locator('.q-uploader__header')
        aim(up,.91);wait(.38)
        if preference=='colab' and app_data('/api/device')['mode']=='colab':
            # A local, byte-identical file copy. Google Colab mode stops at the consent prompt.
            # No consent or analysis buttons are clicked.
            before={j['key'] for j in app_data('/api/library')['jobs']}
            tid('upload').locator('input[type=file]').first.set_input_files(str(ROOT/'sample'/'sample_30s.mp4'))
            visible('choose-cpu',22000)
            added=[j for j in app_data('/api/library')['jobs'] if j['key'] not in before and j['label']=='sample_30s.mp4']
            if added:save(WORK/'recorded-import.json',added)
        else:
            tid('choose-'+already).click()
            visible('choose-cpu')
        hide()
    with c.cue(4.8,'Continue on the CPU, or review the consent request for Google Colab.','COMPUTE'):
        aim("choose-cpu",.76);wait(1.05);aim("colab-warning",.86);wait(.6);hide()
    c.finish(n)
    close_panel()
def computing(c,n):
    reset_ui();seek(8.6)
    c.begin(n)
    with c.cue(4.8,'The device panel checks for a local NVIDIA GPU. This PC has none.'):
        click('device',d=.2,after=.45);visible('device-status')
        aim('device-test',.82)
        wait(.9);hide()
    with c.cue(5,'Select automatic mode, local GPU, CPU or Google Colab for future imports.'):
        click('device-mode',fx=.72)
        wait(.4)
        for t in ('GPU local','CPU','Google Colab'):
            aim(page.locator('.q-menu .q-item').filter(has_text=t).first,.4,d=.32)
            wait(.28)
        page.keyboard.press('Escape');wait(.4);hide()
    c.finish(n)
    close_panel()
def tracking(c,n):
    select_match('Plan large','clean');seek(.12)
    c.begin(n)
    with c.cue(5.4,'Detection boxes locate people. Track numbers follow them as they move.'):
        scroll(-1)
        click('layer-boxes')
        click('layer-trails')
        hide();wait(.5)
        scroll(0)
        start()
    with c.cue(4.6,'Blue and orange separate the teams. The yellow labels mark referees.'):
        wait(3.9);pause()
    with c.cue(5.2,'The source is 25 fps. ONZE analyzed five frames per second of footage.'):
        scroll(-1)
        start()
        aim('fps',.78);wait(.8);aim('input-fps',.7);wait(.55);hide()
    c.finish(n);pause()
def ball(c,n):
    select_match('Plan large','clean');seek(14)
    c.begin(n)
    with c.cue(5.4,'A solid ring marks an observed ball. A dashed ring marks a projection.'):
        move(666,318,.28);wait(1.55);hide();seek(15);wait(.8)
    with c.cue(4.7,'Pitch calibration maps the players from the camera view onto the minimap.'):
        start();wait(.8)
        aim('pitch',.65,.44);wait(.35);hide()
    with c.cue(4.6,'Trails show movement. The heatmap shows where players have clustered.'):
        scroll(-1);click('layer-trails');click('layer-heat');hide();scroll(0)
    c.finish(n);pause()
def geometry(c,n):
    select_match('Plan large','clean');seek(5.8)
    c.begin(n)
    with c.cue(5.1,'For a fixed camera, match at least five pitch landmarks to the video.'):
        click('calibrate',d=.28,after=.4)
        visible('landmarks')
        aim('landmarks',.50,.055)
        wait(.7);aim('landmarks',.19,.22);wait(.48);hide()
    c.finish(n)
    tid('cancel-geometry').click()
def roster(c,n):
    select_match('Plan large','clean');seek(6.4)
    row=next(r for r in app_data('/api/match/clean/frames/0') if r['t']==6.4)
    who=min([r for r in row['people'] if r['safe'] and r['class']=='player'],key=lambda r:abs(r['bbox'][0]-930)+abs(r['bbox'][1]-500))
    x,y,r,b=who['bbox']
    c.begin(n)
    with c.cue(5.4,'Click a player to link a name and shirt number to one continuous track segment.'):
        click('video',(x+r)/3840,(y+b)/2160,d=.27,after=.48)
        visible('name')
        aim('name',.65);wait(.35);aim('number',.55);hide()
    with c.cue(5.2,'The roster lists time on screen, measured distance and zones visited.'):
        click('all-players');visible('scope');wait(.4)
        table=page.locator('tbody').first
        aim(table,.49,.33);wait(.6);aim(table,.84,.45);hide()
    c.finish(n)
    close_panel()
def tactics(c,n):
    select_match('Plan large','clean');seek(7.8)
    c.begin(n)
    with c.cue(5.3,'The tactics board compares team width, depth and compactness.'):
        click('nav-tactics',d=.26,after=.45)
        visible('tactical-pitch');aim('tactical-pitch',.61,.47);wait(.45);hide()
    with c.cue(4.8,'Switch from cumulative density to current positions and isolate one team.'):
        pick('map-mode','Positions instantanées')
        pick('map-team','Équipe A')
        hide()
    with c.cue(5.5,'Shot Study uses separate annotated examples to review direction and uncertainty.','SHOT STUDY'):
        click('open-study',after=.45);visible('shot-replay')
        click('shot-replay');hide();wait(1.25);click('shot-freeze');hide()
    c.finish(n)
    close_panel()
def quality(c,n):
    select_match('Plan large','clean');seek(8.4)
    c.begin(n)
    with c.cue(4.7,'Quality shows the detector, visible players and calibration status.'):
        click('tab-quality',d=.22);visible('quality-model');start();hide();wait(2.7);pause()
    with c.cue(4.7,'Football11n did not pass its checks, so live mode uses YOLO11n.'):
        click('nav-model');visible('model-status');wait(1.95);close_panel();hide()
    with c.cue(5.5,'The ball appears in 60% of the 150 samples. ONZE withholds possession estimates.'):
        scroll(-1,.42);click('details',after=.46);visible('panel-title');hide()
    c.finish(n);close_panel()
def review(c,n):
    select_match("Résumé TV",'tv');seek(0)
    c.begin(n)
    with c.cue(4.8,'On TV footage, the shaded sections mark shots excluded from analysis.'):
        click('play',d=.22);hide()
    with c.cue(4.3,'Step five seconds at a time or scrub to the moment you want to review.'):
        click("next");wait(.5);pause();wait(.5)
        click('seek',.49,.47);hide()
        if abs(vid('v.currentTime')-14.7)>.45:seek(14.7)
        wait(.56)
    with c.cue(4.7,'VAR replays the previous ten seconds at half speed.'):
        click('review',after=.22);hide()
        if not tid('ruler').is_visible():
            seek(14.65);wait(.26);tid('review').click()
        visible('ruler',2600)
    with c.cue(5,'Pause and place a reference line. The referee makes the decision.'):
        click('ruler',after=.38)
        if vid('v.currentTime')<7.12:seek(7.45)
        click('video',.57,.55)
        if 'indisponible' in tid('calibration').inner_text():click('video',.57,.76,d=.22)
        hide();wait(.95);click('review',d=.3);hide()
    c.finish(n)
def live(c,n):
    select_match('Plan large','clean');seek(11.4)
    run=load(QA/'evidence'/'live-campus'/'result.json')['metrics']
    key=run['key']
    # Load the previously verified replay, never the live start button.
    c.begin(n)
    with c.cue(5.4,'Live mode accepts a file, device camera, shared window or IP stream.'):
        click('nav-sources',d=.22,after=.4);click('source',.8)
        wait(1.8);page.keyboard.press("Escape");wait(.3);hide()
    with c.cue(5.8,'This saved campus simulation replays the original 25 fps video with its tracks.'):
        row=tid('job-'+key)
        row.evaluate("e=>e.closest('.sheet-body').scrollTo({top:e.closest('.job').offsetTop-140,behavior:'smooth'})")
        wait(.68);click(row,after=.52);gone('panel-title')
        until("""()=>{let v=document.querySelector('video');return v.readyState>=2&&v.duration===600}""")
        seek(.85);start();hide()
    with c.cue(5.8,'The CPU averaged 6.1 detector passes per second, with 103 passes in 16.9 seconds.'):
        wait(.9);pause()
        click('nav-model',after=.36);visible('model-status')
        scroll(-1,.4,'.sheet-body');hide()
    c.finish(n);close_panel()
def reporting(c,n):
    select_match('Plan large','clean');seek(10.8)
    c.begin(n)
    with c.cue(5,'Export the selected time range or the entire video with the visible overlays.'):
        click('export',d=.25,after=.42);visible('clip')
        aim('cut-start',.65);wait(.35);aim('clip',.7);wait(.4);aim('full-film',.7);hide()
    with c.cue(5.1,'Download player positions as CSV, the tactical summary as JSON or the staff report as HTML.'):
        scroll(-1,.56,'.sheet-body')
        aim('download-positions-csv',.72);wait(.45);aim('download-summary-json',.72);wait(.3)
        with page.expect_download(timeout=12000) as pending:
            click('download-rapport-html',.7)
        pending.value.save_as(WORK/'staff-report.html')
        hide()
    c.finish(n)
def report_view(c,n):
    p=c.p
    p.goto((WORK/'staff-report.html').as_uri(),wait_until='load')
    p.evaluate("document.fonts.ready.then(()=>true)")
    c.begin(n)
    with c.cue(5.7,'The report brings tracking quality, heatmaps and individual statistics together.'):
        p.wait_for_timeout(1300)
        p.evaluate("""()=>{let start=performance.now();function scroll(t){let f=Math.min(1,(t-start)/3050);
        window.scrollTo(0,(.5-.5*Math.cos(f*Math.PI))*Math.min(905,document.documentElement.scrollHeight-innerHeight));
        if(f<1)requestAnimationFrame(scroll)}requestAnimationFrame(scroll)}""")
    c.finish(n)
PLAN=[('intro','ONZE',card),('home','STUDIO',home),('import','IMPORT',importing),('compute','COMPUTE',computing),
      ('tracks','TRACKING',tracking),('ball','BALL & MAP',ball),('calibration','CALIBRATION',geometry),('roster','ROSTER',roster),('tactics','TACTICS',tactics),
      ('quality','QUALITY',quality),('replay','REPLAY',review),('live','LIVE MODE',live),('export','EXPORT',reporting),
      ('staff','STAFF REPORT',report_view),('finish','GITHUB',card)]
def record():
    global page,main_camera
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=str(CHROME),headless=True,args=['--disable-background-networking','--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows','--autoplay-policy=no-user-gesture-required','--disable-sync','--hide-scrollbars','--force-color-profile=srgb'])
        ctx=browser.new_context(viewport={'width':W,'height':H},device_scale_factor=1920/W,locale='fr-FR',accept_downloads=True)
        page=ctx.new_page()
        page.set_default_timeout(11000)
        main_camera=Camera(page)
        try:
            first_screen(page)
            for n,section,func in PLAN:
                if args.only and n not in args.only:continue
                if (WORK/n/'shot.json').exists() and args.retake!=n:continue
                if func in (card,report_view):
                    special=ctx.new_page()
                    try:shot(n,section,func,special)
                    finally:special.close()
                    page.bring_to_front()
                else:shot(n,section,func)
        finally:browser.close()
def options():
    parser=argparse.ArgumentParser(description='Capture and edit the ONZE walkthrough on the private instance only.')
    parser.add_argument('--only',nargs='+',choices=[p[0] for p in PLAN])
    parser.add_argument('--retake',choices=[p[0] for p in PLAN])
    parser.add_argument('--capture-only',action='store_true')
    parser.add_argument('--render',action='store_true')
    return parser.parse_args()


def srt_time(f):
    ms=round(f*1000/FPS);s,ms=divmod(ms,1000);m,s=divmod(s,60)
    return f'{m//60:02}:{m%60:02}:{s:02},{ms:03}'
def ass_time(f):
    ticks=round(f*100/FPS);s,cs=divmod(ticks,100);m,s=divmod(s,60)
    return f'{m//60}:{m%60:02}:{s:02}.{cs:02}'
def subtitle_lines(words):
    # Balance the two lines at the intended display width, using the installed UI font.
    from PIL import ImageFont
    font=ImageFont.truetype(str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/'seguisb.ttf'),36)
    if font.getlength(words)<1460:return words
    candidates=[]
    for i,ch in enumerate(words):
        if ch!=' ':continue
        l,r=words[:i],words[i+1:]
        a,b=font.getlength(l),font.getlength(r)
        if max(a,b)>1450:continue
        candidates.append((abs(a-b)-(270 if l.endswith(('.',',',';')) else 0),l+'\n'+r))
    return min(candidates)[1] if candidates else words
def editorial():
    stack=[];subtitles=[];boundary=[];chapters=[]
    for n,s,fn in PLAN:
        part=load(WORK/n/'shot.json')
        a=len(stack)
        if a:boundary.append(a)
        start=a
        for cue in part['cues']:
            end=start+cue['s']
            subtitles.append((start,end,subtitle_lines(cue['text'])))
            sec=cue['section']
            if not chapters or chapters[-1][2]!=sec:chapters.append([start,end,sec])
            else:chapters[-1][1]=end
            start=end
        stack.extend(WORK/n/f for f in part['frames'])
        assert start==len(stack)
    size=len(stack)
    assert size<=180*FPS and len(subtitles)>0
    srt=''.join(f'{i}\n{srt_time(a)} --> {srt_time(b)}\n{words}\n\n' for i,(a,b,words) in enumerate(subtitles,1))
    (WORK/'subtitles_en.srt').write_text(srt,encoding='utf-8')
    script=['''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
WrapStyle: 2
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Text,Segoe UI Semibold,44,&H00F9F8F5,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
Style: Label,Segoe UI,30,&H00F4F4F2,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,0,0,4,0,0,0,1
Style: Section,Segoe UI Semibold,21,&H00AFE52A,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,1.5,0,1,0,0,4,0,0,0,1
Style: Art,Segoe UI,26,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text''']
    def event(layer,a,b,style,txt):
        script.append(f'Dialogue: {layer},{ass_time(a)},{ass_time(b)},{style},,0,0,0,,{txt}')
    def art(layer,a,b,placement,color,drawing):
        event(layer,a,b,'Art','{'+placement+'\\bord0\\shad0\\1c&H'+color+'&\\p1}'+drawing+'{\\p0}')
    def box(layer,a,b,placement,color,w,h):
        art(layer,a,b,placement,color,f'm 0 0 l {w} 0 {w} {h} 0 {h} 0 0')
    box(1,0,size,r'\pos(0,960)','34271D',1920,3)
    box(2,0,size,r'\move(-1920,960,0,960)','AAE227',1920,3)
    box(2,0,size,r'\pos(299,991)','44362C',2,61)
    for i,(a,b,sec) in enumerate(chapters,1):
        event(3,a,b,'Section',r'{\pos(51,1001)\fad(125,100)}'+f'ONZE   /   {i:02d}')
        event(3,a,b,'Label',r'{\pos(50,1037)\fad(125,100)}'+sec)
    for a,b,txt in subtitles:
        event(3,a,b,'Text',r'{\pos(350,1019)\fad(105,95)\q2}'+txt.replace('\n',r'\N'))
    # Brief dips to the interface background separate shots. The subtitle rail stays in place.
    for f in boundary:box(5,f-5,f+7,r'\pos(0,0)\fad(165,230)','130E0A',1920,960)
    box(6,0,10,r'\pos(0,0)\fad(0,320)','100B08',1920,1080)
    box(6,size-13,size,r'\pos(0,0)\fad(380,0)','100B08',1920,1080)
    (WORK/'edit.ass').write_text('\n'.join(script)+'\n',encoding='utf-8-sig')
    return stack
def render():
    frames=editorial()
    log('Master',len(frames),'frames',len(frames)/FPS,'seconds')
    cmd=['ffmpeg','-nostdin','-y','-hide_banner','-loglevel','error','-threads','2','-framerate','30','-f','image2pipe','-vcodec','mjpeg','-i','pipe:0',
         '-an','-vf','scale=1920:960:flags=lanczos:in_range=pc:out_range=tv:out_color_matrix=bt709,setsar=1,format=yuv420p,pad=1920:1080:0:0:color=0x0A1017,ass=edit.ass',
         '-r','30','-fps_mode','cfr','-c:v','libx264','-threads','4','-preset','veryfast','-crf','16','-profile:v','high','-level:v','4.1','-pix_fmt','yuv420p',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart','-metadata','title=ONZE | Football AI',
         '-metadata','comment=Screen recording of ONZE Studio. Campus replay uses SoccerTrack v2 by Atom Scott and colleagues (2025), CC BY 4.0. https://atomscott.github.io/SoccerTrack-v2/  https://creativecommons.org/licenses/by/4.0/',
         'onze-master.mp4']
    proc=subprocess.Popen(cmd,cwd=WORK,stdin=subprocess.PIPE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    old=None
    try:
        for index,p in enumerate(frames):
            if p!=old:jpeg=p.read_bytes();old=p
            proc.stdin.write(jpeg)
            if index and index%900==0:log('Rendered',index//FPS,'seconds')
    finally:
        proc.stdin.close()
        result=proc.wait()
    if result:raise RuntimeError('FFmpeg failed: '+str(result))
    film=WORK/'onze-master.mp4'
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,pix_fmt','-of','json',str(film)]))
    assert len(data['streams'])==1
    s=data['streams'][0]
    assert (s['codec_type'],s['codec_name'],s['width'],s['height'])==('video','h264',1920,1080)
    assert Fraction(s['r_frame_rate'])==Fraction(s['avg_frame_rate'])==30
    assert int(s['nb_frames'])==len(frames) and abs(float(s['duration'])-len(frames)/FPS)<.002
    save(WORK/'final-check.json',data)
    film.replace(VIDEO)
    (WORK/'subtitles_en.srt').replace(SRT)
    log(VIDEO,s)
if __name__=='__main__':
    args=options()
    if not args.render:record()
    if not args.capture_only and not args.only:render()

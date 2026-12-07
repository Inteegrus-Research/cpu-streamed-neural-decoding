#!/usr/bin/env python3
from __future__ import annotations
import argparse
import socket
import struct
import time
from collections import deque
from pathlib import Path
import numpy as np
import pygame
from phase8_protocol import is_done, is_reset, unpack_neural, unpack_pred, unpack_truth

DT=0.02
BG=(5,8,14); PANEL=(10,15,24); BORDER=(37,52,74); GRID=(25,38,55); WHITE=(239,244,250); MUTED=(129,150,178)
CYAN=(65,225,255); ORANGE=(255,171,75); GREEN=(92,241,153); RED=(255,86,102); PURPLE=(179,127,255)

def corr(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    if len(a)<5:return np.nan
    a=a-a.mean(); b=b-b.mean(); d=np.sqrt((a*a).sum()*(b*b).sum())
    return float((a*b).sum()/d) if d>1e-12 else np.nan

def r2(y,p):
    if len(y)<5:return np.nan
    ss=np.sum((y-p)**2); st=np.sum((y-y.mean(axis=0,keepdims=True))**2)
    return float(1-ss/st) if st>1e-12 else np.nan

def txt(s,t,xy,f,c=WHITE): s.blit(f.render(str(t),True,c),xy)
def panel(s,r): pygame.draw.rect(s,PANEL,r,border_radius=18); pygame.draw.rect(s,BORDER,r,1,border_radius=18)
def glow(s,p,c,r=8):
    x,y=map(int,p)
    for rr,a in ((24,18),(17,32),(11,58)):
        q=pygame.Surface((rr*2+2,rr*2+2),pygame.SRCALPHA); pygame.draw.circle(q,(*c,a),(rr+1,rr+1),rr); s.blit(q,(x-rr-1,y-rr-1))
    pygame.draw.circle(s,c,(x,y),r); pygame.draw.circle(s,WHITE,(x,y),max(2,r//3))
def trail(s,pts,c):
    pts=list(pts)
    if len(pts)<2:return
    for i in range(1,len(pts)):
        a=i/(len(pts)-1); cc=tuple(int(v*(.2+.8*a)) for v in c); w=1 if a<.3 else (2 if a<.75 else 4); pygame.draw.line(s,cc,pts[i-1],pts[i],w)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--truth-port',type=int,default=5007); ap.add_argument('--pred-port',type=int,default=5006); ap.add_argument('--neural-port',type=int,default=5008)
    ap.add_argument('--video',type=Path,default=Path('results/phase8/phase8_neural_stream_demo.mp4')); ap.add_argument('--record',action='store_true'); ap.add_argument('--fullscreen',action='store_true'); ap.add_argument('--auto-exit',type=float,default=2.5)
    args=ap.parse_args()

    socks={}
    for name,port in [('truth',args.truth_port),('pred',args.pred_port),('neural',args.neural_port)]:
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.bind(('127.0.0.1',port)); s.setblocking(False); socks[name]=s

    pygame.init(); flags=pygame.FULLSCREEN if args.fullscreen else pygame.RESIZABLE; screen=pygame.display.set_mode((0,0),flags) if args.fullscreen else pygame.display.set_mode((1600,900),flags); pygame.display.set_caption('Real-Time Neural Decoder — Phase 8')
    clock=pygame.time.Clock(); F={k:pygame.font.SysFont('DejaVu Sans',n,bold=b) for k,n,b in [('title',31,True),('h',17,True),('metric',29,True),('small',13,False),('tiny',11,False)]}

    truth,pred={},{}; neural_latest=np.zeros(21,np.float32); neural_hist=deque(maxlen=95); matched=set()
    tv=deque(maxlen=450); pv=deque(maxlen=450); tp=deque(maxlen=450); pp=deque(maxlen=450); latency=deque(maxlen=3000)
    true_pos=np.zeros(2); pred_pos=np.zeros(2); packet_count=0; duplicate_count=0; last_replay=None; segment=1; done_truth=done_pred=False; done_at=None
    video=None; record_acc=0.0; fullscreen=args.fullscreen; segment_samples=0

    def reset_visual():
        nonlocal true_pos,pred_pos,tv,pv,tp,pp,neural_hist,matched,segment_samples,segment
        true_pos=np.zeros(2); pred_pos=np.zeros(2); tv.clear(); pv.clear(); tp.clear(); pp.clear(); neural_hist.clear(); matched.clear(); segment_samples=0; segment+=1

    def open_video():
        nonlocal video
        if not args.record or video is not None:return
        try:
            import cv2
            args.video.parent.mkdir(parents=True,exist_ok=True); fourcc=cv2.VideoWriter_fourcc(*'mp4v'); video=cv2.VideoWriter(str(args.video),fourcc,30.0,(screen.get_width(),screen.get_height()))
            if not video.isOpened(): video.release(); video=None
        except Exception: video=None
    open_video()

    running=True; view_center=np.zeros(2); view_span=60.0
    while running:
        frame_dt=clock.tick(60)/1000.0; record_acc+=frame_dt
        for e in pygame.event.get():
            if e.type==pygame.QUIT: running=False
            elif e.type==pygame.KEYDOWN:
                if e.key==pygame.K_ESCAPE: running=False
                elif e.key==pygame.K_F11:
                    fullscreen=not fullscreen
                    if fullscreen: screen=pygame.display.set_mode((0,0),pygame.FULLSCREEN)
                    else: screen=pygame.display.set_mode((1600,900),pygame.RESIZABLE)
                    if video is not None: video.release(); video=None
                    open_video()

        for key,sock in socks.items():
            while True:
                try:data,_=sock.recvfrom(65535)
                except BlockingIOError:break
                try:
                    if is_done(data):
                        if key=='truth':done_truth=True
                        if key=='pred':done_pred=True
                        continue
                    if is_reset(data):
                        if key=='truth': reset_visual()
                        truth.clear(); pred.clear()
                        continue
                    if key=='truth':
                        seq,src,_,vx,vy=unpack_truth(data); truth[seq]=(vx,vy,src)
                    elif key=='pred':
                        seq,src,_,_,inf,total,vx,vy=unpack_pred(data); pred[seq]=(inf,total,vx,vy,src); latency.append(total); packet_count+=1
                        if last_replay is not None and seq<=last_replay: duplicate_count+=1
                        last_replay=seq
                    else:
                        _,_,_,counts=unpack_neural(data); neural_latest=counts; neural_hist.append(np.log1p(np.maximum(counts,0)))
                except (ValueError,struct.error): continue

        # Consume predictions in replay order. Truth is separate from decoder.
        ready=sorted(set(pred).intersection(truth).difference(matched), key=lambda k:k)
        for seq in ready:
            inf,total,vx,vy,_=pred[seq]; tvv=np.array(truth[seq][:2],dtype=float); pvv=np.array([vx,vy],dtype=float)
            true_pos += tvv*DT; pred_pos += pvv*DT; tp.append(true_pos.copy()); pp.append(pred_pos.copy()); tv.append(tvv); pv.append(pvv); matched.add(seq); segment_samples+=1
            truth.pop(seq,None); pred.pop(seq,None)

        if tp:
            arr=np.vstack([np.asarray(tp),np.asarray(pp)]); lo=arr.min(axis=0); hi=arr.max(axis=0); target=(lo+hi)/2; target_span=max(float(np.max(hi-lo))*1.35,30.0); view_center=.93*view_center+.07*target; view_span=.94*view_span+.06*target_span

        sw,sh=screen.get_size(); screen.fill(BG); pygame.draw.rect(screen,(8,12,20),(0,0,sw,82))
        txt(screen,'REAL-TIME NEURAL DECODER',(34,19),F['title']); txt(screen,'TCN-V1  •  DANDI 000404  •  MONKEY J / SESSION 3',(36,56),F['small'],MUTED)
        txt(screen,'● DECODER ONLINE' if packet_count else '○ WAITING',(sw-235,20),F['h'],GREEN if packet_count else ORANGE)
        txt(screen,'SOFTWARE-IN-THE-LOOP  |  50 Hz  |  20 ms',(sw-405,55),F['small'],MUTED)

        margin=28; top=104; bottom=sh-66; leftw=int(sw*.64); tr=pygame.Rect(margin,top,leftw-margin,bottom-top); sx=tr.right+18; sidew=sw-sx-margin; panel(tr and screen,tr) if False else None
        panel(screen,tr); inner=tr.inflate(-36,-36)
        for i in range(1,9):
            x=inner.left+i*inner.width//9; pygame.draw.line(screen,GRID,(x,inner.top),(x,inner.bottom),1)
        for i in range(1,7):
            y=inner.top+i*inner.height//7; pygame.draw.line(screen,GRID,(inner.left,y),(inner.right,y),1)
        pygame.draw.line(screen,GRID,(inner.centerx,inner.top),(inner.centerx,inner.bottom),1); pygame.draw.line(screen,GRID,(inner.left,inner.centery),(inner.right,inner.centery),1)
        def xy(p):return (inner.centerx+int(((p[0]-view_center[0])/view_span)*inner.width*.90),inner.centery-int(((p[1]-view_center[1])/view_span)*inner.height*.90))
        if tp:
            a=[xy(p) for p in tp]; b=[xy(p) for p in pp]; trail(screen,a,CYAN); trail(screen,b,ORANGE); glow(screen,a[-1],CYAN,9); glow(screen,b[-1],ORANGE,8)
        txt(screen,'● TRUE TRAJECTORY',(inner.left+15,inner.top+14),F['small'],CYAN); txt(screen,'● C++ DECODED',(inner.left+190,inner.top+14),F['small'],ORANGE); txt(screen,f'SEGMENT {segment}',(inner.right-95,inner.top+14),F['tiny'],MUTED)

        y=top; h1=178; panel(screen,pygame.Rect(sx,y,sidew,h1)); txt(screen,'RUNTIME',(sx+18,y+16),F['h']); a=np.asarray(lat,dtype=float); p50=np.percentile(a,50) if len(a) else 0; p99=np.percentile(a,99) if len(a) else 0; mx=np.max(a) if len(a) else 0
        txt(screen,f'{p50:6.1f} µs',(sx+18,y+49),F['metric'],CYAN); txt(screen,'P50 end-to-end',(sx+185,y+57),F['small'],MUTED)
        txt(screen,f'{p99:6.1f} µs',(sx+18,y+94),F['metric'],GREEN if p99<20000 else RED); txt(screen,'P99 end-to-end',(sx+185,y+102),F['small'],MUTED)
        txt(screen,f'{mx:6.1f} µs',(sx+18,y+139),F['metric'],GREEN if mx<20000 else RED); txt(screen,'MAX / 20 ms budget',(sx+185,y+147),F['small'],MUTED)

        y+=h1+16; h2=175; panel(screen,pygame.Rect(sx,y,sidew,h2)); txt(screen,'LIVE DECODING',(sx+18,y+16),F['h'])
        if len(tv)>=5:
            yt=np.vstack(tv); yp=np.vstack(pv); rr=np.nanmean([corr(yt[:,0],yp[:,0]),corr(yt[:,1],yp[:,1])]); rr2=r2(yt,yp); rm=np.sqrt(np.mean((yt-yp)**2))
        else:rr=rr2=rm=np.nan
        txt(screen,'—' if not np.isfinite(rr) else f'{rr:.4f}',(sx+18,y+49),F['metric'],GREEN); txt(screen,'velocity r',(sx+180,y+57),F['small'],MUTED)
        txt(screen,'—' if not np.isfinite(rr2) else f'{rr2:.4f}',(sx+18,y+94),F['metric'],CYAN); txt(screen,'velocity R²',(sx+180,y+102),F['small'],MUTED)
        txt(screen,'—' if not np.isfinite(rm) else f'{rm:.5f}',(sx+18,y+139),F['metric'],ORANGE); txt(screen,'RMSE (cm/s)',(sx+180,y+147),F['small'],MUTED)

        y+=h2+16; h3=bottom-y; panel(screen,pygame.Rect(sx,y,sidew,h3)); txt(screen,'NEURAL STREAM  •  21 CHANNELS',(sx+18,y+15),F['h']); hm=screen.get_rect(); hx,hy=sx+18,y+52; hw,hh=sidew-36,max(70,h3-90); rows=21; cols=max(1,len(neural_hist)); cw=max(1,hw//cols); ch=max(2,hh//rows)
        if neural_hist:
            arr=np.asarray(neural_hist).T; vmax=max(float(np.percentile(arr,98)),1.0)
            for r in range(rows):
                for c in range(cols):
                    q=max(0,min(1,float(arr[r,c])/vmax)); col=(int(8+70*q),int(18+175*q),int(34+220*q)); pygame.draw.rect(screen,col,(hx+c*cw,hy+r*ch,max(1,cw-1),max(1,ch-1)))
                if r%4==0:txt(screen,str(r+1),(hx-16,hy+r*ch),F['tiny'],MUTED)
        txt(screen,f'PACKETS {packet_count}',(sx+18,bottom-25),F['small'],MUTED); txt(screen,f'SEGMENT SAMPLES {segment_samples}',(sx+142,bottom-25),F['small'],MUTED); txt(screen,f'DUPLICATES {duplicate_count}',(sx+300,bottom-25),F['small'],RED if duplicate_count else GREEN)

        fy=sh-42; pygame.draw.line(screen,BORDER,(28,fy-12),(sw-28,fy-12),1); txt(screen,'TRUE', (30,fy),F['small'],CYAN); txt(screen,'DECODED',(82,fy),F['small'],ORANGE); txt(screen,'C++ / ONNX Runtime CPU',(180,fy),F['small'],MUTED); txt(screen,'F11 fullscreen  •  ESC exit',(sw-220,fy),F['small'],MUTED)
        pygame.display.flip(); open_video()
        if video is not None and record_acc>=1/30:
            import cv2
            frame=pygame.surfarray.array3d(screen); frame=np.transpose(frame,(1,0,2)); frame=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR); video.write(frame); record_acc=0
        if done_truth and done_pred:
            if done_at is None:done_at=time.monotonic()
            elif time.monotonic()-done_at>=args.auto_exit:running=False

    for s in socks.values():s.close()
    if video is not None:video.release(); print(f'✓ MP4 saved: {args.video}')
    pygame.quit()

if __name__=='__main__': main()

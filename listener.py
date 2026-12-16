"""Listener: local live transcription from microphone, laptop output, or both.
Windows + SoundCard + Faster-Whisper. WAV capture and Whisper run in separate threads.
"""
from __future__ import annotations
import argparse, queue, threading, time, sys, traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np
import soundcard as sc
import soundfile as sf
from faster_whisper import WhisperModel

IN_RATE=48000
OUT_RATE=16000
BLOCK_SECONDS=0.25
BATCH_SECONDS=15
MODEL_DEFAULT='small'
DEVICE='cpu'
COMPUTE='int8'
OUTDIR=Path('recordings')

@dataclass
class Block:
    start: float
    audio: np.ndarray

STOP=object()

def stamp(s):
    n=max(0,int(s)); h,r=divmod(n,3600); m,s=divmod(r,60)
    return f'{h:02}:{m:02}:{s:02}'

def mono(a):
    a=np.asarray(a,dtype=np.float32)
    return a if a.ndim==1 else a.mean(axis=1,dtype=np.float32)

class Resampler:
    def __init__(self):
        # Simple anti-alias FIR decimator 48kHz -> 16kHz, state retained across blocks.
        n=63; x=np.arange(n,dtype=np.float64)-(n-1)/2; cutoff=.45/3
        taps=2*cutoff*np.sinc(2*cutoff*x)*np.hamming(n); taps/=taps.sum()
        self.taps=taps.astype(np.float32); self.hist=np.zeros(n-1,np.float32); self.phase=0
    def process(self,x):
        x=np.asarray(x,dtype=np.float32).reshape(-1)
        z=np.concatenate((self.hist,x)); y=np.convolve(z,self.taps,mode='valid').astype(np.float32)
        self.hist=z[-(len(self.taps)-1):].copy()
        out=y[self.phase::3]; self.phase=(self.phase-len(y))%3
        return np.clip(out,-1,1).astype(np.float32)

def devices():
    print('OUTPUT DEVICES:')
    for x in sc.all_speakers(): print(' -',x.name)
    print('MICROPHONES:')
    for x in sc.all_microphones(include_loopback=False): print(' -',x.name)

def transcribe_worker(q, model, lang, txt, stop, stats):
    pending=[]; count=0; start=None; last_end=None; target=OUT_RATE*BATCH_SECONDS
    while True:
        try: item=q.get(timeout=.4)
        except queue.Empty:
            if stop.is_set(): break
            continue
        if item is STOP: break
        dur=len(item.audio)/OUT_RATE
        if last_end is not None and item.start>last_end+.15:
            if pending:
                run_batch(model,pending,start,lang,txt,stats); pending=[]; count=0; start=None
            txt.write(f'[{stamp(last_end)}–{stamp(item.start)}] [LIVE TRANSCRIPTION GAP]\n'); txt.flush()
        if start is None: start=item.start
        pending.append(item.audio); count+=len(item.audio); last_end=item.start+dur
        if count>=target:
            run_batch(model,pending,start,lang,txt,stats); pending=[]; count=0; start=None
    if pending: run_batch(model,pending,start,lang,txt,stats)

def run_batch(model, parts, start, lang, txt, stats):
    audio = np.concatenate(parts)
    try:
        segments, _ = model.transcribe(
            audio,
            language=lang,
            task="transcribe",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=True,
        )

        found = False
        for segment in segments:
            text = segment.text.strip()
            if text:
                line = (
                    f"[{stamp(start + segment.start)}–"
                    f"{stamp(start + segment.end)}] {text}"
                )
                print(line, flush=True)
                txt.write(line + "\n")
                found = True

        if not found:
            txt.write(f"[{stamp(start)}] [No speech detected]\n")
        txt.flush()

    except Exception as exc:
        stats["errors"] += 1
        txt.write(
            f"[{stamp(start)}] [TRANSCRIPTION ERROR: {exc}] WAV retained\n"
        )
        txt.flush()

def main():
    p=argparse.ArgumentParser(prog='listener',description='Live local transcription from microphone and/or system output')
    p.add_argument('--mode',choices=['heard','output','both'],default='output',help='heard=mic/room; output=laptop audio; both=combined')
    p.add_argument('--lang',choices=['indonesia','english'],default='english')
    p.add_argument('--mic',help='Microphone name substring (optional)')
    p.add_argument('--device',help='Windows output device name substring (optional)')
    p.add_argument('--model',default=MODEL_DEFAULT,help='Whisper model: tiny, base, small, medium')
    p.add_argument('--list-devices',action='store_true')
    a=p.parse_args()
    if a.list_devices: devices(); return 0
    lang={'indonesia':'id','english':'en'}[a.lang]
    print(f'Loading Whisper {a.model}; language={a.lang}...')
    model=WhisperModel(a.model,device=DEVICE,compute_type=COMPUTE)
    mic=None; loop=None; speaker=None
    if a.mode in ('heard','both'):
        mics=sc.all_microphones(include_loopback=False)
        if a.mic:
            found=[m for m in mics if a.mic.casefold() in m.name.casefold()]
            if not found: raise RuntimeError('Microphone not found. Use --list-devices.')
            mic=found[0]
        else: mic=sc.default_microphone()
        if mic is None: raise RuntimeError('No default microphone found.')
    if a.mode in ('output','both'):
        speakers=sc.all_speakers()
        if a.device:
            found=[s for s in speakers if a.device.casefold() in s.name.casefold()]
            if not found: raise RuntimeError('Output device not found. Use --list-devices.')
            speaker=found[0]
        else: speaker=sc.default_speaker()
        if speaker is None: raise RuntimeError('No default output device found.')
        loop=sc.get_microphone(id=str(speaker.name),include_loopback=True)
    OUTDIR.mkdir(exist_ok=True)
    run=datetime.now().strftime('%Y%m%d_%H%M%S'); wav=OUTDIR/f'listener_{run}_{a.mode}_{a.lang}.wav'; txtp=OUTDIR/f'listener_{run}_{a.mode}_{a.lang}.txt'
    q=queue.Queue(maxsize=1200); stop=threading.Event(); stats={'errors':0,'dropped':0,'frames':0}
    print('\nLISTENER STARTED')
    print('Mode:',a.mode,'| Language:',a.lang,'| Model:',a.model)
    if mic: print('Microphone:',mic.name)
    if speaker: print('System output:',speaker.name)
    print('WAV:',wav.resolve()); print('TXT:',txtp.resolve()); print('Press Ctrl+C to stop.\n')
    with txtp.open('w',encoding='utf-8',buffering=1) as txt:
        txt.write(f'Listener | mode={a.mode} | language={a.lang} | started={datetime.now().isoformat()}\n\n')
        worker=threading.Thread(target=transcribe_worker,args=(q,model,lang,txt,stop,stats),daemon=True); worker.start()
        res=Resampler(); frames=0; block=int(IN_RATE*BLOCK_SECONDS)
        try:
            # Open only selected sources. Audio capture and WAV writes happen here; Whisper is separate.
            from contextlib import ExitStack
            with ExitStack() as stack, sf.SoundFile(wav,'w',samplerate=OUT_RATE,channels=1,subtype='PCM_16') as wf:
                micrec=stack.enter_context(mic.recorder(samplerate=IN_RATE,blocksize=IN_RATE)) if mic else None
                sysrec=stack.enter_context(loop.recorder(samplerate=IN_RATE,blocksize=IN_RATE)) if loop else None
                while True:
                    # Each selected source contributes one short block.
                    x=micrec.record(numframes=block) if micrec else None
                    y=sysrec.record(numframes=block) if sysrec else None
                    if a.mode=='both':
                        n=min(len(mono(x)),len(mono(y))); raw=.5*(mono(x)[:n]+mono(y)[:n])
                    elif a.mode=='heard': raw=mono(x)
                    else: raw=mono(y)
                    start=frames/IN_RATE; frames+=len(raw); stats['frames']=frames
                    z=res.process(raw); wf.write(z)
                    try: q.put_nowait(Block(start,z.copy()))
                    except queue.Full: stats['dropped']+=len(z)/OUT_RATE
                    if frames%(IN_RATE*30)<block:
                        print(f'[STATUS] recorded={stamp(frames/IN_RATE)} | queue={q.qsize()*BLOCK_SECONDS:.0f}s | live skipped={stats["dropped"]:.1f}s',flush=True)
        except KeyboardInterrupt: print('\nStopping capture and flushing transcription queue...')
        finally:
            stop.set()
            while True:
                try: q.put(STOP,timeout=1); break
                except queue.Full: continue
            worker.join()
        txt.write(f'\nSummary: duration={stamp(frames/IN_RATE)}, live_skipped={stats["dropped"]:.2f}s, transcription_errors={stats["errors"]}\n')
    print('Saved WAV:',wav.resolve()); print('Saved TXT:',txtp.resolve())
    return 0

if __name__=='__main__':
    try: raise SystemExit(main())
    except Exception as e:
        print(f'ERROR: {e}',file=sys.stderr); traceback.print_exc(); raise SystemExit(1)

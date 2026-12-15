#!/usr/bin/env python3
"""Production LLM streaming system. Pure stdlib, deterministic.
Run: python3 llm_streaming_system.py
Models SSE framing, bounded backpressure, cancellation, resume, partial
output separation, latency budgets and per-tenant fairness."""
import json
from collections import Counter, deque

# ---------- SSE framing ----------
def sse_frame(seq, event, data):
    payload = json.dumps(data, sort_keys=True)
    return f"id: {seq}\nevent: {event}\ndata: {payload}\n\n"
def parse_frame(frame):
    seq=None; event=None; data=None
    for line in frame.strip().split("\n"):
        if line.startswith("id: "): seq=int(line[4:])
        elif line.startswith("event: "): event=line[7:]
        elif line.startswith("data: "): data=json.loads(line[6:])
    return seq, event, data

# ---------- Bounded buffer (backpressure) ----------
class BoundedBuffer:
    def __init__(self, capacity):
        self.capacity=capacity; self.items=deque(); self.dropped=0; self.max_seen=0
    def offer(self, item):
        if len(self.items)>=self.capacity:
            self.dropped+=1; return False
        self.items.append(item); self.max_seen=max(self.max_seen,len(self.items)); return True
    def take(self):
        return self.items.popleft() if self.items else None
    def __len__(self): return len(self.items)

# ---------- Replay buffer for resume ----------
class ReplayBuffer:
    def __init__(self, keep):
        self.keep=keep; self.frames=[]  # list of (seq, frame)
    def add(self, seq, frame):
        self.frames.append((seq,frame))
        if len(self.frames)>self.keep: self.frames=self.frames[-self.keep:]
    def resume_from(self, last_seq):
        if not self.frames: return ("ok",[])
        oldest=self.frames[0][0]
        if last_seq+1 < oldest: return ("expired",[])
        return ("ok",[f for s,f in self.frames if s>last_seq])

# ---------- Partial output handling ----------
class PartialAssembler:
    """Text and tool-call fragments are kept apart. Only a done event
    commits text as complete; a cancelled stream stays partial."""
    def __init__(self):
        self.text_parts=[]; self.tool_parts=[]; self.committed=None; self.state="open"
    def add(self, kind, fragment):
        if kind=="text": self.text_parts.append(fragment)
        elif kind=="tool": self.tool_parts.append(fragment)
        else: raise ValueError(kind)
    def finish(self):
        self.committed="".join(self.text_parts); self.state="complete"; return self.committed
    def cancel(self):
        self.state="cancelled"; return "".join(self.text_parts)  # partial, not committed

# ---------- Latency budgets ----------
class Budget:
    def __init__(self, ttft_ms, inter_ms, total_ms):
        self.ttft_ms=ttft_ms; self.inter_ms=inter_ms; self.total_ms=total_ms
    def check(self, ttft, max_inter, total):
        out=[]
        if ttft>self.ttft_ms: out.append(f"ttft {ttft}ms over budget {self.ttft_ms}ms")
        if max_inter>self.inter_ms: out.append(f"inter-token {max_inter}ms over budget {self.inter_ms}ms")
        if total>self.total_ms: out.append(f"total {total}ms over budget {self.total_ms}ms")
        return out

# ---------- Per-tenant fairness: weighted round robin ----------
class FairScheduler:
    def __init__(self, weights):
        self.weights=dict(weights); self.queues={t:deque() for t in weights}; self.deficit={t:0 for t in weights}
    def submit(self, tenant, job): self.queues[tenant].append(job)
    def run(self):
        order=[]
        active=True
        while active:
            active=False
            for t in sorted(self.queues):
                self.deficit[t]+=self.weights[t]
                while self.deficit[t]>=1 and self.queues[t]:
                    order.append(self.queues[t].popleft()); self.deficit[t]-=1; active=True
                if not self.queues[t]: self.deficit[t]=0
        return order

# ---------- Stream session with cancellation ----------
class StreamSession:
    def __init__(self, stream_id, tenant, capacity=4, replay_keep=10):
        self.stream_id=stream_id; self.tenant=tenant; self.seq=0
        self.buffer=BoundedBuffer(capacity); self.replay=ReplayBuffer(replay_keep)
        self.cancelled=False; self.slot_held=True; self.assembler=PartialAssembler()
        self.events=[]
    def emit(self, event, data):
        self.seq+=1; frame=sse_frame(self.seq,event,data); self.replay.add(self.seq,frame)
        ok=self.buffer.offer(frame); self.events.append((self.seq,event,ok)); return ok
    def cancel(self):
        self.cancelled=True; self.slot_held=False; return self.assembler.cancel()

class SlotPool:
    def __init__(self, size): self.size=size; self.in_use=0
    def acquire(self):
        if self.in_use>=self.size: return False
        self.in_use+=1; return True
    def release(self):
        if self.in_use>0: self.in_use-=1

def main():
    # SSE framing round trip
    f1=sse_frame(1,"token",{"text":"Hello"}); s,e,d=parse_frame(f1)
    print(f"sse frame seq={s} event={e} text={d['text']}")
    f2=sse_frame(2,"heartbeat",{"ping":True}); print(f"sse heartbeat seq={parse_frame(f2)[0]} event={parse_frame(f2)[1]}")
    # Backpressure: capacity 4, offer 6, 2 dropped, then drain
    buf=BoundedBuffer(4); results=[buf.offer(i) for i in range(6)]
    print(f"backpressure capacity=4 offered=6 accepted={sum(results)} dropped={buf.dropped} max_seen={buf.max_seen}")
    drained=[]
    while len(buf): drained.append(buf.take())
    print(f"drained order: {drained}")
    # Cancellation frees a slot
    pool=SlotPool(1); assert pool.acquire()
    sess=StreamSession("s1","tenant-a"); sess.assembler.add("text","partial ans"); sess.assembler.add("tool",'{"call":')
    partial=sess.cancel()
    if not sess.slot_held: pool.release()
    print(f"cancel: slot_in_use={pool.in_use} partial={partial!r} committed={sess.assembler.committed} state={sess.assembler.state}")
    # Resume: replay from seq 3, then expired case
    sess2=StreamSession("s2","tenant-b",capacity=20,replay_keep=5)
    for i in range(1,9): sess2.emit("token",{"text":f"t{i}"})
    status,frames=sess2.replay.resume_from(5)
    seqs=[parse_frame(fr)[0] for fr in frames]
    print(f"resume from 5: status={status} seqs={seqs}")
    status2,_=sess2.replay.resume_from(1)
    print(f"resume from 1 (expired, keep=5): status={status2} fallback=regenerate")
    # Partial handling: tool fragments never merge into text, done commits
    a=PartialAssembler(); a.add("text","The answer "); a.add("tool",'{"name":"search"}'); a.add("text","is 42.")
    print(f"partial before done: committed={a.committed} text_parts={len(a.text_parts)} tool_parts={len(a.tool_parts)}")
    print(f"after done: committed={a.finish()!r} state={a.state}")
    # Latency budgets
    budget=Budget(ttft_ms=800, inter_ms=100, total_ms=5000)
    print(f"budget ok case violations: {budget.check(300,40,2000)}")
    print(f"budget breach case violations: {budget.check(1200,40,2000)}")
    # Fairness: tenant-a weight 2 with 6 jobs, tenant-b weight 1 with 3 jobs
    sched=FairScheduler({"tenant-a":2,"tenant-b":1})
    for i in range(1,7): sched.submit("tenant-a",f"a{i}")
    for i in range(1,4): sched.submit("tenant-b",f"b{i}")
    order=sched.run(); print(f"fair order: {order}")
    counts=Counter(j[0] for j in order); print(f"fair counts: a={counts['a']} b={counts['b']} b_first_half={sum(1 for j in order[:6] if j.startswith('b'))}")
    # End to end stream: metadata, tokens, heartbeat, done
    s3=StreamSession("s3","tenant-a",capacity=20)
    s3.emit("metadata",{"model":"model-a","stream":"s3"})
    for tok in ("Hello"," ","world"): s3.emit("token",{"text":tok}); s3.assembler.add("text",tok)
    s3.emit("heartbeat",{"ping":True}); s3.emit("done",{"finish":"stop"})
    kinds=[e for _,e,_ in s3.events]; print(f"stream s3 events: {kinds} committed={s3.assembler.finish()!r}")
    # Assertions
    assert (s,e)==(1,"token") and buf.dropped==2 and drained==[0,1,2,3]
    assert pool.in_use==0 and sess.assembler.committed is None and sess.assembler.state=="cancelled"
    assert seqs==[6,7,8] and status2=="expired"
    assert a.committed=="The answer is 42."
    assert budget.check(300,40,2000)==[] and len(budget.check(1200,40,2000))==1
    assert counts['a']==6 and counts['b']==3 and order[:3]==["a1","a2","b1"]
    print("ALL TESTS PASSED")
if __name__=="__main__": main()

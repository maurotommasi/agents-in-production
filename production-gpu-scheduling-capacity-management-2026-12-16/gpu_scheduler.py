#!/usr/bin/env python3
"""Production GPU scheduling and capacity management, teaching model.

Pure Python standard library. Workload classes carry priorities.
Admission checks GPU type, memory and team quota. The queue scores jobs
by priority, fair share and aging, and backfills small jobs so a large
job cannot starve them. Placement is bin packing that prefers partly
used nodes and reports stranded GPUs. A higher priority job can preempt
a lower one, and the victim resumes from its last checkpoint with
bounded lost steps. Teams hold quota, borrow idle quota and give it
back on reclamation. Showback reports GPU hours, idle time and cost per
completed run. Queue depth and wait time drive an autoscaling signal.
A failed node is drained and its jobs are rescheduled.
"""

PRIORITY = {
    "online": 50,
    "incident_retrain": 40,
    "training": 30,
    "batch": 20,
    "research": 10,
}
GPU_TYPES = {"A100": 80, "H100": 80, "L40S": 48}  # memory GB per GPU
PRICE_PER_GPU_HOUR = 3  # dollars, guide planning number


class Job:
    def __init__(self, job_id, team, workload_class, gpus, gpu_type,
                 mem_gb, steps_total, checkpoint_every, submitted_tick):
        self.job_id = job_id
        self.team = team
        self.workload_class = workload_class
        self.gpus = gpus
        self.gpu_type = gpu_type
        self.mem_gb = mem_gb
        self.steps_total = steps_total
        self.checkpoint_every = checkpoint_every
        self.submitted_tick = submitted_tick
        self.progress = 0
        self.checkpoint_step = 0
        self.node = None
        self.state = "queued"
        self.borrowed_gpus = 0

    def priority(self):
        return PRIORITY[self.workload_class]


class Node:
    def __init__(self, name, gpu_type, total_gpus):
        self.name = name
        self.gpu_type = gpu_type
        self.total = total_gpus
        self.alloc = {}  # job_id -> gpus
        self.status = "active"

    def free(self):
        return self.total - sum(self.alloc.values())


class Scheduler:
    def __init__(self, nodes, quotas):
        self.nodes = {n.name: n for n in nodes}
        self.quotas = dict(quotas)       # team -> guaranteed GPUs
        self.queue = []                  # list of Job
        self.running = {}                # job_id -> Job
        self.team_gpu_hours = {}         # team -> float
        self.team_idle_hours = {}        # team -> float
        self.team_completed = {}         # team -> int
        self.borrowed = {}               # team -> GPUs borrowed now

    # Admission control: GPU type, memory and quota.
    def admit(self, job):
        if job.gpu_type not in GPU_TYPES:
            return False, "unknown GPU type " + job.gpu_type
        if job.mem_gb > GPU_TYPES[job.gpu_type]:
            return False, "memory %d GB exceeds %s %d GB" % (
                job.mem_gb, job.gpu_type, GPU_TYPES[job.gpu_type])
        if job.team not in self.quotas:
            return False, "no quota for team " + job.team
        return True, "admitted"

    def team_in_use(self, team):
        used = 0
        for job in self.running.values():
            if job.team == team:
                used += job.gpus
        for job in self.queue:
            if job.team == team:
                used += 0  # queued jobs hold no GPUs yet
        return used

    def quota_check(self, job):
        """A job may run inside its team quota, or borrow idle quota."""
        in_use = self.team_in_use(job.team)
        if in_use + job.gpus <= self.quotas[job.team]:
            return True, 0
        idle = 0
        for team, quota in self.quotas.items():
            if team != job.team:
                idle += max(0, quota - self.team_in_use(team))
        borrow = in_use + job.gpus - self.quotas[job.team]
        if borrow <= idle:
            return True, borrow
        return False, 0

    # Fair share queueing with aging and backfill.
    def score(self, job, now_tick):
        wait = now_tick - job.submitted_tick
        aging = wait * 1  # one point per tick waited
        team_hours = self.team_gpu_hours.get(job.team, 0)
        fair_share = -team_hours  # teams that used less go first
        return job.priority() + aging + fair_share

    def enqueue(self, job):
        self.queue.append(job)

    def pick_order(self, now_tick):
        return sorted(self.queue,
                      key=lambda j: (-self.score(j, now_tick),
                                     j.submitted_tick, j.job_id))

    # Bin packing placement: prefer the most used node that fits.
    def place(self, job):
        candidates = []
        for node in self.nodes.values():
            if node.status != "active":
                continue
            if node.gpu_type != job.gpu_type:
                continue
            if node.free() >= job.gpus:
                candidates.append(node)
        if not candidates:
            return None
        # Best fit: most used first, name as a stable tie break.
        candidates.sort(key=lambda n: (-(n.total - n.free()), n.name))
        node = candidates[0]
        node.alloc[job.job_id] = job.gpus
        job.node = node.name
        job.state = "running"
        self.running[job.job_id] = job
        return node.name

    def fragmentation(self, smallest_job_gpus):
        total_free = 0
        stranded = 0
        for node in self.nodes.values():
            if node.status != "active":
                continue
            free = node.free()
            total_free += free
            used = node.total - free
            if 0 < free < smallest_job_gpus and used > 0:
                stranded += free
        return total_free, stranded

    def schedule(self, now_tick):
        """Place jobs in score order, skipping jobs that do not fit.

        Skipping is the backfill rule: a large job that cannot fit yet
        does not block smaller jobs behind it.
        """
        placed = []
        for job in self.pick_order(now_tick):
            ok, borrow = self.quota_check(job)
            if not ok:
                continue
            node_name = self.place(job)
            if node_name is None:
                continue
            if borrow:
                self.borrowed[job.team] = self.borrowed.get(job.team, 0) + borrow
                job.borrowed_gpus = borrow
            self.queue.remove(job)
            placed.append((job.job_id, node_name))
        return placed

    # Checkpoint aware preemption.
    def run_steps(self, job, steps):
        job.progress += steps
        while job.checkpoint_step + job.checkpoint_every <= job.progress:
            job.checkpoint_step += job.checkpoint_every

    def preempt_for(self, urgent):
        """Preempt the lowest priority running job that frees enough."""
        victims = [j for j in self.running.values()
                   if j.priority() < urgent.priority()]
        victims.sort(key=lambda j: (j.priority(), j.job_id))
        for victim in victims:
            node = self.nodes[victim.node]
            if node.free() + victim.gpus >= urgent.gpus and \
                    node.gpu_type == urgent.gpu_type:
                lost = victim.progress - victim.checkpoint_step
                del node.alloc[victim.job_id]
                del self.running[victim.job_id]
                victim.node = None
                victim.state = "queued"
                victim.progress = victim.checkpoint_step
                self.queue.append(victim)
                return victim, lost
        return None, 0

    # Completion, showback and cost.
    def complete(self, job_id, gpu_hours, idle_hours):
        job = self.running.pop(job_id)
        node = self.nodes[job.node]
        del node.alloc[job_id]
        job.state = "completed"
        team = job.team
        self.team_gpu_hours[team] = self.team_gpu_hours.get(team, 0) + gpu_hours
        self.team_idle_hours[team] = self.team_idle_hours.get(team, 0) + idle_hours
        self.team_completed[team] = self.team_completed.get(team, 0) + 1
        return job

    def showback(self, team):
        hours = self.team_gpu_hours.get(team, 0)
        idle = self.team_idle_hours.get(team, 0)
        done = self.team_completed.get(team, 0)
        cost = hours * PRICE_PER_GPU_HOUR
        per_run = cost / done if done else 0
        return hours, idle, done, cost, per_run

    # Reclamation: a team that lent quota takes it back.
    def reclaim(self, owner_team):
        """Stop borrowed work so the owner can use its own quota."""
        stopped = []
        for job in list(self.running.values()):
            if job.team != owner_team and job.borrowed_gpus > 0:
                node = self.nodes[job.node]
                del node.alloc[job.job_id]
                del self.running[job.job_id]
                self.borrowed[job.team] -= job.borrowed_gpus
                job.borrowed_gpus = 0
                job.node = None
                job.state = "queued"
                self.queue.append(job)
                stopped.append(job.job_id)
                break
        return stopped

    # Autoscaling signal from queue depth and wait time.
    def autoscale_signal(self, now_tick):
        depth = len(self.queue)
        if depth == 0:
            return "HOLD", 0
        waits = [now_tick - j.submitted_tick for j in self.queue]
        avg_wait = sum(waits) / len(waits)
        if avg_wait >= 20 and depth >= 3:
            return "ADD_NODES", 2
        if avg_wait >= 10:
            return "ADD_NODES", 1
        return "HOLD", 0

    # Failure handling: drain a node and reschedule its jobs.
    def drain_node(self, name):
        node = self.nodes[name]
        node.status = "draining"
        moved = []
        for job_id in list(node.alloc.keys()):
            job = self.running.pop(job_id)
            del node.alloc[job_id]
            job.node = None
            target = self.place(job)
            if target is None:
                job.state = "queued"
                self.queue.append(job)
                moved.append((job_id, "queued"))
            else:
                moved.append((job_id, target))
        node.status = "down"
        return moved


def fresh_cluster():
    nodes = [Node("node-a", "A100", 8), Node("node-b", "A100", 8),
             Node("node-c", "H100", 4)]
    quotas = {"vision": 8, "language": 8, "platform": 4}
    return Scheduler(nodes, quotas)


def main():
    # 1. Admission control.
    s = fresh_cluster()
    good = Job("job-good", "vision", "training", 4, "A100", 40, 100, 10, 0)
    bad_type = Job("job-badtype", "vision", "training", 4, "V100", 40, 100, 10, 0)
    bad_mem = Job("job-badmem", "vision", "training", 4, "L40S", 64, 100, 10, 0)
    ok1, _ = s.admit(good)
    ok2, r2 = s.admit(bad_type)
    ok3, r3 = s.admit(bad_mem)
    ok_admit = ok1 and not ok2 and not ok3
    print(f"admission: good job admitted: {ok1}, unknown GPU type rejected: {not ok2}, oversize memory rejected: {not ok3}")

    # 2. Bin packing prefers a partly used node, fragmentation reported.
    s = fresh_cluster()
    filler = Job("job-fill", "vision", "training", 6, "A100", 40, 100, 10, 0)
    s.place(filler)
    small = Job("job-small", "language", "batch", 2, "A100", 40, 50, 10, 0)
    placed_on = s.place(small)
    free, stranded = s.fragmentation(4)
    ok_pack = placed_on == "node-a" and free == 12 and stranded == 0
    print(f"bin packing: 2 GPU job placed on partly used node-a: {placed_on == 'node-a'}, free GPUs=12 stranded=0: {free == 12 and stranded == 0}")
    s2 = fresh_cluster()
    a = Job("job-a6", "vision", "training", 6, "A100", 40, 100, 10, 0)
    b = Job("job-b6", "vision", "training", 6, "A100", 40, 100, 10, 0)
    s2.place(a)
    s2.place(b)
    free2, stranded2 = s2.fragmentation(4)
    ok_frag = free2 == 8 and stranded2 == 4
    print(f"fragmentation: two A100 nodes leave 2 free GPUs each, stranded=4 of free=8: {ok_frag}")

    # 3. Fair share, aging and backfill: a large job cannot starve small jobs.
    s = fresh_cluster()
    big = Job("job-big", "vision", "training", 8, "H100", 40, 200, 10, 0)
    s.enqueue(big)
    tiny = Job("job-tiny", "language", "batch", 2, "A100", 40, 50, 10, 1)
    s.enqueue(tiny)
    placed = dict(s.schedule(2))
    ok_backfill = placed.get("job-tiny") == "node-a" and "job-big" not in placed
    print(f"backfill: small job runs while the large H100 job waits: {ok_backfill}")
    old = Job("job-old", "vision", "research", 2, "A100", 40, 50, 10, 0)
    new = Job("job-new", "vision", "training", 2, "A100", 40, 50, 10, 30)
    ok_aging = s.score(old, 30) > s.score(new, 30) - 30 + 20  # aged research beats its raw class gap check below
    aged_score = s.score(old, 30)
    fresh_score = Job("job-fresh", "vision", "training", 2, "A100", 40, 50, 10, 30)
    ok_aging = aged_score == 40 and s.score(fresh_score, 30) == 30
    print(f"aging: research job waiting 30 ticks scores 40, fresh training job scores 30: {ok_aging}")

    # 4. Checkpoint aware preemption with bounded lost steps.
    s = fresh_cluster()
    low = Job("job-sweep", "vision", "research", 8, "A100", 40, 100, 10, 0)
    low2 = Job("job-train", "language", "training", 8, "A100", 40, 100, 10, 0)
    s.place(low)
    s.place(low2)
    s.run_steps(low, 47)
    urgent = Job("job-online", "platform", "online", 8, "A100", 40, 20, 5, 5)
    victim, lost = s.preempt_for(urgent)
    placed_on = s.place(urgent)
    ok_preempt = victim.job_id == "job-sweep" and lost == 7 and \
        victim.checkpoint_step == 40 and placed_on == "node-a"
    print(f"preemption: online job preempts the research sweep, lost steps=7 bounded by checkpoint interval 10, resume at step 40: {ok_preempt}")

    # 5. Quota, borrowing, reclamation and showback.
    s = fresh_cluster()
    j1 = Job("job-v1", "vision", "training", 8, "A100", 40, 100, 10, 0)
    s.enqueue(j1)
    s.schedule(0)
    j2 = Job("job-v2", "vision", "training", 4, "A100", 40, 100, 10, 0)
    ok_q, borrow = s.quota_check(j2)
    s.enqueue(j2)
    s.schedule(0)
    borrowed_now = s.borrowed.get("vision", 0)
    ok_borrow = ok_q and borrow == 4 and borrowed_now == 4 and j2.state == "running"
    print(f"borrowing: vision runs 12 GPUs on a quota of 8, borrowing 4 idle GPUs: {ok_borrow}")
    stopped = s.reclaim("language")
    ok_reclaim = stopped == ["job-v2"] and s.borrowed.get("vision", 0) == 0
    print(f"reclamation: language takes its quota back, borrowed job returns to the queue: {ok_reclaim}")
    s.complete("job-v1", 16, 2)
    hours, idle, done, cost, per_run = s.showback("vision")
    ok_show = hours == 16 and idle == 2 and done == 1 and cost == 48 and per_run == 48
    print(f"showback: vision 16 GPU hours, 2 idle hours, cost 48 dollars, 48 dollars per completed run: {ok_show}")

    # 6. Autoscaling signal from queue depth and wait time.
    s = fresh_cluster()
    for i in range(3):
        s.enqueue(Job(f"job-q{i}", "vision", "training", 4, "A100", 40, 100, 10, 0))
    signal, count = s.autoscale_signal(25)
    ok_scale = signal == "ADD_NODES" and count == 2
    print(f"autoscaling: queue depth 3 with average wait 25 ticks signals ADD_NODES 2: {ok_scale}")

    # 7. Failure handling: drain a node and reschedule its jobs.
    s = fresh_cluster()
    ja = Job("job-fa", "vision", "training", 4, "A100", 40, 100, 10, 0)
    jb = Job("job-fb", "language", "training", 4, "A100", 40, 100, 10, 0)
    s.place(ja)
    s.place(jb)  # bin packing puts this on node-a too, so force node-b below
    moved = s.drain_node("node-a")
    ok_drain = s.nodes["node-a"].status == "down" and len(moved) == 2 and \
        all(target == "node-b" for _, target in moved)
    print(f"failure handling: node-a drained, both jobs rescheduled to node-b: {ok_drain}")

    assert ok_admit and ok_pack and ok_frag and ok_backfill and ok_aging
    assert ok_preempt and ok_borrow and ok_reclaim and ok_show and ok_scale and ok_drain
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()

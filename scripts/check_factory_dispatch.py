"""Use real operator transactions, temporary packets and a fake queue. No GPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from check_factory_tasks import task
from factory_dag import identity
from factory_dispatch import launch
from factory_reserve import read_packet, reserve, sha
from factory_tasks import init, transact, read_ticket
from unittest.mock import patch
from factory_watchdog import acknowledge, conditions, outstanding, reconcile, refill_work


class DispatchTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.db = self.base/"cases.db"
        self.plan = self.base/"plan.json"
        self.now = datetime.now(timezone.utc)
        self.live = {}
        self.env = dict(now=self.now,live=self.live,history={},windows=[],paused=False,gpu_busy=False)
        self.packets = self.base/"approved"
        init(self.db)
        self.jobs = []
        self.starts = []
        self.queues = []

    def register(self,key,estimate=500,cap=600,life=10000,work=None,**kwargs):
        folder = self.packets/key
        folder.mkdir(parents=True)
        node = task(key,lane="GPU",**kwargs)
        node["minutes"] = cap
        packet = dict(task=identity(node),authority="Bounded test",work_id=work or key,owner="sm233",
                      minutes=estimate,estimate_basis="measured",training_source=True,
                      expires=(self.now+timedelta(minutes=life)).isoformat())
        for field,name in (("launcher","run.py"),("protocol","protocol.md")):
            (folder/name).write_bytes(b"fixture")
            packet[field] = sha(b"fixture")
        raw = json.dumps(packet).encode()
        (folder/"approval.json").write_bytes(raw)
        node["dispatch"] = sha(raw)
        self.jobs.append(node)
        self.save()
        return node,packet

    def save(self):
        self.plan.write_text(json.dumps(dict(version=1,tasks=self.jobs)))

    def op(self,*args,**kwargs):
        return transact(*args,db=self.db,source=self.plan,clock=lambda:self.env,**kwargs)

    def enqueue(self,args):
        self.queues.append(args)
        self.live["000001-sm233"] = dict(ticket="000001-sm233",owner="sm233",claims=["gpu","training-source"],
                                        created=self.now.isoformat(),state="queued")
        return "000001-sm233"

    def launch(self,job):
        return launch(*job,transact=self.op,reserve=self.enqueue,start=lambda *a:self.starts.append(a),
                      active=lambda:True)

    def capacity(self):
        graph = self.op("view")
        packets = {n["id"]:read_packet(self.packets,next(t for t in self.jobs if t["id"]==n["id"]),self.now)
                   for n in graph["nodes"] if n.get("automatic")}
        timed = {t["id"] for t in self.jobs if t.get("timing")}
        return reserve(graph,packets,self.now,self.env["windows"],timed)

    def test_capacity_counts_only_estimates_for_eligible_unstarted_arms(self):
        run = self.register("RUN",priority=1)
        self.register("SECOND")
        self.register("LATER",deps=["RUN"])
        self.register("THIRD")
        self.register("EXPIRES",life=650,priority=99)
        self.jobs.append(task("NO-PACKET",priority=10,lane="GPU"))
        self.save()
        self.assertEqual(self.capacity()["gpu_minutes"],1500)
        self.assertTrue(self.capacity()["needs_refill"])
        self.assertNotIn("claim",self.op("take"))
        self.launch(run)
        self.assertEqual(self.capacity()["gpu_minutes"],1000)
        self.assertEqual(self.capacity()["shortfall_minutes"],440)
        self.assertEqual(len(self.starts),1)
        self.assertEqual(self.op("audit")["taken"],["RUN=queued"])
        self.assertNotIn("claim",self.op("take"))

    def test_exact_floor_triggers_replenishment_and_cpu_counts_milestones(self):
        for key in ["AA","BB","CC","DD"]:
            self.register(key,estimate=480)
        graph = self.op("view")
        packets = {t["id"]:read_packet(self.packets,t,self.now) for t in self.jobs}
        for n in ["SIZE","SIZE","ORDER","LABELS"]:
            graph["nodes"].append(dict(id=n,state="ready",milestone=n,lane="CPU",effective=1,priority=1,path_minutes=10))
        value = reserve(graph,packets,self.now)
        self.assertEqual(value["cpu_milestones"],3)
        self.assertFalse(value["needs_refill"])
        graph["nodes"][0]["state"]="running"
        value = reserve(graph,packets,self.now)
        self.assertEqual(value["gpu_minutes"],1440)
        self.assertTrue(value["needs_refill"])

    def test_capacity_checks_future_windows_and_preceding_hard_caps(self):
        self.register("A1",estimate=400,cap=600,priority=1)
        self.register("B1",estimate=400,cap=600,priority=2,life=1150)
        self.register("C1",estimate=400,cap=600,priority=3)
        self.assertEqual(self.capacity()["gpu_jobs"],["A1","C1"])
        local = self.now.astimezone().replace(tzinfo=None)
        limits = (local+timedelta(minutes=1100),local+timedelta(minutes=1300))
        self.env["windows"] = [(*limits,"all")]
        self.assertEqual(self.capacity()["gpu_jobs"],["A1"])
        self.env["windows"] = [(*limits,"timing")]
        self.assertEqual(self.capacity()["gpu_minutes"],800)
        self.register("D1",estimate=400,cap=600,priority=4,timing=True)
        self.assertEqual(self.capacity()["gpu_minutes"],800)

    def test_concurrent_workers_can_only_reserve_once(self):
        job = self.register("ONLY")
        def attempt(_):
            try: return self.launch(job)
            except ValueError: return None
        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(list(pool.map(attempt,range(12))).count("000001-sm233"),1)
        self.assertEqual(len(self.queues),1)
        self.assertEqual(len(self.starts),1)
        init(self.db)
        with self.assertRaises(ValueError):
            self.launch(job)
        self.assertEqual(len(self.queues),1)

    def test_ambiguous_submission_is_never_replayed(self):
        job = self.register("AMBIG")
        def lose(args):
            self.enqueue(args)
            raise TimeoutError
        with self.assertRaises(TimeoutError):
            launch(*job,transact=self.op,reserve=lose,start=self.starts.append,active=lambda:True)
        init(self.db)
        self.assertIn("unlinked-gpu",self.op("audit")["alerts"])
        with self.assertRaises(ValueError):
            self.launch(job)
        self.assertFalse(self.starts)
        self.assertEqual(len(self.queues),1)

    def test_pause_between_enqueue_and_bind_stops_the_worker(self):
        job = self.register("PAUSE")
        def pause(args):
            self.env["paused"] = True
            return self.enqueue(args)
        with self.assertRaises(ValueError):
            launch(*job,transact=self.op,reserve=pause,start=self.starts.append,active=lambda:True)
        self.assertFalse(self.starts)

    def test_missing_authority_changed_inputs_duplicate_work_and_quiet_time(self):
        job = self.register("SEALED")
        self.env["paused"] = True
        self.assertEqual(self.capacity()["gpu_minutes"],0)
        self.env["paused"] = False
        local = self.now.astimezone().replace(tzinfo=None)
        self.env["windows"] = [(local+timedelta(minutes=550),local+timedelta(days=1),"all")]
        self.assertEqual(self.capacity()["gpu_minutes"],0)
        self.env["windows"] = []
        for name in ("approval.json","run.py","protocol.md"):
            path = self.packets/"SEALED"/name
            old = path.read_bytes()
            path.write_bytes(b"tamper")
            self.assertEqual(self.capacity()["gpu_minutes"],0)
            with self.assertRaises(ValueError): self.launch(job)
            path.write_bytes(old)
        self.register("CLONE",work="SEALED")
        self.assertEqual(self.capacity()["gpu_minutes"],0)
        self.assertFalse(self.queues)

    def test_failed_arm_holds_own_study_only(self):
        self.register("SIBLING",ref="STUDY")
        self.register("OTHER",ref="ELSE")
        self.jobs.append(task("FAILED",lane="GPU",ticket="000111-sm230",ref="STUDY"))
        self.env["history"]["000111-sm230"]=dict(claims=["gpu"],state="finished",exit_code=1)
        self.save()
        self.assertEqual(self.capacity()["gpu_jobs"],["OTHER"])

    def test_watchdog_delivery_restart_ack_and_rearm(self):
        f = {"idle-GPU":90}
        self.assertEqual(reconcile(self.db,f,10),[])
        ids = reconcile(self.db,f,100)
        self.assertEqual(len(ids),1)
        self.assertEqual(reconcile(self.db,f,999),[])
        self.assertEqual(reconcile(self.db,f,1000),ids)
        self.assertEqual(reconcile(self.db,f,5000),[])
        acknowledge(self.db,ids)
        self.assertEqual(reconcile(self.db,f,5100),[])
        self.assertEqual(reconcile(self.db,{},5200),[])
        self.assertFalse(outstanding(self.db))
        reconcile(self.db,f,5300)
        self.assertNotEqual(reconcile(self.db,f,5400),ids)

    def test_refill_requires_recovery_even_after_ack_pause_and_restart(self):
        issues = {"refill-gpu":0,"refill-cpu":0}
        cap = dict(gpu_minutes=0,refill_minutes=1800,cpu_milestones=0,cpu_target=3)
        first = reconcile(self.db,issues,10,cap)
        self.assertEqual(len(first),2)
        acknowledge(self.db,first)
        original = {row["issue"]:row for row in refill_work(self.db)}
        self.assertEqual(original["refill-gpu"]["needed"],1800)
        self.assertEqual(original["refill-cpu"]["needed"],3)
        self.assertEqual(reconcile(self.db,{},8000),[])  # paused, no capacity observation
        self.assertEqual(len(refill_work(self.db)),2)
        cap.update(gpu_minutes=1500,cpu_milestones=2)
        renewed = reconcile(self.db,issues,8010,cap)
        self.assertEqual(len(renewed),1)
        self.assertFalse(set(first)&set(renewed))
        acknowledge(self.db,first)
        self.assertIn((renewed[0],"refill-gpu",1,0),outstanding(self.db))
        self.assertEqual(reconcile(self.db,issues,8011,cap),[])
        row = next(r for r in refill_work(self.db) if r["issue"]=="refill-gpu")
        self.assertEqual((row["needed"],row["reviews"]),(300,1))
        cap["gpu_minutes"] = 1900
        self.assertEqual(reconcile(self.db,{"refill-cpu":0},8020,cap),[])
        self.assertEqual([r["issue"] for r in refill_work(self.db)],["refill-cpu"])
        cap["cpu_milestones"] = 3
        self.assertFalse(reconcile(self.db,{},8050,cap))
        self.assertFalse(refill_work(self.db))

    def test_queue_replacement_never_means_free_on_access_denied(self):
        with patch("factory_tasks.time.sleep"), patch("factory_tasks.read") as reader:
            reader.side_effect = [PermissionError(),{"ticket":"000001-sm233"}]
            self.assertEqual(read_ticket(self.plan),{"ticket":"000001-sm233"})
            reader.side_effect = [PermissionError(),FileNotFoundError()]
            with self.assertRaises(FileNotFoundError):
                read_ticket(self.plan)
            reader.side_effect = PermissionError()
            with self.assertRaises(PermissionError):
                read_ticket(self.plan)

    def test_existing_acknowledged_shortage_upgrades_once(self):
        f = {"refill-gpu":0}
        old = reconcile(self.db,f,10)
        acknowledge(self.db,old)
        cap = dict(gpu_minutes=0,refill_minutes=1800)
        new = reconcile(self.db,f,9000,cap)
        self.assertEqual(len(new),1)
        self.assertNotEqual(old,new)
        self.assertEqual(reconcile(self.db,f,9001,cap),[])
        self.assertEqual(refill_work(self.db)[0]["reviews"],1)

    def test_watchdog_uses_current_evidence_before_escalating(self):
        g = dict(paused=False,nodes=[dict(id="TASK",lane="GPU",state="claimed",
                 assigned_at=(self.now-timedelta(minutes=6)).isoformat())],
                 alerts=["stale:CPU","failed:COVERED","failed:NEW"],
                 reserve=dict(gpu_minutes=1390,refill_minutes=1800,shortfall_minutes=50,
                              cpu_milestones=2,cpu_target=3))
        g["nodes"].append(dict(id="COVERED",lane="GPU",state="failed",ticket="000010"))
        home = self.base/"artifacts/factory-page/codex"
        home.mkdir(parents=True)
        (self.base/"docs").mkdir()
        (self.base/"docs/FLOW_AUDIT_LOG.md").write_text("## completed (000009-log) and (000010-sm200)\n")
        (home/"event-state.json").write_text(json.dumps({"events":[
            dict(id=k,tickets=[k],sent=1) for k in ["000010","000011","000012"]]}))
        (home/"ack-000011").touch()
        alarms=conditions(g,self.now.timestamp(),home,self.base)
        self.assertEqual(set(alarms),{"refill-gpu","refill-cpu","below-floor","event-watcher",
                                     "missed:000012","failed:NEW","stale:CPU","unbound:TASK"})
        self.assertFalse(conditions(dict(g,paused=True),self.now.timestamp(),home,self.base))

    @unittest.skipUnless(os.name=="nt","The production guard requires Windows job objects")
    def test_isolated_windows_fifo_and_process_guard(self):
        # A temporary checkout has no access to the operator database or queue.
        # The stand-in launcher only returns a dictionary, with no accelerator work.
        source = Path(__file__).parent
        dest = self.base/"scripts"
        dest.mkdir()
        for path in [*source.glob("factory_*.py"),source/"r01_queue.py",source/"r01_claim.py"]:
            shutil.copyfile(path,dest/path.name)
        (dest/"__init__.py").touch()
        home = self.base/"artifacts/factory-page/codex"
        home.mkdir(parents=True)
        (home/"automatic-dispatch").touch()
        self.packets = home/"approved"
        node,packet = self.register("FAKE")
        folder = self.packets/"FAKE"
        program = b"def run(folder,ticket): return {'ok':True}"
        (folder/"run.py").write_bytes(program)
        packet["launcher"] = sha(program)
        raw = json.dumps(packet).encode()
        (folder/"approval.json").write_bytes(raw)
        node["dispatch"] = sha(raw)
        (dest/"factory_tasks.json").write_text(json.dumps(dict(version=1,tasks=[node])))
        (dest/"factory_milestones.json").write_text(json.dumps([
            dict(id="TEST",title="Demo",action="Review",goal="Accuracy",sizes=[],models=[],members=["FAKE"])]))
        page = self.base/"pages/data"
        page.mkdir(parents=True)
        (page/"factory-curated.json").write_text('{"backlog":[]}')
        queue = self.base/"artifacts/coordination/queue"
        queue.mkdir(parents=True)
        (queue/"history.jsonl").touch()
        code = """
import time
from pathlib import Path
from scripts import factory_dispatch as d, factory_tasks as j
assert j.ROOT == Path.cwd() and d.ROOT == Path.cwd()
j.init()
ticket = d.dispatch_ready(j.transact("view"))
assert ticket and not d.dispatch_ready(j.transact("view"))
for _ in range(160):
    node = j.transact("view")["nodes"][0]
    if node["state"] in ("done","failed","stale"): break
    time.sleep(.1)
assert node["state"]=="done" and not d.dispatch_ready(j.transact("view")),node
"""
        env = dict(os.environ)
        for key in ("R01_COORDINATION_ROOT","PYTHONPATH","PYTHONOPTIMIZE"):
            env.pop(key,None)
        result = subprocess.run([sys.executable,"-B","-c",code],cwd=self.base,env=env,
                                capture_output=True,text=True,timeout=30)
        log = folder/"queue.log"
        self.assertEqual(result.returncode,0,result.stderr+(log.read_text() if log.exists() else ""))
        self.assertTrue(json.loads((folder/"complete.json").read_bytes())["evidence"]["ok"])
        self.assertEqual(len((queue/"history.jsonl").read_text().splitlines()),1)


if __name__=="__main__":
    unittest.main()

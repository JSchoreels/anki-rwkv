"""Exercise the production scheduler with isolated databases and a synthetic queue."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from graphlib import CycleError
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from factory_tasks import init, private_claims, transact
from factory_milestones import project, review_milestones


def task(name, priority=10, deps=(), lane="CPU", **kwargs):
    return dict(id=name, title=name, needs=list(deps), priority=priority, action="Check "+name,
                lane=lane, minutes=10, **kwargs)


class FactoryQueueDisplayTest(unittest.TestCase):
    def test_generated_members_do_not_mutate_program_registry(self):
        from factory_prerequisites import include_prerequisites
        programs = [dict(id="M", members=["CHECK"])]
        links = {"PREP": "CHECK", "INPUT": "PREP"}
        for _ in range(2):
            projected = include_prerequisites([] + programs, links)
            self.assertEqual(projected[0]["members"], ["CHECK", "PREP", "INPUT"])
            self.assertEqual(programs[0]["members"], ["CHECK"])

    def test_running_estimate_uses_plan_instead_of_quiet_window_cap(self):
        import publish_factory_page as page
        from datetime import timedelta
        start = page.now().replace(microsecond=0)
        end = page.iso(start + timedelta(minutes=45))
        ticket = dict(ticket="000001-sm233", purpose="Extra pass", started=start, expected_minutes=65)
        row = dict(id="EXTRA", minutes=45, match=["Extra pass"])
        plan = [row | page.plan_state(row, [ticket], [], [])]
        node = dict(state="running", id=row["id"], ticket="000001")
        others = [dict(node, id="OTHER"), dict(node, ticket="000002")]
        times = page.planned_ends(plan, {"nodes":[node, *others]}, start)
        self.assertEqual(page.iso(times[ticket["ticket"]]), end)
        self.assertEqual(node.pop("eta_at"), end)
        self.assertTrue(all("eta_at" not in other for other in others))
        page.planned_ends(plan, {"nodes":[node]}, start + timedelta(minutes=46))
        self.assertNotIn("eta_at", node)

    def test_scoring_owner_is_displayed_without_exposing_other_jobs(self):
        from unittest.mock import patch
        import publish_factory_page as page

        output = """  000001-sm232score running 0:00:05 (sm232score: Causal Small (SM232) matched F6); holds gpu
  1. 000002-sm233score waiting (sm233score: Next score); needs gpu
  000003-sm232-plan running 0:00:01 (sm232-plan: Git); holds git
  000004-cam-session running 0:00:01 (cam-session: Private); holds gpu
"""
        with patch.object(page.subprocess, "run") as run, patch.object(page, "read_json", return_value={}):
            run.return_value.stdout = output
            running, waiting = page.queue_state()
        self.assertEqual([x["ticket"] for x in running], ["000001-sm232score"])
        self.assertEqual([x["ticket"] for x in waiting], ["000002-sm233score"])
        self.assertTrue(all(page.OWNERS.fullmatch(k) for k in ("small-model", "sm232", "sm118a")))


class FactoryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name)/"test.sqlite"
        self.path = self.db.with_suffix(".json")
        self.env = dict(now=datetime.now(timezone.utc), paused=False, live={}, history={},
                        windows=[], gpu_busy=False)
        self.ticket = "008001-test"
        self.job = dict(created=self.env["now"].isoformat(), claims=["gpu"], state="running",
                        command="private", owner="private",purpose="private")
        init(self.db)

    def plan(self, *rows):
        self.path.write_text(json.dumps(dict(version=1, tasks=rows)),encoding="utf-8")

    def op(self, op="view", *args, **kwargs):
        return transact(op,*args, db=self.db,source=self.path,clock=lambda:self.env, **kwargs)

    def test_graph_integrity(self):
        for rows in ([task("AA")]*2,[task("AA", deps=["XX"])],
                     [task("AA",deps=["AA"])],[task("AA",deps=["BB"]),task("BB",deps=["AA"])],
                     [task("AA",lane="unknown")],[task("AA",priority=0)]):
            self.plan(*rows)
            with self.assertRaises((ValueError,CycleError)):
                self.op("take")

    def test_priority_and_parallel_independent_fallback(self):
        self.plan(task("AA",20),task("BB",5),task("CC",1,["AA"],lane="GPU"),
                  task("DD",1,hold="Approval",user_action="Approve delivery"),task("EE",1,["DD"]))
        self.assertEqual(self.op()["ready"],["AA","BB"])
        take = self.op("take")
        self.assertEqual(take["claim"],"AA")
        result = self.op("finish","AA",take["token"],"receipt one")
        self.assertEqual(result["claim"],"CC")
        self.assertEqual(result["next"],"BB")
        self.assertIn("unclaimed:BB",result["alerts"])
        self.assertEqual(self.op("take")["claim"],"BB")

    def test_hard_blocker_does_not_inherit_priority(self):
        self.plan(task("AA",20),task("BB",5),task("CC",1,["AA","DD"]),
                  task("DD",hold="Permission",user_action="Approve coverage"))
        self.assertEqual(self.op()["ready"],["BB","AA"])

    def test_deterministic_critical_path(self):
        self.plan(task("BB"),task("AA"),task("CC",deps=["BB"]),task("DD"))
        self.assertEqual(self.op()["ready"],["BB","AA","DD"])

    def test_diamond_and_block(self):
        self.plan(task("AA"),task("BB"),task("CC",1,["AA","BB"]),task("DD"))
        r = self.op("take")
        s = self.op("block","AA",r["token"],"private blocker",
                    gate=dict(owner="Provider",resume_when="New snapshot available"))
        self.assertEqual(s["claim"],"BB")
        self.assertEqual(self.op()["nodes"][0]["owner"],"Provider")
        self.assertNotIn("private",json.dumps(self.op()))
        t = self.op("finish","BB",s["token"],"private evidence")
        self.assertEqual(t["claim"],"DD")
        self.op("finish","DD",t["token"],"proof")
        w = self.op("resume","AA",None,"resolved")
        self.assertEqual(w["claim"],"AA")
        with self.assertRaises(ValueError):
            self.op("finish","AA",r["token"],"old response")
        self.assertEqual(self.op("finish","AA",w["token"],"proof")["claim"],"CC")

    def test_concurrent_audits_create_one_step_with_real_dependencies(self):
        self.plan(task("AA",20),task("BB",2,["AA"],lane="GPU",
                  factory_work=dict(id="PREP",title="Build runner",action="Verify selection",minutes=15)))
        self.assertEqual(self.op()["ready"],["AA"])
        with closing(sqlite3.connect(self.db)) as con:
            self.assertFalse(con.execute("select 1 from sqlite_master where name='prerequisites'").fetchall())
        with ThreadPoolExecutor(8) as pool:
            audits = list(pool.map(lambda _:self.op("audit"),range(12)))
        self.assertEqual([a["created"] for a in audits if "created" in a],[[{"id":"PREP","target":"BB"}]])
        self.assertTrue(all(not a["taken"] and a["next"]=="AA" for a in audits))
        init(self.db)
        self.assertNotIn("created", self.op("audit"))
        with closing(sqlite3.connect(self.db)) as con:
            self.assertEqual(con.execute("select count(*) from events where op='prerequisite'").fetchone()[0],1)
            self.assertEqual(con.execute("select id,target from prerequisites").fetchall(),[("PREP","BB")])
        a,p,b = self.op()["nodes"]
        self.assertEqual((a["effective"],p["lane"],p["prepares"],p["needs"]),(2,"CPU","BB",["AA"]))
        self.assertEqual(b["needs"],["AA","PREP"])
        token = self.op("take")["token"]
        step = self.op("finish","AA",token,"confirmed")
        self.assertEqual(step["claim"],"PREP")
        self.assertEqual(self.op("finish","PREP",step["token"],"proof")["claim"],"BB")
        self.assertNotIn("created", self.op("audit"))

    def test_factory_owned_runtime_obstacle_replaces_claim_and_protects_notes(self):
        self.plan(task("AA",1),task("BB",3))
        old = self.op("take")["token"]
        step = self.op("block","AA",old,"private path")
        self.assertEqual(step["claim"],"FIX-AA")
        self.assertEqual(private_claims(self.db)["FIX-AA"]["obstacle"],"private path")
        with self.assertRaises(ValueError):
            self.op("finish","AA",old,"stale worker")
        with self.assertRaises(ValueError):
            self.op("resume","AA",None,"skip")
        with self.assertRaises(ValueError):
            self.op("block","FIX-AA",step["token"],"loop")
        self.assertNotIn("private",json.dumps([step,self.op(),self.op("audit")]))
        child = self.op("block","FIX-AA",step["token"],"reason",
                        work=dict(id="TOOL",action="Use pinned build"))
        self.assertEqual(child["claim"],"TOOL")
        retry = self.op("finish","TOOL",child["token"],"verified")
        self.assertEqual(retry["claim"],"FIX-AA")
        self.assertEqual(self.op("finish","FIX-AA",retry["token"],"proof")["claim"],"AA")

    def test_later_decision_waits_for_generated_work_in_same_milestone(self):
        from unittest.mock import patch
        import factory_tasks
        self.plan(task("AA",factory_work="Check synthetic parity",hold="Real data",
                       user_action="Allow real data"),task("BB",deps=["AA"]))
        definitions = [dict(id="ONE",title="Test",action="Decide",goal="Accuracy",
                            sizes=["Small"],models=[],members=["AA","BB"])]
        path = self.path.with_name("milestones.json")
        path.write_text(json.dumps(definitions),encoding="utf-8")
        with patch.object(factory_tasks,"PLAN",self.path),patch.object(factory_tasks,"MILESTONES",path):
            self.assertEqual(self.op("audit")["next"],"PRE-AA")
            view = self.op()
            group, = view["milestones"]
            self.assertEqual((group["focus"],group["deliverables"]),("PRE-AA",["BB"]))
            self.assertNotIn("user_action",json.dumps(view))
            self.assertEqual(group["members"].count("PRE-AA"),1)
            step = self.op("take")
            self.assertNotIn("claim",self.op("finish","PRE-AA",step["token"],"proof"))
            view = self.op()
            self.assertEqual(view["milestones"][0]["user_action"],"Allow real data")
            self.assertEqual(view["nodes"][-1]["state"],"waiting")
            self.assertEqual(view["nodes"][-1]["blocked_by"],["AA"])

    def test_untyped_requirement_gets_one_safe_resolution_step(self):
        self.plan(task("AA",hold="Unknown requirement"))
        self.assertEqual(self.op("audit")["next"],"PRE-AA")
        step = self.op("take")
        report = self.op("finish","PRE-AA",step["token"],"evidence")
        self.assertIn("classify:AA",report["alerts"])
        self.assertNotIn("claim",report)
        self.assertNotIn("created",self.op("audit"))
        self.plan(task("AA"))
        self.assertEqual(self.op("take")["claim"],"AA")

    def test_existing_unclassified_receipt_stays_closed_after_recovery(self):
        self.plan(task("AA",1),task("BB",2))
        self.op("take")
        # Simulate the old local format with a private note and no gate type.
        with closing(sqlite3.connect(self.db)) as con, con:
            row = json.loads(con.execute("SELECT payload FROM tasks WHERE id='AA'").fetchone()[0])
            row.update(state="blocked",note="private condition")
            con.execute("UPDATE tasks SET payload=? WHERE id='AA'",(json.dumps(row),))
        self.assertEqual(self.op("audit")["created"],[dict(id="PRE-AA",target="AA")])
        self.assertNotIn("private",json.dumps(self.op()))
        step = self.op("take")
        result = self.op("finish","PRE-AA",step["token"],"needs confirmation")
        self.assertEqual(result["claim"],"BB")
        self.assertIn("classify:AA",result["alerts"])
        self.op("block","BB",result["token"],"private issue")
        self.assertEqual(private_claims(self.db)["AA"],row)
        self.assertNotIn("created",self.op("audit"))

    def test_pause_and_existing_reservations_cannot_be_bypassed(self):
        self.plan(task("AA"))
        active = self.op("take")
        self.plan(task("AA",factory_work="Extra work"))
        with self.assertRaises(ValueError):
            self.op("audit")
        self.plan(task("AA"),task("BB",factory_work="Prepare"))
        self.env["paused"] = True
        report = self.op("audit")
        self.assertEqual(report["created"],[dict(id="PRE-BB",target="BB")])
        self.assertIsNone(report["next"])
        self.assertEqual(private_claims(self.db)["AA"]["token"],active["token"])
        self.assertEqual(next(n for n in self.op()["nodes"] if n["id"]=="PRE-BB")["wait_for"],"pause")

    def test_extend_preparation_after_first_receipt_without_repeating_it(self):
        first = dict(id="BUILD",action="Verify path")
        second = dict(id="REVIEW",action="Inspect launcher")
        def declare(work):
            self.plan(task("AA",factory_work=work,hold="Scope",user_action="Approve coverage"))
        declare(first)
        step = self.op("take")
        self.op("finish","BUILD",step["token"],"paths match")
        declare([first,second])
        report = self.op("audit")
        self.assertEqual(report["created"],[dict(id="REVIEW",target="AA")])
        self.assertEqual(report["next"],"REVIEW")
        self.assertNotIn("user_action",json.dumps(self.op()))
        build,review,parent = self.op()["nodes"]
        self.assertEqual((build["state"],review["needs"],parent["needs"]),
                         ("done",["BUILD"],["BUILD","REVIEW"]))
        for invalid in ([second,first],[first,first],[]):
            declare(invalid)
            with self.assertRaises(ValueError):
                self.op("audit")
        declare([first,second])
        self.assertNotIn("created",self.op("audit"))

    def test_bad_gate_or_conflicting_definition_rolls_back(self):
        for gate in (dict(owner="Provider"),dict(owner="Factory",resume_when="Build"),
                     dict(owner="Provider",resume_when="Done",user_action="Approve")):
            self.plan(task("AA",hold="test",**gate))
            with self.assertRaises(ValueError):
                self.op("audit")
        self.plan(task("AA",factory_work="Build"),task("BB",factory_work=dict(id="AA",action="Check")))
        with self.assertRaises(ValueError):
            self.op("audit")
        self.plan(task("AA",factory_work=dict(action="Build",lane="GPU")))
        with self.assertRaises(ValueError):
            self.op("audit")
        self.plan(task("AA",factory_work="Build"))
        self.assertEqual(len(self.op("audit")["created"]),1)
        self.plan(task("AA",factory_work="Change"))
        with self.assertRaises(ValueError):
            self.op("audit")

    def test_contending_workers_and_restart(self):
        self.plan(task("AA"),task("BB"))
        with ThreadPoolExecutor(8) as pool:
            claims = list(pool.map(lambda _:self.op("take").get("claim"),range(12)))
        self.assertEqual(claims.count("AA"),1)
        self.assertEqual(claims.count(None),11)
        init(self.db)
        self.assertEqual(self.op("audit")["taken"],["AA=claimed"])
        self.assertFalse(self.op()["ready"])

    def test_stale_reservation_never_relaunched(self):
        self.plan(task("AA"),task("BB"))
        r = self.op("take")
        self.env["now"] += timedelta(minutes=11)
        self.assertIn("stale:AA",self.op("audit")["alerts"])
        self.assertNotIn("claim",self.op("take"))
        with self.assertRaises(ValueError):
            self.op("finish","AA",r["token"],"expired")
        self.op("renew","AA",r["token"],"verified unfinished work")
        self.assertEqual(self.op("audit")["taken"],["AA=claimed"])

    def test_external_queue_and_drift(self):
        self.plan(task("AA",lane="GPU"),task("BB"))
        self.env["live"][self.ticket] = self.job
        self.env["planned"] = {"AA","CC"}
        report = self.op("audit")
        self.assertEqual(report["alerts"],["missing-plan","unclaimed:BB","unlinked-gpu"])
        self.assertEqual(report["next"],"BB")

    def test_bound_receipt_and_privacy(self):
        self.plan(task("AA",lane="GPU"),task("BB",deps=["AA"]))
        r = self.op("take")
        with self.assertRaises(ValueError):
            self.op("finish","AA",r["token"],"fake")
        with self.assertRaises(ValueError):
            self.op("attach","AA",r["token"],self.ticket)
        self.env["live"][self.ticket] = self.job
        self.op("attach","AA",r["token"],self.ticket)
        view = json.dumps(self.op())
        self.assertNotIn("private",view)
        self.assertNotIn(r["token"],view)
        self.assertEqual(self.op("audit")["taken"],["AA=running"])
        self.env["live"].clear()
        self.assertIn("stale:AA",self.op()["alerts"])
        self.env["history"][self.ticket] = dict(self.job,state="finished",exit_code=1)
        self.assertFalse(self.op()["ready"])
        self.assertIn("failed:AA",self.op()["alerts"])
        self.env["history"][self.ticket]["exit_code"] = 0
        self.assertEqual(self.op()["ready"],["BB"])

    def test_pause_quiet_windows_and_gpu_claim(self):
        self.plan(task("AA",1,lane="GPU"),task("BB",4))
        self.env["paused"] = True
        self.assertNotIn("claim",self.op("take"))
        self.env["paused"] = False
        self.env["gpu_busy"] = True
        self.assertEqual(self.op()["ready"],["BB"])
        self.env["gpu_busy"] = False
        local = self.env["now"].astimezone().replace(tzinfo=None)
        self.env["windows"] = [(local+timedelta(minutes=5),local+timedelta(minutes=20),"all")]
        self.assertFalse(self.op()["ready"])
        self.env["windows"][0] = (*self.env["windows"][0][:2],"timing")
        self.assertEqual(self.op()["ready"],["AA","BB"])

    def test_running_gpu_does_not_hide_exhausted_cpu_backlog(self):
        self.plan(task("AA", lane="GPU", ticket=self.ticket), task("BB",deps=["AA"]))
        self.env["live"][self.ticket] = self.job
        self.assertIn("review-backlog", self.op("audit")["alerts"])
        self.assertEqual(self.op("audit")["taken"], ["AA=running"])
        self.env["now"] += timedelta(minutes=5)
        self.assertIn("stale:AA",self.op("audit")["alerts"])

    def test_invalid_graph_audit_survives_validation_failure(self):
        self.plan(task("AA",deps=["MISSING"]))
        with self.assertRaises(ValueError):
            self.op("audit")
        with closing(sqlite3.connect(self.db)) as con:
            self.assertEqual(con.execute("select op from events").fetchone()[0],"invalid")

    def test_upstream_and_user_holds(self):
        self.plan(task("AA",hold="needs data",owner="Campaign",resume_when="Counts available"),
                  task("BB",deps=["AA"],hold="needs access",owner="Provider",resume_when="Permitted"),
                  task("CC",deps=["AA","BB"]), task("DD",hold="decision",user_action="Choose A or B"),
                  task("EE",deps=["AA"],hold="review",user_action="Approve delivery"))
        nodes = {n["id"]:n for n in self.op()["nodes"]}
        self.assertEqual(nodes["CC"]["blocked_by"],["AA"])
        self.assertEqual(nodes["BB"]["blocked_by"],["AA"])
        self.assertEqual(nodes["BB"]["state"],"waiting")
        self.assertNotIn("owner",nodes["BB"])
        self.assertEqual(nodes["CC"]["wait_for"],"dependencies")
        self.assertNotIn("user_action",nodes["EE"])
        self.assertEqual(nodes["DD"]["user_action"],"Choose A or B")
        self.plan(task("AA",user_action="unblocked"))
        with self.assertRaises(ValueError):
            self.op()

    def test_cpu_times_never_use_lease_as_forecast(self):
        self.plan(task("AA"),task("BB"))
        r = self.op("take")
        now = self.env["now"]
        assigned = self.op()["nodes"][0]
        self.assertEqual(assigned["assigned_at"],now.isoformat(timespec="seconds"))
        self.assertNotIn("eta_at",assigned)
        self.env["now"] += timedelta(seconds=8)
        self.op("finish","AA",r["token"],"private proof")
        done, active = self.op()["nodes"]
        self.assertEqual(done["ended_at"],active["assigned_at"])
        self.assertNotIn("private",json.dumps(done))
        future = (now+timedelta(minutes=4)).isoformat()
        self.plan(task("AA"),task("BB",eta_at=future))
        self.assertIn("eta_at",self.op()["nodes"][1])
        self.env["now"] += timedelta(minutes=5)
        self.assertNotIn("eta_at",self.op()["nodes"][1])

    def test_queue_and_actual_clocks(self):
        self.plan(task("AA",lane="GPU",ticket=self.ticket))
        job = dict(self.job,state="waiting",expected_minutes=10)
        self.env["live"][self.ticket] = job
        queued = self.op()["nodes"][0]
        self.assertEqual(queued["state"],"queued")
        self.assertIn("queued_at",queued)
        self.assertNotIn("started_at",queued)
        job.update(state="running",started=job["created"])
        self.assertNotIn("eta_at",self.op()["nodes"][0])
        job["expected_minutes"] = 6
        self.assertIn("eta_at",self.op()["nodes"][0])
        self.env["live"].clear()
        self.env["history"][self.ticket] = dict(job,state="finished",exit_code=0,
            finished=(self.env["now"]+timedelta(minutes=5)).isoformat())
        done = self.op()["nodes"][0]
        self.assertIn("started_at",done)
        self.assertIn("ended_at",done)
        self.assertNotIn("eta_at",done)

    def test_failed_attempt_requires_explicit_completed_replacement(self):
        self.plan(task("AA", done="proof"), task("BB", done="replacement"))
        graph = self.op()
        a, b = graph["nodes"]
        a["state"] = "failed"
        spec = dict(id="ONE", title="Review", action="Compare", goal="Training speed",
                    sizes=["Tiny"], models=[], members=["AA", "BB"], outcome="Keep control")
        self.assertEqual(project(graph, [spec])[0]["state"], "failed")
        spec["superseded_by"] = {"AA": "BB"}
        group = project(graph, [spec])[0]
        self.assertEqual((group["state"], group["outcome"]), ("done", "Keep control"))
        self.assertEqual(group["superseded"], ["AA"])
        self.assertEqual(a["state"], "failed")
        b["state"] = "failed"
        self.assertEqual(project(graph, [spec])[0]["state"], "failed")
        for invalid in ({"AA": "ZZ"}, {"AA": "AA"}, {"AA": "BB", "BB": "AA"}):
            with self.assertRaises(ValueError):
                project(graph, [dict(spec, superseded_by=invalid)])

    def test_milestones_require_the_decision_and_unique_coverage(self):
        self.plan(task("AA",done="proof"), task("BB",deps=["AA"],hold="missing data",
                  owner="Provider",resume_when="Dataset available"),
                  task("CC",deps=["BB"]))
        graph = self.op()
        a = dict(id="ONE",title="Review",action="Verify",goal="Data quality",sizes=[],models=[],members=["AA"])
        b = dict(id="TWO",title="Decision",action="Measure",goal="Size reduction",sizes=["Medium","Tiny"],
                 models=[],members=["BB","CC"])
        groups = project(graph,[a,b])
        self.assertEqual(groups[1]["needs"],["ONE"])
        self.assertEqual(groups[1]["state"],"held")
        self.assertEqual(groups[1]["focus"],"BB")
        self.assertEqual(groups[1]["deliverables"],["CC"])
        self.assertEqual(groups[1]["sizes"],["Medium","Tiny"])
        self.assertEqual(groups[1]["goal"],"Size reduction")
        self.assertEqual(graph["nodes"][2]["milestone"],"TWO")
        with self.assertRaises(ValueError):
            project(graph,[a,dict(b,action=" ")])
        with self.assertRaises(ValueError):
            project(graph,[a,dict(b,models="unknown")])
        with self.assertRaises(ValueError):
            project(graph,[a,dict(b,sizes=["uncertain"])])
        with self.assertRaises(ValueError):
            project(graph,[a])
        with self.assertRaises(ValueError):
            project(graph,[a,dict(b,members=["AA","BB","CC"])])
        with self.assertRaises(CycleError):
            project(graph,[dict(a,members=["AA","CC"]),dict(b,members=["BB"])])

    def test_graph_structure_review_is_advisory_and_evidence_based(self):
        graph = dict(nodes=[dict(id="AA", needs=[]), dict(id="BB", needs=[]),
                            dict(id="CC", needs=["MISSING"]), dict(id="DD", needs=[])])
        definitions = [dict(id="ONE", title="Prepare fixture", action="Check the inputs", members=["AA"]),
                       dict(id="TWO", title="Independent comparison", action="Decide the next step", members=["BB","DD"])]
        reviews = review_milestones(graph, definitions)
        kinds = {(r["kind"], r["id"]) for r in reviews}
        self.assertIn(("missing-assignment", "CC"), kinds)
        self.assertIn(("orphaned-task", "CC"), kinds)
        self.assertIn(("isolated-task", "BB"), kinds)
        self.assertIn(("possible-superficial-milestone", "ONE"), kinds)
        self.assertNotIn(("possible-superficial-milestone", "TWO"), kinds)
        definitions[0]["action"] = "Decide whether the fixture is ready"
        self.assertNotIn(("possible-superficial-milestone", "ONE"),
                         {(r["kind"], r["id"]) for r in review_milestones(graph, definitions)})

    def test_missing_assignment_does_not_block_independent_work(self):
        from unittest.mock import patch
        import factory_tasks
        self.plan(task("AA"), task("BB"))
        definitions = [dict(id="ONE", title="Decision", action="Decide", goal="Accuracy",
                            sizes=["Small"], models=[], members=["AA"])]
        milestones = self.path.with_name("milestones.json")
        milestones.write_text(json.dumps(definitions), encoding="utf-8")
        with patch.object(factory_tasks, "PLAN", self.path), patch.object(factory_tasks, "MILESTONES", milestones):
            audit = self.op("audit")
            self.assertIn("BB", [r["id"] for r in audit["reviews"] if r["kind"] == "missing-assignment"])
            self.assertIn("missing-milestone", audit["alerts"])
            view = self.op()
            self.assertEqual({n["id"] for n in view["nodes"]}, {"AA", "BB"})
            self.assertNotIn("milestones", view)
            self.assertEqual(self.op("take")["claim"], "AA")

    def test_failed_write_rolls_back_and_audit_persists(self):
        self.plan(task("AA"),task("BB",deps=["AA"]))
        r = self.op("take")
        with self.assertRaises(ValueError):
            self.op("finish","AA",r["token"],"")
        for _ in range(2):
            self.assertEqual(self.op("audit")["taken"],["AA=claimed"])
        with closing(sqlite3.connect(self.db)) as con:
            self.assertEqual(con.execute("select count(*) from events where op='audit'").fetchone()[0],2)
        self.plan(task("AA",lane="GPU"))
        with self.assertRaises(ValueError):
            self.op("take")


if __name__=="__main__":
    unittest.main()

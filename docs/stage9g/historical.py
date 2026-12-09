"""Construct authenticated historical H preservation and LQR/BC parity inventories."""

from pathlib import Path

from docs.stage9d import evaluate
from docs.stage9e import protocol as old_e
from docs.stage9f import protocol as old_f
from docs.stage9f import diagnosis
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def archived_trace(row):
    path = Path(row["trace"])
    if phys.sha256_file(path)!=row["sha256"]:
        raise ValueError(f"Archived trajectory changed: {path}")
    return archive(path)


def inventories():
    cases = evaluate.cases(evaluate.protocol.load())
    ledger = legacy.read(old_e.D_RUN/"evaluation"/"summary.json")["rows"]
    index = {(r["label"],r["group"],r["name"]):r for r in ledger}
    labels = ("lqr","bc_66","bc_67","bc_68")
    tasks = [
        (f"stage9a_{group}",record,label,old_e.CLEAN,0,index[label,group,record["profile"]["name"]],"native")
        for group in evaluate.OLD_GROUPS for record in cases[group] for label in (*labels,"expert")]
    tasks.extend((f"stage9d_{group}",record,"expert",old_e.CLEAN,0,
                  index["expert",group,record["profile"]["name"]],"native")
                 for group in ("stage9c_holds","stage9c_nominal","independent") for record in cases[group])
    for stage,run,phases,frozen in (
        ("stage9e",diagnosis.E_RUN,("clean","paired"),old_e.load()["payload"]["cases"]+old_e.negative_controls()),
        ("stage9f",Path("runs/stage9f_estimation.4YngIktc/reconciled_v2"),("confirmation",),
         old_f.load()["payload"]["confirmation"])):
        lookup = {r["profile"]["name"]:r for r in frozen}
        for phase in phases:
            for row in legacy.read(run/phase/"summary.json")["rows"]:
                if row["controller"]!="expert" or row["setting"] not in ("clean","delay_10ms"):
                    continue
                delay = int(row["setting"]=="delay_10ms")
                name = f"{stage}_{'delay' if delay else 'clean'}"
                rule = old_e.setting("delay_10ms",delay=1) if stage=="stage9f" and delay else (
                    old_f.OLD_DELAY if delay else old_e.CLEAN)
                tasks.append((name,lookup[row["case"]],"expert",rule,0,row,"measurement"))
    return tasks


PHYSICAL_CONTROL = ("observation","action","cmd_nm","ctrl","force","left_nm","right_nm",
                    "left_n","right_n","min_left_n","min_right_n","max_pitch_deg","max_tilt_deg",
                    "torso_contact","leg_contact","both_off_substeps","termination_reason")


def exact(raw,old,native):
    if any(raw[k]!=old[k] for k in ("initial","samples","terminated","truncated")
           if k in old):
        return False
    try:
        for a,b in zip(raw["controls"],old["controls"],strict=True):
            if native:
                # Stage 8.1 and 9A use older witness schemas. Preserve every
                # shared physical field, plus substeps when the archive has them.
                if any(a[k]!=b[k] for k in PHYSICAL_CONTROL if k in b):
                    return False
                if b.get("substeps") and a["substeps"]!=b["substeps"]:
                    return False
            elif a!=b:
                return False
    except ValueError:
        return False
    return native or raw["stage9e"]==old["stage9e"]

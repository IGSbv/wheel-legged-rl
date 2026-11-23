"""Numerical sufficiency and prior-demo correction-bound audit."""

import argparse
from pathlib import Path

import numpy as np

from controllers.balance_controller import BalanceGains
from controllers.command_imitation import feature_vector
from controllers.reference_tracking import Reference
from docs.stage9d import collect, protocol
from docs.stage9d.controller import StartupBlend
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def alias():
    held=np.zeros(10,dtype=np.float32)
    held[2]=.0625
    moving=held.copy()
    moving[3:5]=.140625,1.5625
    a=Reference(.40,0.,0.,0.,0.,True)
    b=Reference(.40,0.,.140625,0.,None,False)
    f1,f2=(feature_vector(o,r,0.) for o,r in ((held,a),(moving,b)))
    np.testing.assert_array_equal(f1,f2)
    h=collect.teacher(.09)
    h.predict(held,Reference(0.,0.,0.,0.,0.,True))
    active=8.*float(h.predict(held,a)[0])
    moving_nm=8.*float(collect.teacher(.09).predict(moving,b)[0])
    np.testing.assert_allclose(active-moving_nm,.2544,atol=1e-7,rtol=0.)
    return {"six_features":f1.tolist(),"held_nm":active,"moving_nm":moving_nm,
            "hold_blends":[1.,0.],"torque_gap_nm":active-moving_nm}


def estimate(x):
    g=BalanceGains()
    pitch,rate,error,v,rolling,old,b=map(float,x)
    p=np.clip(14.*error,-.17,.17)
    h=b*np.clip(p-g.kp_x*error+24.*(v+.055*p),-.36,.36)
    raw=(g.kp_pitch*pitch+g.kd_pitch*rate+g.kp_x*error+g.kd_x*v
         -g.kv_wheel*(rolling+v/.09)+g.kp_x*old+h)
    return float(np.float32(np.clip(raw/8.,-1.,1.)))*8.


def prior():
    manifest=legacy.read(protocol.C_ROOT/"demonstration_examples/manifest.json")
    peak=np.zeros(3)
    naive=np.zeros(3,dtype=int)
    unscaled=np.zeros(3)
    peak_base_gap=np.zeros(3)
    n=active=0
    maximum=0.
    expert_peak=0.
    for row in manifest["files"]:
        f=Path(row["path"])
        if phys.sha256_file(f)!=row["sha256"]:
            raise ValueError("Archived Stage 9C example has changed")
        raw=archive(f)
        clock=StartupBlend()
        for cell in raw["rows"]:
            o=np.asarray(cell["observation"],dtype=np.float32)
            ref=Reference(**cell["pre_action"]["reference"])
            b=clock.update(o,ref)
            if b!=cell["hold_ramp"]:
                raise ValueError("H startup timing has diverged")
            n+=1
            if b==0.:
                continue
            active+=1
            six=np.asarray(cell["stage9a_features"],dtype=np.float32)
            target=cell["applied_wheel_torque_nm"][0]
            expected=estimate([*six,b])
            maximum=max(maximum,abs(expected-target))
            expert_peak=max(expert_peak,abs(target))
            actual_delta=abs(target-np.array([8.*float(a.command(six)[0][0]) for a in collect.actors()]))
            peak=np.maximum(peak,actual_delta)
            unscaled=np.maximum(unscaled,actual_delta/b)
            naive+=actual_delta>.4*b
            peak_base_gap=np.maximum(peak_base_gap,abs(target-np.array(
                [8.*float(a.command(six)[0][0]) for a in collect.actors()])
                -cell["recovery"]["hold_correction_nm"]))
    if maximum>2e-6 or np.any(peak>.40):
        raise ValueError("Active seven-feature sufficiency or final correction bound unverified")
    return {"rows":n,"active_rows":active,"active_max_reconstruction_nm":maximum,
            "seed_order":list(protocol.SEEDS),"max_real_residual_nm":peak.tolist(),
            "max_residual_divided_by_blend_nm":unscaled.tolist(),
            "unattainable_with_literal_b_times_040":naive.tolist(),
            "max_base_mismatch_nm":peak_base_gap.tolist(),"max_teacher_abs_applied_nm":expert_peak}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    doc={"alias":alias(),"archive":prior(),"protocol_sha256":protocol.load()["sha256"]}
    phys.write_json(args.output,doc)
    print(doc,flush=True)


if __name__=="__main__":
    main()

"""Finite-difference the actual 10 ms MuJoCo cycle with the active hold law."""

import argparse
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from controllers.reference_tracking import Reference, ReferenceLQR
from docs.stage9c.controller import hold_terms
from rl.envs.wheel_legged_balance import WheelLeggedBalanceEnv
from scripts import run_stage8 as phys


def linearize(cap, epsilon):
    env = WheelLeggedBalanceEnv()
    tracker = ReferenceLQR(.09)
    ref = Reference(0.,0.,0.,0.,0.,True)
    env.reset(seed=934310, options={"init_pitch_rad":0.})
    model, data = env.model, env.data
    for _ in range(200):
        env.step(tracker.predict(env._get_obs(), ref))
    base_q, base_v = data.qpos.copy(), data.qvel.copy()
    n = model.nv

    def cycle(delta):
        env.reset(seed=934310, options={"init_pitch_rad":0.})
        position = base_q.copy()
        mujoco.mj_integratePos(model, position, delta[:n], 1.)
        data.qpos[:] = position
        data.qvel[:] = base_v + delta[n:]
        mujoco.mj_forward(model, data)
        obs = env._get_obs()
        correction = hold_terms(float(obs[2]),float(obs[3]),cap,1.)[0] if cap else 0.
        target = replace(ref,x_m=-correction/tracker.stationary.gains.kp_x)
        env.step(tracker.predict(obs,target))
        tangent = np.empty(n)
        mujoco.mj_differentiatePos(model,tangent,1.,base_q,data.qpos)
        return np.r_[tangent,data.qvel-base_v]

    matrix = np.column_stack([(cycle(a)-cycle(-a))/(2.*epsilon) for a in np.eye(2*n)*epsilon])
    poles,vectors = np.linalg.eig(matrix)
    rates = np.log(np.maximum(abs(poles),np.finfo(float).tiny))/.01
    slow_x = np.flatnonzero((rates < -.001)&(abs(vectors[0])>1e-4)&(abs(poles.imag)<1e-8))
    x_mode = int(slow_x[np.argmax(rates[slow_x])])
    pitch = (rates<-.001)&(abs(vectors[4])>1e-4)&(np.arange(2*n)!=x_mode)
    return {"hold_cap_nm":cap,"epsilon":epsilon,"matrix":matrix.tolist(),
            "poles":[[float(v.real),float(v.imag)] for v in poles],
            "x_decay_per_s":float(rates[x_mode]),"x_pole":float(poles[x_mode].real),
            "next_pitch_decay_per_s":float(max(rates[pitch])),
            "largest_nonneutral":float(max(abs(poles[abs(poles-1.)>1e-6])))}


def signed_input_step(torque):
    env = WheelLeggedBalanceEnv()
    env.reset(seed=934310,options={"init_pitch_rad":0.})
    original = ReferenceLQR(.09)
    reference = Reference(0.,0.,0.,0.,0.,True)
    for _ in range(200):
        env.step(original.predict(env._get_obs(),reference))
    obs = env._get_obs()
    env.step(np.asarray([torque/8.],dtype=np.float32))
    after = env._get_obs()
    return {"torque_nm":torque,"changes_first_10ms":(after[:5]-obs[:5]).tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    args=parser.parse_args()
    modes = [linearize(cap,epsilon) for cap in (0.,.170) for epsilon in (1e-5,1e-6)]
    phys.write_json(args.path,{"modes":modes,"input_steps":[signed_input_step(u) for u in (-.1,.1)]})
    for m in modes:
        print(m["hold_cap_nm"],m["epsilon"],m["x_decay_per_s"],m["next_pitch_decay_per_s"])


if __name__=="__main__":
    main()

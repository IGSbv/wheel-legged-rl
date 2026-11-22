"""Reconstruct the archived failed stop and linearize the sampled MuJoCo hold."""

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np

from controllers.reference_tracking import Reference, ReferenceLQR
from docs.stage4 import plots
from rl.envs.wheel_legged_balance import WheelLeggedBalanceEnv
from scripts.run_stage8 import DT, tracking_metrics, write_json

ARCHIVE = Path("runs/stage8_release.D9a6vYCr/confirmation/brake_to_stop.json.gz")
GAINS = (0., .56, 1.12, 2.24)


def sampled_linearization(extra_gain, epsilon):
    """Central differences of one closed-loop 10 ms cycle with actual posture."""
    env = WheelLeggedBalanceEnv()
    tracker = ReferenceLQR(.09)
    reference = Reference(0., 0., 0., 0., 0., True)
    env.reset(seed=811024, options={"init_pitch_rad": 0.})
    model, data = env.model, env.data
    for _ in range(200):
        env.step(tracker.predict(env._get_obs(), reference))
    trim = data.qpos.copy()
    velocity = data.qvel.copy()
    x_dof = model.joint("root").dofadr.item()
    pitch_dof = x_dof + 4
    kp = tracker.stationary.gains.kp_x
    size = model.nv

    def cycle(delta):
        env.reset(seed=811024, options={"init_pitch_rad": 0.})
        qpos = trim.copy()
        mujoco.mj_integratePos(model, qpos, delta[:size], 1.)
        data.qpos[:] = qpos
        data.qvel[:] = velocity + delta[size:]
        mujoco.mj_forward(model, data)
        observation = env._get_obs()
        # At the hold equilibrium the limiter is inactive. Shift the observed
        # position supplied to the old feedback by extra_gain / old_gain.
        target = replace(reference, x_m=-float(observation[2])*extra_gain/kp)
        env.step(tracker.predict(observation, target))
        tangent = np.empty(size)
        mujoco.mj_differentiatePos(model, tangent, 1., trim, data.qpos)
        return np.r_[tangent, data.qvel - velocity]

    axes = np.eye(2*size) * epsilon
    matrix = np.column_stack([(cycle(axis)-cycle(-axis))/(2*epsilon) for axis in axes])
    poles, vectors = np.linalg.eig(matrix)
    rates = np.log(np.maximum(np.abs(poles), np.finfo(float).tiny))/DT
    # The X mode is the nearest decaying real pole with a nonzero torso
    # X state. Near-unity gauge modes are excluded.
    mask = (rates < -1e-3) & (abs(poles.imag) < 1e-8) & (abs(vectors[x_dof]) > 1e-4)
    which = np.flatnonzero(mask)
    if not len(which):
        raise ValueError("No decaying torso X mode found")
    index = which[np.argmax(rates[which])]
    mode = vectors[:, index] / vectors[x_dof, index]
    return {
        "extra_gain_nm_per_m": extra_gain, "epsilon": epsilon, "matrix": matrix.tolist(),
        "poles": [[float(p.real), float(p.imag)] for p in poles],
        "max_pole_magnitude": float(max(abs(poles))),
        "x_decay_per_s": float(rates[index]), "x_sample_pole": float(poles[index].real),
        "mode_v_per_x_s_inv": float(mode[size+x_dof].real),
        "mode_pitch_per_x_rad_per_m": float(mode[pitch_dof].real),
        "largest_nonneutral_pole": float(max(abs(poles[abs(poles-1.) > 1e-6]))),
        "nearest_other_pitch_mode_per_s": float(max(rates[(rates < -1e-3) &
            (np.arange(len(rates)) != index) & (abs(vectors[pitch_dof]) > 1e-4)])),
    }


def reconstruct(raw):
    result = tracking_metrics(raw)
    assert result["reasons"] == ["hold_settle"]
    hold, = result["holds"]
    env = WheelLeggedBalanceEnv()
    tracker = ReferenceLQR(.09)
    gains = tracker.stationary.gains
    rows = []
    for i, state in enumerate(raw["samples"]):
        ref = Reference(**state["reference"])
        env.data.qpos[:] = state["qpos"]
        env.data.qvel[:] = state["qvel"]
        observation = env._get_obs()
        error = observation.copy()
        error[2] -= ref.x_m
        error[3] -= ref.vx_m_s
        error[4] -= ref.vx_m_s/.09
        parts = [float(value)*gain for value, gain in zip(
            error[:5], (gains.kp_pitch, gains.kd_pitch, gains.kp_x, gains.kd_x, -gains.kv_wheel), strict=True)]
        control = raw["controls"][i] if i < len(raw["controls"]) else None
        if control is not None and float(tracker.predict(observation, ref)[0])*8 != control["cmd_nm"]:
            raise ValueError(f"Archived torque differs at tick {i}")
        rows.append({
            **state, "pitch_rate_deg_s": float(np.degrees(env._pitch_rate())),
            "x_error_m": state["x_m"]-ref.x_m, "v_error_m_s": state["vx_m_s"]-ref.vx_m_s,
            "torque_components_nm": parts, "clipped_nm": None if not control else control["cmd_nm"],
            "measured_torque_nm": None if not control else [control["left_nm"], control["right_nm"]],
            "saturated": None if not control else abs(control["cmd_nm"]) >= 7.999,
            "wheel_load_min_n": None if not control else [control["min_left_n"], control["min_right_n"]],
            "reference_mode": "hold" if ref.holding else ("approach" if ref.hold_x_m is not None else "travel"),
        })
    onset = round(hold["onset_s"]/DT)
    first = round(hold["hold_begin_s"]/DT)
    deadline = first+750
    assert all(row["reference"]["x_m"] == hold["target_m"] and row["reference"]["vx_m_s"] == 0.
               and row["reference"]["ax_m_s2"] == 0. for row in rows[first:])
    t, ex = np.array([(r["reference"]["time_s"], r["x_error_m"]) for r in rows]).T
    selection = (t >= 9.) & (t <= 14.)
    decay, intercept = np.polyfit(t[selection], np.log(ex[selection]), 1)
    residual = np.log(ex[selection]) - (decay*t[selection]+intercept)
    return rows, {
        "hold": hold, "late_fit_window_s": [9., 14.], "late_decay_per_s": float(decay),
        "late_tau_s": float(-1/decay), "late_log_fit_rms": float(np.sqrt(np.mean(residual**2))),
        "snapshots": {key: rows[i] for key,i in {
            "stop_command": onset, "reference_hold": first,
            "speed_band": first+round(hold["speed_settle_after_hold_s"]/DT),
            "deadline": deadline, "position_band": first+round(hold["settle_after_hold_s"]/DT),
            "final": len(rows)-1}.items()},
        "max_torque_step_near_hold_nm": max(abs(rows[i]["clipped_nm"]-rows[i-1]["clipped_nm"])
                                           for i in range(first-5,first+6)),
    }


def plot_diagnosis(rows, target):
    t = np.array([r["reference"]["time_s"] for r in rows])
    tx = t[:-1]
    ticks = [(float(s),str(s)) for s in (0, 3, 6, 9, 12, 15)]
    def series(key):
        return np.asarray([r[key] for r in rows])
    def ref(key):
        return np.asarray([r["reference"][key] for r in rows])
    pitch = series("pitch_deg")
    torque = np.array([r["measured_torque_nm"] for r in rows[:-1]])
    components = np.asarray([r["torque_components_nm"] for r in rows[:-1]]).T
    load = np.array([r["wheel_load_min_n"] for r in rows[:-1]])
    colors = {"actual":"#245890","ref":"#343741","x":"#aa4f26","v":"#734690",
              "pitch":"#2a8151","rate":"#986917","spin":"#777777"}
    panels = (
        ("Global X (m)", [("actual",t,series("x_m"),True),("ref",t,ref("x_m"),False)], ()),
        ("Longitudinal speed (m/s)", [("actual",t,series("vx_m_s"),True),("ref",t,ref("vx_m_s"),False)], (0,)),
        ("Position error (mm)", [("x",t,1000*series("x_error_m"),True)], (-10,10)),
        ("Velocity error (mm/s)", [("v",t,1000*series("v_error_m_s"),True)], (-10,10)),
        ("Torso pitch (°)", [("pitch",t,pitch,True)], (0,)),
        ("Torso pitch rate (°/s)", [("rate",t,series("pitch_rate_deg_s"),True)], (0,)),
        ("Torque contributions (N·m)", [(k,tx,y,k=="x") for k,y in zip(
            ("pitch","rate","x","v","spin"),components,strict=True)], (0,)),
        ("Command and measured torque (N·m)", [("actual",tx,torque[:,0],True),
                                                  ("ref",tx,series("clipped_nm")[:-1].astype(float),False)], (0,)),
        ("Minimum wheel loads (N)", [("pitch",tx,load[:,0],True),("x",tx,load[:,1],False)], (25,)),
    )
    svg = plots.start("Stage 8 archived stop failure",
                      "Measured blue · reference dark · position orange · velocity purple · pitch green · pitch rate ochre · spin grey",
                      1225, 608)
    original = plots.COLORS
    plots.COLORS = colors
    try:
        for i,(name,curves,guides) in enumerate(panels):
            x,y,width,height=60+404*(i%3),87+167*(i//3),340,110
            for mark in (5.35,6.54,6.70,14.04,14.23):
                px=x+width*mark/t[-1]
                svg.append(f'<path d="M{px:.1f},{y}v{height}" stroke="#99a3ad" stroke-dasharray="3 4"/>')
            plots.plot(svg,(x,y,width,height),name,curves,ticks,t[-1],guides=guides)
    finally:
        plots.COLORS = original
    svg.append('<text x="610" y="585" text-anchor="middle" font-size="12">'
               'Time (s) · dashed lines mark stop, hold, speed band, deadline and position band.</text>')
    plots.finish(svg,target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", type=Path, default=Path("docs/stage8_1/diagnosis.svg"))
    args = parser.parse_args()
    with gzip.open(ARCHIVE,"rt") as f:
        raw=json.load(f)
    rows, summary = reconstruct(raw)
    summary["modes"] = [sampled_linearization(g, eps) for g in GAINS for eps in (1e-6,1e-5)]
    with gzip.open(args.output/"reconstructed.json.gz","xt") as f:
        json.dump(rows,f,allow_nan=False,separators=(",",":"))
    write_json(args.output/"diagnosis.json",summary)
    plot_diagnosis(rows,args.plot)
    print("archive late decay", summary["late_decay_per_s"])
    for r in summary["modes"]:
        print(r["extra_gain_nm_per_m"],r["epsilon"],r["x_decay_per_s"],
              r["mode_v_per_x_s_inv"],r["mode_pitch_per_x_rad_per_m"],r["largest_nonneutral_pole"])


if __name__=="__main__":
    main()

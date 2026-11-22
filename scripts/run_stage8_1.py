"""Develop, freeze and evaluate the bounded Stage 8.1 hold correction."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path

import numpy as np

from controllers.hold_position_tracking import BLEND_SECONDS, SUPPLEMENT_LIMIT_NM, HoldPositionLQR
from controllers.reference_tracking import LongitudinalReference, Reference
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.provenance import mjcf_hash, source_hash
from scripts import run_stage8 as base

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT/"docs/stage8/confirmation_v1.json"
ORIGINAL_FILE_SHA = "45a3766a5255aa2ba578720c7dc7a68062d56d34349af822ea8dea80f050d703"
ORIGINAL_GRADER_SHA = "a7a6b918f24aa3af7afb09d0541f6ee01564ffcda849b86326c1913806983194"
ORIGINAL_SUITE_SHA = "414f203ab5a4583372dc27937296da0fced39d692f0e11c1941ecf2c1cdbcd35"
ORIGINAL_ARCHIVE = ROOT/"runs/stage8_release.D9a6vYCr/confirmation"
CONFIRMATION = ROOT/"docs/stage8_1/confirmation_v1.json"
VERSION = "stage8-1-bounded-hold-v1"
CANDIDATES = (0., .56, 1.12, 2.24)
DEVELOPMENT_MARGIN_S = 6.25
scenario = base.scenario
DEVELOPMENT = (
    scenario("stop_forward", 1620, [(0,"speed",.128),(493,"speed",0.)], x=-.014, pitch=.8),
    scenario("stop_reverse", 1680, [(0,"speed",-.133),(526,"speed",0.)], x=.021, pitch=-.75),
    scenario("short_move", 1050, [(13,"position",.079)], x=-.009, pitch=-.35),
    scenario("long_move", 1860, [(20,"position",-.556)], x=.016, pitch=.45),
    scenario("reversal_forward_reverse", 2260, [(5,"speed",.127),(582,"speed",-.139),(1244,"speed",0.)],
             x=.04, pitch=-.55, cruise=[1050,1244,-.139]),
    scenario("reversal_reverse_forward", 2190, [(0,"speed",-.131),(554,"speed",.137),(1198,"speed",0.)],
             x=-.034, pitch=.55, cruise=[993,1198,.137]),
    scenario("return_origin", 2690, [(27,"position",.381),(1144,"position",0.)], x=.019, pitch=.62),
    scenario("pitch_disturbance", 920, [(0,"speed",.109)], x=-.021, pitch=2.45, speed=.029,
             cruise=[740,920,.109]),
    scenario("velocity_disturbance", 1090, [(0,"speed",-.107)], x=.024, pitch=-1.48, speed=.036,
             cruise=[900,1090,-.107]),
    scenario("stationary", 815, x=.019, pitch=-.42, reference_x=.017),
)


def novel_profiles():
    return (
        scenario("short_forward_stop", 1510, [(12,"speed",.097),(468,"speed",0.)], x=.008, pitch=-.29),
        scenario("fast_forward_stop", 1780, [(0,"speed",.139),(527,"speed",0.)], x=-.016, pitch=.92),
        scenario("short_reverse_stop", 1520, [(22,"speed",-.093),(456,"speed",0.)], x=.017, pitch=.33),
        scenario("fast_reverse_stop", 1790, [(0,"speed",-.138),(503,"speed",0.)], x=-.032, pitch=-.86),
        scenario("short_position_hold", 1120, [(0,"position",-.092)], x=-.013, pitch=.38),
        scenario("long_position_hold", 1910, [(17,"position",.523)], x=-.024, pitch=-.63),
        scenario("forward_reverse_stop", 2280, [(10,"speed",.143),(613,"speed",-.136),(1206,"speed",0.)],
                 x=.011, pitch=.31, cruise=[1020,1206,-.136]),
        scenario("reverse_forward_stop", 2210, [(17,"speed",-.126),(573,"speed",.141),(1172,"speed",0.)],
                 x=-.033, pitch=-.27, cruise=[997,1172,.141]),
        scenario("return_from_negative", 2750, [(11,"position",-.429),(1148,"position",0.)],
                 x=.014, pitch=.23),
        scenario("pitch_disturbed_brake", 1900, [(9,"speed",-.118),(661,"speed",0.)],
                 x=-.025, pitch=2.67, speed=-.031),
        scenario("velocity_disturbed_brake", 1850, [(0,"speed",.108),(628,"speed",0.)],
                 x=.027, pitch=-1.24, speed=-.042),
        scenario("initial_hold", 870, x=-.038, pitch=-.59, reference_x=-.032),
    )


def setting(gain):
    return {"controller": VERSION, "extra_kp_nm_per_m": gain,
            "blend_s": BLEND_SECONDS, "supplement_cap_nm": SUPPLEMENT_LIMIT_NM}


def read(path):
    return json.loads(path.read_text())


def original_suite():
    if base.sha256_file(ORIGINAL) != ORIGINAL_FILE_SHA or base.sha256_file(Path(base.__file__)) != ORIGINAL_GRADER_SHA:
        raise ValueError("Stage 8 original suite or scoring source changed")
    bundle = read(ORIGINAL)
    p = bundle["payload"]
    if (bundle["sha256"] != ORIGINAL_SUITE_SHA or base.canonical_digest(p) != ORIGINAL_SUITE_SHA
            or p["model_sha1"] != mjcf_hash() or p["acceptance"] != base.ACCEPTANCE or p["limits"] != base.LIMITS):
        raise ValueError("Stage 8 original payload or model changed")
    return bundle


def freeze_records(profiles, seed_start):
    env = WheelLeggedBalanceEnv()
    records = []
    for seed, profile in enumerate(profiles, seed_start):
        base.validate_profile(profile)
        records.append({"profile": profile, "seed": seed, "initial": base.initialize(env, profile, seed)})
    return records


def simulate(record, gain):
    profile, seed, frozen = record["profile"], record["seed"], record["initial"]
    base.validate_profile(profile)
    env = WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=profile["steps"]))
    initial = base.initialize(env, profile, seed, frozen=frozen)
    if initial != frozen:
        raise ValueError("Frozen initial state or loads changed")
    radius = float(env.model.geom("wheel_left_geom").size[0])
    if radius != float(env.model.geom("wheel_right_geom").size[0]):
        raise ValueError("Tracking assumes equal wheel radii")
    tracker = HoldPositionLQR(radius, gain)
    ref = LongitudinalReference(profile["initial_reference_x_m"],
                                speed_limit=base.SPEED_LIMIT, acceleration_limit=base.ACCEL_LIMIT)
    commands = {c[0]: c for c in profile["commands"]}
    observation = env._get_obs()
    states = [base.reference_state(env, ref.sample)]
    controls = []
    terminated, truncated = False, False
    for tick in range(profile["steps"]):
        if tick in commands:
            base.apply_command(ref, commands[tick])
            states[-1]["reference"] = asdict(ref.sample)
        action = tracker.predict(observation, ref.sample)
        diagnostic = {
            "observation": observation.tolist(), "blend": tracker.blend,
            "supplement_nm": tracker.supplement_nm,
        }
        observation, _, terminated, truncated, info = env.step(action)
        events = info["substep_events"]
        controls.append({
            **diagnostic, "action": float(info["action_normalised"]), "cmd_nm": info["wheel_tau_Nm"],
            "ctrl": env.data.ctrl.tolist(), "force": env.data.actuator_force.tolist(),
            "left_nm": info["actuator_force_wheel_L"], "right_nm": info["actuator_force_wheel_R"],
            "left_n": info["fN_L_N"], "right_n": info["fN_R_N"],
            "min_left_n": events["min_fN_L"], "min_right_n": events["min_fN_R"],
            "max_pitch_deg": float(np.degrees(events["max_pitch_abs"])),
            "max_tilt_deg": float(np.degrees(events["max_tilt_rad"])),
            "torso_contact": info["torso_contact"] or events["torso_contact_ever"],
            "leg_contact": info["leg_contact"] or events["leg_contact_ever"],
            "both_off_substeps": events["wheels_off_substep_count"],
            "termination_reason": info["termination_reason"],
        })
        states.append(base.reference_state(env, ref.advance()))
        if terminated or truncated:
            break
    return {**record, "settings": setting(gain), "samples": states, "controls": controls,
            "terminated": terminated, "truncated": truncated}


def metrics(raw, record, gain, acceptance):
    """Use untouched Stage 8 verdicts and verify the new action telemetry."""
    try:
        if any(raw[key] != record[key] for key in ("profile", "seed", "initial")) or raw["settings"] != setting(gain):
            raise ValueError("Trace configuration or hold controller mismatch")
        row = base.tracking_metrics(raw, acceptance)
        samples, controls = raw["samples"], raw["controls"]
        env = WheelLeggedBalanceEnv()
        radius = float(env.model.geom("wheel_left_geom").size[0])
        tracker = HoldPositionLQR(radius, gain)
        for tick, (state, control) in enumerate(zip(samples[:-1], controls, strict=True)):
            env.data.qpos[:] = state["qpos"]
            env.data.qvel[:] = state["qvel"]
            obs = env._get_obs()
            if (obs.tolist() != control["observation"]
                    or float(np.degrees(env._pitch())) != state["pitch_deg"]):
                raise ValueError(f"Observation or pitch differs from saved state at tick {tick}")
            ref = Reference(**state["reference"])
            action = tracker.predict(obs, ref)
            if (tracker.blend != control["blend"] or tracker.supplement_nm != control["supplement_nm"]
                    or control["action"] != float(action[0])):
                raise ValueError(f"Actuation differs from frozen hold law at tick {tick}")
            env._prev_action = float(action[0])
            previous_pitch = abs(state["pitch_deg"])
            next_pitch = abs(samples[tick+1]["pitch_deg"])
            if (control["max_pitch_deg"] + 1e-12 < max(previous_pitch, next_pitch)
                    or any(not 0. <= control[f"min_{side}_n"] <= control[f"{side}_n"] + 1e-9
                           for side in ("left", "right"))
                    or type(control["both_off_substeps"]) is not int
                    or not 0 <= control["both_off_substeps"] <= env.sim_steps_per_action):
                raise ValueError(f"Inconsistent physical substep evidence at tick {tick}")
        env.data.qpos[:] = samples[-1]["qpos"]
        if float(np.degrees(env._pitch())) != samples[-1]["pitch_deg"]:
            raise ValueError("Final sample pitch differs from saved state")
        v_error = [s["vx_m_s"]-s["reference"]["vx_m_s"] for s in samples]
        row["v_peak_error_m_s"] = float(max(abs(v) for v in v_error))
        row["max_supplement_nm"] = float(max(abs(c["supplement_nm"]) for c in controls))
        row["max_supplement_step_nm"] = float(max(abs(b["supplement_nm"]-a["supplement_nm"])
                                                for a,b in zip(controls, controls[1:])))
        row["invalid_evidence"] = 0
        return row
    except (ValueError, AssertionError, KeyError, TypeError, IndexError) as error:
        raise ValueError(f"INVALID_EVIDENCE: {error}") from error


def evaluate(records, out, gain, acceptance, suite_sha=None):
    out.mkdir()
    rows = []
    for record in records:
        name = record["profile"]["name"]
        try:
            raw = simulate(record, gain)
            with gzip.open(out/f"{name}.json.gz","xt",compresslevel=3) as stream:
                json.dump(raw,stream,separators=(",",":"),allow_nan=False)
            verdict = metrics(raw, record, gain, acceptance)
        except (ValueError, AssertionError, RuntimeError) as error:
            base.write_json(out/"invalid_evidence.json", {"profile": name, "error": str(error)})
            raise
        rows.append(verdict)
        print(name, verdict["passed"], [r["settle_after_hold_s"] for r in verdict["holds"]], flush=True)
        if (verdict["terminated"] or verdict["saturation_steps"] or verdict["unload_cycles"]
                or verdict["torso_contact"] or verdict["leg_contact"] or verdict["pitch_peak_deg"] > acceptance["peak_pitch_deg"]
                or min(verdict["min_left_n"], verdict["min_right_n"]) < acceptance["min_load_n"]):
            base.write_json(out/"physical_failure.json", verdict)
            raise RuntimeError(f"Physical evidence gate failed at {name}")
    result = {"settings": setting(gain), "source_sha1": source_hash(), "model_sha1": mjcf_hash(),
              "suite_sha256": suite_sha, "results": rows}
    base.write_json(out/"results.json", result)
    return result


def summarize_trial(gain, path):
    result = read(path)
    rows = result["results"]
    actual = [(row["name"],row["steps"]) for row in rows]
    expected = [(profile["name"],profile["steps"]) for profile in DEVELOPMENT]
    if (actual != expected or result["settings"] != setting(gain) or result["model_sha1"] != mjcf_hash()
            or result["source_sha1"] != source_hash() or result["suite_sha256"] is not None
            or any(row["invalid_evidence"] or row["passed"] != (not row["reasons"]) for row in rows)):
        raise ValueError(f"Development trial settings, source or inventory differs at gain {gain}")
    holds = [h["settle_after_hold_s"] for row in rows for h in row["holds"]]
    maximum = max(holds) if holds and all(v is not None for v in holds) else None
    passed = sum(row["passed"] for row in rows)
    return {
        "gain":gain, "passed":passed, "max_settle_s":maximum, "results":str(path),
        "sha256":base.sha256_file(path), "qualifies":gain > 0 and passed == len(DEVELOPMENT)
            and maximum is not None and maximum <= DEVELOPMENT_MARGIN_S,
    }


def selected_setting(summaries):
    eligible = [r["gain"] for r in summaries if r["qualifies"]]
    return setting(min(eligible)) if eligible else None


def verify_selection(selection):
    checked = [summarize_trial(gain, Path(row["results"]))
               for gain,row in zip(CANDIDATES, selection["summaries"], strict=True)]
    expected = selected_setting(checked)
    if (checked != selection["summaries"] or expected is None or selection["settings"] != expected
            or selection["source_sha1"] != source_hash() or selection["model_sha1"] != mjcf_hash()
            or selection["frozen_original_sha256"] != ORIGINAL_SUITE_SHA
            or selection["development_margin_s"] != DEVELOPMENT_MARGIN_S):
        raise ValueError("Candidate selection does not match verified development trial evidence")
    return expected


def development(out):
    out.mkdir()
    original_suite()
    records = freeze_records(DEVELOPMENT, 811_800)
    summaries = []
    for index,gain in enumerate(CANDIDATES):
        trial = out/f"candidate_{index}"
        evaluate(records, trial, gain, base.ACCEPTANCE)
        summaries.append(summarize_trial(gain, trial/"results.json"))
    chosen = selected_setting(summaries)
    base.write_json(out/"selection.json", {"source_sha1": source_hash(), "frozen_original_sha256": ORIGINAL_SUITE_SHA,
                    "settings": chosen, "model_sha1": mjcf_hash(),
                    "development_margin_s": DEVELOPMENT_MARGIN_S, "summaries": summaries})
    if chosen is None:
        raise RuntimeError("No bounded candidate passed the predeclared development gate")
    print("Selected", chosen, flush=True)


def freeze(path, selection_path):
    settings = verify_selection(read(selection_path))
    original = original_suite()["payload"]
    records = freeze_records(novel_profiles(), 812_100)

    def state_key(r):
        return tuple(r["initial"]["qpos"]+r["initial"]["qvel"])

    prior = set(map(state_key, original["scenarios"] + freeze_records(DEVELOPMENT,811_800)))
    starts = set(map(state_key, records))
    if len(starts) != len(records) or starts & prior:
        raise ValueError("Independent suite reuses an initial state")
    payload = {"version": VERSION, "settings": settings, "source_sha1": source_hash(), "model_sha1": mjcf_hash(),
               "original_suite_sha256": ORIGINAL_SUITE_SHA, "development_selection_sha256": base.sha256_file(selection_path),
               "acceptance": original["acceptance"], "limits": original["limits"], "scenarios": records}
    digest = base.canonical_digest(payload)
    base.write_json(path, {"payload": payload, "sha256": digest})
    print(digest, flush=True)


def load_confirmation(path=CONFIRMATION):
    bundle = read(path)
    p = bundle["payload"]
    original = original_suite()["payload"]
    if (base.canonical_digest(p) != bundle["sha256"] or p["version"] != VERSION
            or p["source_sha1"] != source_hash() or p["model_sha1"] != mjcf_hash()
            or p["original_suite_sha256"] != ORIGINAL_SUITE_SHA or p["acceptance"] != original["acceptance"]
            or p["limits"] != original["limits"]
            or p["settings"] != setting(p["settings"]["extra_kp_nm_per_m"])
            or p["settings"]["extra_kp_nm_per_m"] not in CANDIDATES[1:]
            or [r["profile"] for r in p["scenarios"]] != list(novel_profiles())):
        raise ValueError("Independent bundle does not match the selected source, model or fixed protocol")
    return bundle


def release_checks(path, bundle):
    from docs.stage8_1.parity import verify_proof

    release = read(path)
    payload = bundle["payload"]
    if (release["decision"] != "GO" or release["source_sha1"] != source_hash()
            or release["confirmation_sha256"] != bundle["sha256"]
            or set(release["checks"]) != {"physics","rl","parity","selection"}):
        raise ValueError("Release does not match the frozen confirmation")
    for proof in release["checks"].values():
        if proof["status"] != "PASS" or base.sha256_file(Path(proof["path"])) != proof["sha256"]:
            raise ValueError("Release artifact changed")
    proofs = release["checks"]
    selected = read(Path(proofs["selection"]["path"]))
    if (proofs["selection"]["sha256"] != payload["development_selection_sha256"]
            or verify_selection(selected) != payload["settings"]):
        raise ValueError("Release does not match the development selection")
    verify_proof(read(Path(proofs["parity"]["path"])), payload["settings"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("develop","freeze","regression","confirm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--release", type=Path)
    args = parser.parse_args()
    if args.mode == "develop":
        development(args.output)
    elif args.mode == "freeze":
        if args.selection is None:
            parser.error("freeze needs --selection")
        freeze(args.output, args.selection)
    else:
        if args.release is None:
            parser.error("replay requires --release")
        bundle = load_confirmation()
        release_checks(args.release, bundle)
        selected = bundle["payload"]["settings"]["extra_kp_nm_per_m"]
        suite = original_suite() if args.mode == "regression" else bundle
        result = evaluate(suite["payload"]["scenarios"], args.output, selected,
                          suite["payload"]["acceptance"], suite["sha256"])
        if not all(row["passed"] for row in result["results"]):
            raise SystemExit(1)


if __name__ == "__main__":
    main()

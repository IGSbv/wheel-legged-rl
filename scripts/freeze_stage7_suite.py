"""Generate 80 distinct preproduction confirmation states."""

import hashlib
from itertools import product
import json
from pathlib import Path

import mujoco
import numpy as np

from rl.envs import WheelLeggedBalanceEnv
from rl.provenance import mjcf_hash
from rl.reset_distribution import apply_rolling_state
from rl.stage7_suite import PATH, VERSION, fingerprint, validate_confirmation


def configurations():
    for pitch, sign, speed in product((-1.6,-.8,.8,1.6), (-1,1), (0.,.045)):
        yield "nominal", pitch, sign*.014, -sign*speed
    for group, positions, speeds, pitch_abs in (
        ("moderate", (.038,.067), (.14,.205), 2.4), ("stress", (.077,.091), (.268,.318), 5.1),
    ):
        for x, v, sign, direction, pitch_sign in product(positions,speeds,(-1,1),(-1,1),(-1,1)):
            yield group, pitch_sign*pitch_abs, sign*x, sign*direction*v


def main():
    env=WheelLeggedBalanceEnv()
    rows=[]
    for i, (group,pitch,x,v) in enumerate(configurations()):
        seed=700_000+i
        env.reset(seed=seed, options={"init_pitch_rad":np.radians(pitch)})
        apply_rolling_state(env.model,env.data,x,v,0.)
        mujoco.mj_forward(env.model,env.data)
        rows.append({
            "group":group, "direction":("outward" if x*v>0 else "inward") if v else None,
            "condition":{"name":f"{group}_{i:02d}","seed":seed,"init_pitch_deg":pitch,
                         "init_pitch_rate_rad_s":0.,"init_x_offset_m":0.},
            "torso_x_m":x,"axle_speed_m_s":v,"qpos":env.data.qpos.tolist(),"qvel":env.data.qvel.tolist(),
        })
    bundle={"version":VERSION,"sha256":fingerprint(rows),"model_sha1":mjcf_hash(),
            "generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "archived_stage6_commit":"02ab35f6bd488bc9c38457e7d15a7086652ac5d3","states":rows}
    print(validate_confirmation(env,bundle))
    with PATH.open("x") as stream:
        json.dump(bundle,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(bundle["sha256"])


if __name__=="__main__":
    main()

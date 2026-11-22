"""Replay the exact archived stationary parity matrix with the pinned teacher."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from docs.stage8 import parity as historical
from docs.stage8_1.parity import check
from scripts.run_stage8 import write_json
from scripts import stage9a_data as data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    groups={}
    with ProcessPoolExecutor(4) as pool:
        for name,rows in historical.historical_groups().items():
            outcomes=list(pool.map(check,[(row,2.24) for row in rows],chunksize=2))
            states,passes=len(outcomes),sum(row["pass"] for row in outcomes)
            if (states,passes)!=historical.EXPECTED[name]:
                raise ValueError("Stage 9A teacher stationary outcomes changed")
            groups[name]={"states":states,"passes":passes,"cycles":sum(row["cycles"] for row in outcomes),
                          "outcomes":outcomes}
            print(name,states,passes,groups[name]["cycles"],flush=True)
    write_json(args.output,{"status":"PASS","source_sha256":data.source(),"max_difference":0.,"groups":groups})


if __name__=="__main__":
    main()

"""Precompute /infer responses for the demo scenarios so the app can run in replay mode if the models fail to load.

    .venv\\Scripts\\python.exe -m demo.precompute.build_fallback
"""
import json

from demo.backend.app import REPLAY, RUN_DIRS, InferReq, Live, _clean

N_SHOTS = 3


def main():
    live = Live(RUN_DIRS)
    shots = live.shots()
    healthy = sorted(shots["shots"], key=lambda s: not s["baseline_healthy"])[:N_SHOTS]  # healthy-baseline shots first
    entries = []
    for s in healthy:
        w = s["windows"][len(s["windows"]) // 2]
        for sc in shots["scenarios"]:
            for model, mitigate in (("failure_aware", True), ("failure_aware", False), ("plain", False)):
                req = InferReq(shot=s["shot"], window=w, dead=sc["dead"], model=model, mitigate=mitigate)
                entries.append(dict(shot=s["shot"], window=w, model=model, mitigate=mitigate, dead=sc["dead"], response=_clean(live.infer(req))))
    shots["shots"] = [dict(s, windows=[s["windows"][len(s["windows"]) // 2]]) for s in healthy]
    json.dump(dict(shots=_clean(shots), entries=entries), open(REPLAY, "w"))
    print(len(entries), "replay entries ->", REPLAY)


if __name__ == "__main__":
    main()

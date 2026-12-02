"""The stool-assembly scene in its window, buttons pressed by a script: the replay plays at 4x,
then 8x; One leg runs live to its outcome; Reset. Saves screenshots into the directory given
and prints one JSON line."""

import json
import sys
import time
from pathlib import Path

from PIL import Image

from linker_sim_isaac import gallery

play = gallery.load("stool-assembly")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
report = {"events": [], "replay": {}, "live_speeds": []}
REPLAY_FRAMES = 150  # viewer frames at each replay speed (about 2.5 s)


def shot(viz, name):
    Image.fromarray(viz._viewer.get_frame(render_ui=True).numpy()).save(out / f"{name}.png")


def script(scene, viz):
    calls = script.calls = getattr(script, "calls", -1) + 1
    event = [scene.mode, scene.state]
    if not report["events"] or report["events"][-1] != event:
        report["events"].append(event)
        shot(viz, f"{len(report['events']):02d}_{scene.mode}_{scene.state}")
    if scene.mode == "replay":
        if calls == 0:
            script.start = (time.perf_counter(), scene.replay_time)
        for speed, at in ((4, REPLAY_FRAMES), (8, 2 * REPLAY_FRAMES)):
            if calls == at:
                wall, replayed = script.start
                report["replay"][f"{speed}x"] = {
                    "fps": round(scene.fps, 1),
                    "rate": round((scene.replay_time - replayed) / (time.perf_counter() - wall), 2),
                }
                script.start = (time.perf_counter(), scene.replay_time)
                scene.press("speed" if speed == 4 else "mode", None if speed == 4 else "one-leg")
        return True
    if scene.state == "ready" and "outcome" not in report:
        scene.press("start")
    if scene.state == "running" and scene._tick and scene._tick % 300 == 0:
        if len(report["live_speeds"]) < scene._tick // 300:
            report["live_speeds"].append(round(scene.speed, 2))
    if scene.state == "done" and "outcome" not in report:
        report["outcome"], report["message"] = scene.outcome, scene.message
        report["sim_s"] = round(scene.sim_time, 1)
        script.done = calls
    if "outcome" in report and calls == script.done + 30:
        scene.press("reset")
    if "outcome" in report and calls > script.done + 30 and scene.state == "ready":
        report["after_reset"] = list(scene.seated)
        return False
    return calls < 100000


play.run(gallery.fetch("stool-assembly"), script)
print("REPORT " + json.dumps(report), flush=True)

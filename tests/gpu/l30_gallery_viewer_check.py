"""The l30-cylinder-rotation scene in its window, buttons pressed by a script: start the 1.0×
cylinder, let it turn for 5 s, reset. Saves screenshots into the directory given and prints one
JSON line."""

import json
import sys
from pathlib import Path

from PIL import Image

from linker_sim_isaac import gallery

play = gallery.load("l30-cylinder-rotation")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
report = {"states": [], "speeds": []}
TURN = 100  # decisions (5 s)


def shot(viz, name):
    Image.fromarray(viz._viewer.get_frame(render_ui=True).numpy()).save(out / f"{name}.png")


def script(scene, viz):
    decision = script.decisions = getattr(script, "decisions", -1) + 1
    if not report["states"] or report["states"][-1] != scene.state:
        report["states"].append(scene.state)
        shot(viz, f"{len(report['states']):02d}_{scene.state}")
    if decision % 20 == 19:
        report["speeds"].append(round(scene.speed, 2))
    if decision == 10:
        scene.press("start", play.SIZES.index(1.0), 0)
    if scene.state == "rotating" and scene.decisions == TURN:
        shot(viz, "rotating_5s")
        report["message"] = scene.message
        report["mean_omega"] = round(scene.rot / scene.decisions, 3)
        scene.press("reset")
    if "message" in report and scene.state == "empty":
        return False
    return decision < 400


play.run(gallery.fetch("l30-cylinder-rotation"), script)
print("REPORT " + json.dumps(report), flush=True)

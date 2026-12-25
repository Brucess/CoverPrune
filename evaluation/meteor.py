"""METEOR 1.5 stdio wrapper adapted from GS-Reasoner and Xinlei Chen's COCO scorer."""

import subprocess
from pathlib import Path


def meteor_score(gts, res):
    # Take both the JAR and the English paraphrase resource from the installed package.
    from pycocoevalcap.meteor import meteor

    directory = Path(meteor.__file__).parent
    cmd = ["java", "-Xmx2G", "-jar", "meteor-1.5.jar", "-", "-", "-stdio", "-l", "en", "-norm"]
    with subprocess.Popen(
        cmd,
        cwd=directory,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as process:

        def send(parts):
            process.stdin.write(" ||| ".join(parts) + "\n")
            process.stdin.flush()

        def receive():
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(
                    "METEOR exited early. Check Java and the pycocoevalcap resources"
                )
            return line.strip()

        def field(s):
            return " ".join(s.splitlines()).replace("|||", "").replace("  ", " ")

        stats = []
        for key, refs in gts.items():
            send(["SCORE", *map(field, refs), field(res[key][0])])
            stats.append(receive())
        send(["EVAL", *stats])
        for _ in stats:
            receive()  # discard individual scores, use the final corpus score
        return float(receive())

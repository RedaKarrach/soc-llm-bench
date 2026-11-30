"""Render a terminal GIF from the REAL output of a command.

    python scripts/term_gif.py docs/img/iocs.gif -- socbench iocs "C2 at 91.215.85[.]17"

The command runs for real; its stdout is what the GIF shows. Nothing is typed by hand.
"""

from __future__ import annotations

import shlex
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BG, FG, PROMPT, DIM = (24, 26, 33), (220, 223, 228), (110, 200, 140), (130, 135, 145)
SIZE, PAD, LINE = 15, 18, 21


def main():
    out_path = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    shown = " ".join(shlex.quote(c) if " " in c else c for c in cmd)
    output = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    lines = output.rstrip("\n").splitlines()

    font = ImageFont.truetype(FONT, SIZE)
    max_rows = min(26, len(lines) + 2)
    cols = max(len(shown) + 2, *(len(line) for line in lines[:200]), 60)
    w = min(1100, int(PAD * 2 + cols * font.getlength("m")))
    h = PAD * 2 + 26 + LINE * max_rows

    def frame(typed: str, out_rows: list[str], cursor: bool):
        im = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(im)
        for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
            d.ellipse((PAD + i * 20, 12, PAD + i * 20 + 11, 23), fill=c)
        y = PAD + 22
        d.text((PAD, y), "$ ", font=font, fill=PROMPT)
        d.text((PAD + font.getlength("$ "), y), typed + ("█" if cursor else ""), font=font, fill=FG)
        visible = out_rows[-(max_rows - 1):]
        for i, row in enumerate(visible):
            d.text((PAD, y + LINE * (i + 1)), row, font=font, fill=FG if row.strip() else DIM)
        return im

    frames, durations = [], []
    for i in range(0, len(shown) + 1, 3):
        frames.append(frame(shown[:i], [], True))
        durations.append(45)
    frames.append(frame(shown, [], False))
    durations.append(400)
    step = max(1, len(lines) // 30)
    for i in range(step, len(lines) + step, step):
        frames.append(frame(shown, lines[:i], False))
        durations.append(60)
    durations[-1] = 3500
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True)
    print(f"{out_path}: {len(frames)} frames")


if __name__ == "__main__":
    main()

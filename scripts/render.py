"""Render the measured replay on macOS with Pillow, SF and ffmpeg."""

import bisect, itertools, json, math, random, subprocess, sys
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)
data = json.loads((ROOT / "benchmarks/replay.json").read_text())
r = data["result"]
tt = r["ttft_s"]
duration = tt + r["seconds"]
ids = r["ids"]
begin = ids.index(35) + 1
prefix = data["answer_prefixes"]
times = list(itertools.accumulate([tt] + data["steps_s"]))
times[-1] = duration
events = [t / 1000 for t, n in data["layer_reads_ms"]]
reads = list(itertools.accumulate([0] + [n for t, n in data["layer_reads_ms"]]))
W = 1200
BG = "#0d101b"
FG = "#f5f5fb"
SUB = "#abb3cb"
ORANGE = "#ffac62"
MINT = "#76e9d8"
LINE = "#2c3143"
PAPER = "#fff3df"
INK = "#1b1c2a"
SLATE = "#949eb7"


@lru_cache(None)
def font(size, w=600, mono=False):
    f = ImageFont.truetype(
        "/System/Library/Fonts/" + ("SFNSMono" if mono else "SFNS") + ".ttf", size
    )
    f.set_variation_by_axes([294, w] if mono else [100, max(17, min(size, 96)), 400, w])
    return f


def rgb(s):
    return tuple(bytes.fromhex(s[1:]))


def mix(a, b, t):
    return tuple(round(i + (j - i) * t) for i, j in zip(rgb(a), rgb(b)))


def label(d, x, y, s, size=19, c=SUB, w=550, mono=True, right=False):
    f = font(size, w, mono)
    d.text((x, y), s, font=f, fill=c, anchor="rm" if right else "lm")


def sky():
    im = Image.new("RGB", (400, 100))
    p = im.load()
    for y in range(100):
        for x in range(400):
            a = max(0, min(1, (x - 159) / 170))
            glow = math.exp(-(((x - 319) / 73) ** 2 + ((y - 55) / 48) ** 2))
            c = mix("#171930", "#493667", y / 100)
            col = mix("#292348", "#ec6863", min(1, y / 72))
            p[x, y] = tuple(
                int(i * (1 - a) + a * (j * (1 - glow) + k * glow))
                for i, j, k in zip(c, col, (255, 163, 89))
            )
    d = ImageDraw.Draw(im)
    rng = random.Random(57)
    for i in range(58):
        x = rng.randrange(205, 400)
        y = rng.randrange(40)
        d.point((x, y), rng.choice(["#ffe7c1", "#ae889b", "#716181"]))
    for y in range(-30, 31):
        w = int(math.sqrt(900 - y * y))
        if y > 5 and y % 6 in range(min(4, y // 8 + 1)):
            continue
        d.line(
            (318 - w, 45 + y, 318 + w, 45 + y),
            fill=mix("#ffffd1", "#ff9747", (y + 30) / 60),
        )
    for x, y, w in [
        (240, 35, 37),
        (275, 49, 29),
        (336, 38, 37),
        (356, 26, 25),
        (200, 61, 41),
        (305, 55, 40),
    ]:
        for i in range(6):
            u = rng.randint(0, w // 2)
            d.line(
                (x + u, y - i // 2, x + u + rng.randrange(3, w), y - i // 2),
                fill="#fb9c72" if y > 40 else "#dc797d",
            )

    def mountain(pts, c, trees=False):
        dy = 0
        for (a, b), (x, y) in zip(pts, pts[1:]):
            for i in range(a, x):
                dy = dy * 0.76 + rng.uniform(-1.5, 1.5)
                j = round(b + (y - b) * (i - a) / (x - a) + dy)
                d.line((i, j, i, 99), c)
                if trees and rng.random() < 0.23:
                    h = rng.randint(3, 13)
                    if i > 371 or i < 24:
                        h *= 2
                    for k in range(h):
                        q = int(k * 0.18 * (0.55 + (k % 4) / 5))
                        d.line((i - q, j - h + k, i + q, j - h + k), c)

    mountain(
        [
            (0, 87),
            (160, 83),
            (200, 63),
            (227, 66),
            (250, 42),
            (272, 60),
            (285, 54),
            (312, 70),
            (353, 49),
            (365, 57),
            (383, 41),
            (400, 45),
        ],
        "#a75168",
    )
    mountain(
        [
            (0, 69),
            (78, 88),
            (160, 70),
            (213, 81),
            (242, 64),
            (258, 71),
            (292, 51),
            (325, 76),
            (353, 66),
            (400, 43),
        ],
        "#643d65",
    )
    mountain(
        [
            (0, 76),
            (40, 86),
            (144, 84),
            (222, 62),
            (282, 80),
            (324, 88),
            (358, 62),
            (365, 66),
            (400, 49),
        ],
        "#392d52",
    )
    mountain(
        [
            (0, 79),
            (76, 91),
            (184, 87),
            (237, 77),
            (293, 92),
            (320, 95),
            (368, 76),
            (400, 69),
        ],
        "#201e39",
        True,
    )
    mountain(
        [(0, 86), (80, 96), (181, 94), (222, 89), (294, 99), (368, 90), (400, 74)],
        BG,
        True,
    )
    return im.resize((W, 300), Image.Resampling.NEAREST)


base = Image.new("RGB", (W, W), BG)
base.paste(sky())
d = ImageDraw.Draw(base)
label(d, 54, 47, "NEMOCHONK   /   95.2B TOTAL   ·   6.7B ACTIVE", 20, ORANGE, 650)
label(d, 50, 123, "Mistral 5 Nano", 79, FG, 810, False)
label(d, 53, 191, "on a 16 GB M1 Mac mini", 49, FG, 650, False)
label(
    d,
    55,
    239,
    "2020    ·    8-CORE CPU    ·    8-CORE GPU    ·    1 TB SSD",
    16,
    "#f1dcce",
    650,
)
for x, title in zip(
    [54, 354, 634, 914], ["DECODE AVG", "FIRST TOKEN", "MLX PEAK", "ELAPSED"]
):
    label(d, x, 328, title)
label(d, 53, 387, f"{r['tok_s']:.2f}", 65, MINT, 790, False)
label(d, 209, 397, "tok/s", 28, MINT, 600, False)
label(d, 354, 388, f"{tt:.2f} s", 48, FG, 700, False)
label(d, 634, 388, f"{r['mlx_peak_MB'] / 1000:.2f} GB", 48, FG, 700, False)
d.line((54, 440, 1146, 440), LINE, 2)
label(d, 54, 478, "PROMPT")
label(d, 1146, 478, "29 INPUT TOKENS", right=True)
label(d, 54, 531, "Explain in two sentences why the sky is blue.", 40, FG, 640, False)
label(d, 54, 579, "Use simple language.", 40, FG, 640, False)
label(d, 54, 643, "PREFILL    /    4 CHUNKS  ×  28 ROUTED LAYERS")
label(d, 54, 737, "GENERATED TOKENS")
for x, s, c in [
    (306, "83 reasoning", ORANGE),
    (518, "32 answer", MINT),
    (692, "3 control", SLATE),
]:
    d.rounded_rectangle((x, 729, x + 14, 743), 3, c)
    label(d, x + 24, 737, s, 18, SUB)
d.rounded_rectangle((53, 826, 1147, 1080), 26, PAPER)
for x, s in [(54, "SOURCE WEIGHTS"), (418, "LOGICAL READS"), (805, "EXPERT FORMAT")]:
    label(d, x, 1120, s, 18)
for x, s in [(54, "63.29 GB"), (805, "MXFP4 · 10 of 512")]:
    label(d, x, 1162, s, 31, FG, 680, False)
for x in (336, 722):
    d.line((x, 1140, x + 31, 1140), SUB, 2)
    d.line((x + 23, 1132, x + 31, 1140, x + 23, 1148), SUB, 2)


# Both text phases use the measured token clock. The three control tokens
# are boundaries, not visible text. Only prefill is sped up.
reasoning = data["reasoning_prefixes"]
reasoning_times = times[1 : begin - 1]
answer_times = times[begin:-1]
answer_start = times[begin - 1]
pace = 2
intro = 0.35
hold = 3.3
switch = intro + tt / pace
answer_cut = switch + answer_start - tt
transition = 0.28


def wrap(parts, face):
    # Fix wrapping before playback so split words stay on the same line.
    assert all(parts[-1].startswith(part) for part in parts)
    lines = [""]
    for word in parts[-1].split():
        line = (lines[-1] + " " + word).strip()
        if face.getlength(line) > 1011:
            lines.append(word)
        else:
            lines[-1] = line
    assert " ".join(lines) == parts[-1]
    return lines


reason_face, answer_face = font(38, 610), font(46, 680)
reason_lines = wrap(reasoning, reason_face)
answer_lines = wrap(prefix, answer_face)
assert len(reason_lines) <= 7 and len(answer_lines) <= 4
assert len(reasoning) == len(reasoning_times) and len(prefix) == len(answer_times)


def playback(seconds):
    if seconds < switch:
        return max(0, (seconds - intro) * pace)
    return min(duration, tt + seconds - switch)


def phase_state(t, stamps, start):
    shown = bisect.bisect_right(stamps, t)
    # A five-token rolling rate while generating, then the phase mean.
    first = 0 if shown == len(stamps) else max(0, shown - 5)
    window_start = stamps[first - 1] if first else start
    speed = (shown - first) / (stamps[shown - 1] - window_start) if shown else None
    return shown, speed


def text_panel(draw, t):
    thinking = t < answer_start
    if thinking:
        parts, stamps, start = reasoning, reasoning_times, tt
        face, lines = reason_face, reason_lines
        title = "MISTRAL REASONING"
        ink, pulse, highlight = "#9c4515", "#eb8138", "#ffcf91"
        first_y, step, half = 795, 41, 19
    else:
        parts, stamps, start = prefix, answer_times, answer_start
        face, lines = answer_face, answer_lines
        title = "MODEL ANSWER"
        ink, pulse, highlight = "#006859", "#23b299", "#aeead9"
        first_y, step, half = 824, 58, 25
    shown, speed = phase_state(t, stamps, start)
    finished = shown == len(parts)
    draw.rounded_rectangle((53, 622, 1147, 1080), 26, PAPER)
    draw.ellipse((88, 662, 104, 678), fill=ink)
    label(draw, 118, 671, title + "  ·  1× REAL TIME", 22, ink, 710)
    label(draw, 86, 718, f"{shown:02d} / {len(parts)} TOKENS", 21, "#675847", 610)
    elapsed = max(0, min(t, stamps[-1]) - start)
    label(draw, 336, 718, f"{elapsed:.2f} s", 21, "#675847", 610)
    avg = "REASONING AVG" if thinking else "ANSWER AVG"
    label(draw, 1108, 659, avg if finished else "LIVE DECODE", 18, ink, 720, True, True)
    label(draw, 998, 706, f"{speed:.2f}" if speed else "—", 56, ink, 800, False, True)
    label(draw, 1010, 712, "tok/s", 32, ink, 670, False)
    pitch = 1027 / len(parts)
    for i in range(len(parts)):
        x = 87 + round(i * pitch)
        c = "#dcd0ba"
        if i < shown:
            c = ink if finished or i < shown - 1 else pulse
        draw.rounded_rectangle((x, 752, x + round(pitch * 0.8), 763), 3, c)
    current = parts[shown - 1] if shown else ""
    previous = parts[shown - 2] if shown >= 2 else ""
    offset = 0
    for i, line in enumerate(lines):
        if offset > len(current):
            break
        s = current[offset : offset + len(line)]
        prior = previous[offset : offset + len(line)]
        y = first_y + i * step
        right = 86 + face.getlength(s)
        latest = offset + len(line) >= len(current)
        if latest and t < duration:
            left = 86 + face.getlength(prior)
            if s[len(prior) :].startswith(" "):
                left += face.getlength(" ")
            if shown:
                draw.rounded_rectangle(
                    (left - 2, y - half, right + 3, y + half + 2), 6, highlight
                )
            draw.rounded_rectangle(
                (right + 6, y - half + 2, right + 11, y + half - 2), 2, ink
            )
        draw.text((86, y), s, font=face, fill=INK, anchor="lm")
        offset += len(line) + 1


def frame(t):
    im = base.copy()
    d = ImageDraw.Draw(im)
    t = min(duration, max(0, t))
    count = bisect.bisect_right(times, t)
    n = bisect.bisect_right(events, t)
    pre = min(112, n)
    # A small flight of birds crosses the sunset independently of inference.
    for j, (dx, dy) in enumerate([(0, 0), (41, -17), (69, 5)]):
        x = 785 + int(211 * t / duration) + dx
        y = 91 + dy + round(6 * math.sin(t * 0.4 + j))
        h = round(4 * math.sin(t * 3 + j))
        d.line(
            (x - 9, y - h, x - 4, y - 2, x, y + 2, x + 4, y - 2, x + 9, y - h), INK, 3
        )
    label(d, 914, 388, f"{t:.1f} s", 48, FG, 700, False)
    label(d, 1146, 643, f"{pre} / 112", 20, ORANGE, 650, True, True)
    label(d, 1146, 737, f"{count} / {len(ids)}", 20, MINT, 650, True, True)
    for i in range(112):
        x = 54 + i * 9 + (i // 28) * 22
        d.rectangle((x, 668, x + 6, 696), ORANGE if i < pre else LINE)
    for i in range(len(ids)):
        x = 54 + round(i * 1092 / len(ids))
        c = (
            SLATE
            if i in (0, begin - 1, len(ids) - 1)
            else ORANGE
            if i < begin
            else MINT
        )
        d.rectangle((x, 762, x + 6, 794), c if i < count else LINE)
    label(d, 418, 1162, f"{reads[n] * 3342336 / 1e9:.2f} GB", 31, FG, 680, False)
    progress = (t - tt) / (pace * transition) + 1
    label(
        d,
        1146,
        328,
        f"{pace}×" if t < tt else "1×",
        20,
        ORANGE if t < tt else MINT,
        700,
        True,
        True,
    )
    if t < tt:
        label(
            d,
            86,
            868,
            "READING THE PROMPT   /   EXPERT STREAM",
            19,
            "#8d5032",
            700,
        )
        label(d, 1113, 868, "SCHEMATIC", 17, "#866f60", 600, True, True)
        for x, s in [(87, "SSD"), (516, "First 6 + last 4"), (957, "Metal")]:
            label(d, x, 937, s, 32, INK, 720, False)
        for y in (979, 1003):
            d.line((392, y, 920, y), "#dbc8b3", 2)
            d.line((911, y - 6, 920, y, 911, y + 6), "#957669", 2)
        for j in range(10):
            x = 87 + j * 30
            d.rounded_rectangle(
                (x, 969, x + 22, 1011), 4, "#e38947" if j < 6 else "#b25446"
            )
            phase = (t * 0.9 / pace - j * 0.045) % 1
            y = 979 if j < 6 else 1003
            a = 392 + round(505 * phase)
            d.rounded_rectangle(
                (a, y - 6, a + 18, y + 6), 3, "#e38947" if j < 6 else "#b25446"
            )
        for j in range(10):
            x = 958 + j * 15
            d.rounded_rectangle(
                (x, 969, x + 10, 1011),
                3,
                "#17877d" if ((t * 2 / pace - j * 0.08) % 1) < 0.64 else "#a9c8b7",
            )
        label(
            d,
            86,
            1045,
            "10 parallel reads   /   GPU starts as soon as 6 are ready",
            20,
            "#594c45",
            560,
        )
    if progress >= 1:
        text_panel(d, t)
    elif progress > 0:
        layer = im.copy()
        text_panel(ImageDraw.Draw(layer), t)
        u = progress * progress * (3 - 2 * progress)
        im = Image.blend(im, layer, u)
    return im


if __name__ == "__main__":
    frame(duration).save(OUT / "cover.png")
    if "--still" in sys.argv:
        frame(reasoning_times[-1] + 0.05).save(OUT / "preview.png")
        sys.exit()
    fps = 30
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1200x1200",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / "replay.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as p:
        for i in range(math.ceil(fps * (switch + duration - tt + hold))):
            p.stdin.write(frame(playback(i / fps)).tobytes())
    if p.returncode:
        raise RuntimeError(p.returncode)
    # Provide an answer-only cut with the same frame cadence as the main video.
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(math.ceil(answer_cut * fps) / fps),
            "-i",
            str(OUT / "replay.mp4"),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / "answer.mp4"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(OUT / "replay.mp4"),
            "-filter_complex",
            "fps=20,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-loop",
            "0",
            str(OUT / "replay.gif"),
        ],
        check=True,
    )

"""2D captions for the P2 photoreal frames, then encode the MP4. Numbers come from video_data.json (simulation)."""
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
V = json.load(open(HERE / "video_data.json"))
W, H, N, T0, T1, K = 1920, 1080, V["N"], V["T0"], V["T1"], V["K"]
F, FB = "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"
INK, SUB, ORANGE, BLUE = (245, 246, 248), (196, 202, 212), (255, 140, 40), (110, 160, 255)
FOOT = ("Simulation, synthetic crowds  ·  buildings: City of Austin open data / © OpenStreetMap  ·  aerial imagery: "
        "USDA NAIP  ·  channels: NVIDIA Sionna RT  ·  rendered in Blender Cycles")


def font(s, b=False):
    return ImageFont.truetype(FB if b else F, s)


def panel(img, box, a=200):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).rounded_rectangle(box, 22, fill=(12, 15, 22, a))
    return Image.alpha_composite(img, ov)


def step(f):
    return int(round(max(0, min(1, (f - T0) / (T1 - T0))) * (K - 1)))


def frame(f, src):
    img = Image.open(src).convert("RGBA").resize((W, H))
    k = step(f)
    h = V["hours"][k]
    if f > T1:
        img = panel(img, (220, 170, W - 220, H - 170), 225)
        d = ImageDraw.Draw(img)
        s = V["summary"]
        d.text((290, 230), "One held-out festival day (simulation)", font=font(54, True), fill=INK)
        rows = [(f"{s['saved_small_pct']:.0f} %", "less small-cell energy than leaving every cell on"),
                (f"{s['fail_ai_pct']:.1f} % vs {s['fail_ao_pct']:.1f} %", "users below the service target: AI vs always on"),
                ("10 min", "deep-sleep wake-up the AI has to predict around"),
                ("6 days", "never seen in training: mean 48 % saved, 1.21 % vs 1.42 % below target")]
        for i, (a, b) in enumerate(rows):
            d.text((290, 350 + i * 120), a, font=font(60, True), fill=ORANGE)
            d.text((800, 370 + i * 120), b, font=font(34), fill=SUB)
    else:
        img = panel(img, (40, 36, 1180, 190))
        d = ImageDraw.Draw(img)
        d.text((70, 52), "Can the network see the crowd coming?", font=font(50, True), fill=INK)
        d.text((70, 122), "AI sleeps downtown Austin's small cells and wakes them before the crowd arrives",
               font=font(30), fill=SUB)
        if f >= T0:
            hh = int(h) % 24; mm = int(round((h - int(h)) * 60)) % 60
            img = panel(img, (40, H - 250, 420, H - 70))
            img = panel(img, (W - 880, H - 350, W - 40, H - 62))
            d = ImageDraw.Draw(img)
            d.text((70, H - 245), f"{hh:02d}:{mm:02d}", font=font(110, True), fill=INK)
            d.text((74, H - 115), "festival day, held out", font=font(28), fill=SUB)
            on = sum(1 for s in V["state"][k] if s == 0)
            x0, y = W - 850, H - 338
            for lab, val, col in (("Active users", f"{V['users'][k]:,.0f}", INK),
                                  ("Small cells on", f"{on} / 14", ORANGE),
                                  ("Small-cell energy saved so far", f"{V['saved_small_pct'][k]:.0f} %", ORANGE),
                                  ("Below target: AI / always on",
                                   f"{100 * V['fail_ai'][k]:.1f} / {100 * V['fail_ao'][k]:.1f} %", INK)):
                d.text((x0, y), lab, font=font(30), fill=SUB)
                d.text((W - 70, y - 4), val, font=font(38, True), fill=col, anchor="ra")
                y += 56
            d.text((x0, y + 6), "●", font=font(28), fill=ORANGE); d.text((x0 + 32, y + 8), "cell on", font=font(26), fill=SUB)
            d.text((x0 + 170, y + 6), "●", font=font(28), fill=BLUE); d.text((x0 + 202, y + 8), "light sleep", font=font(26), fill=SUB)
            d.text((x0 + 380, y + 6), "glow = crowd", font=font(26), fill=SUB)
    img = panel(img, (W // 2 - 760, H - 52, W // 2 + 760, H - 12), 170)
    ImageDraw.Draw(img).text((W // 2, H - 32), FOOT, font=font(21), fill=SUB, anchor="mm")
    return img.convert("RGB")


def main():
    src, out = HERE / "renders", HERE / "out"
    out.mkdir(exist_ok=True)
    last = None
    for f in range(1, N + 1):
        p = src / f"frame_{f:04d}.png"
        if p.exists() and p.stat().st_size > 0:
            last = p
        if last is None:
            continue
        frame(f, last).save(out / f"{f:04d}.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(out / "%04d.png"), "-c:v", "libx264",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(HERE / "p2_festival_ai_ran.mp4")], check=True)
    print("wrote", HERE / "p2_festival_ai_ran.mp4")


if __name__ == "__main__":
    main()

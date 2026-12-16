"""交互查看，或导出同一场景的同步对照录像。"""
import argparse
from functools import lru_cache
import os
import subprocess
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiment import DT, MODEL, MODES, episode


def pose(model, data, frames, t):
    index = min(t/DT, len(frames)-1)
    k = int(index)
    a, b = frames[k][0], frames[min(k+1, len(frames)-1)][0]
    data.qpos[:] = a+(index-k)*(b-a)
    mj.mj_forward(model, data)
    return frames[k]


def play(seed, mode, spread, delay):
    import mujoco.viewer
    row, frames = episode(seed, mode, delay, True, spread=spread)
    model = MODEL(row["lane"])
    data = mj.MjData(model)
    keys = []
    with mujoco.viewer.launch_passive(model, data, key_callback=keys.append) as viewer:
        viewer.opt.geomgroup[:] = 1
        camera = 0
        start = time.monotonic()
        while viewer.is_running():
            with viewer.lock():
                for key in keys:
                    if key == ord("C"):
                        camera = (camera+1) % 4
                    if ord("1") <= key < ord("1")+len(MODES):
                        mode = MODES[key-ord("1")]
                        row, frames = episode(seed, mode, delay, True, spread=spread)
                        print(row)
                        start = time.monotonic()
                keys.clear()
                viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = model.cam(("overview", "aerial", "front", "map")[camera]).id
                pose(model, data, frames, (time.monotonic()-start) % (row["arrival_s"]+1))
            viewer.sync()
            time.sleep(.012)


@lru_cache(None)
def font(size):
    return ImageFont.truetype(os.getenv("CJK_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"),
                              size, index=2)


def video(seed, spread, delay):
    runs = [episode(seed, m, delay, True, spread=spread) for m in ("silent", "active")]
    model = MODEL(runs[0][0]["lane"])
    data = mj.MjData(model)
    opt = mj.MjvOption()
    opt.geomgroup[:] = 1
    fps = 15
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1280x800", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "demo.mp4"]
    end = max(row["arrival_s"] for row, _ in runs)
    with mj.Renderer(model, 600, 400) as top, mj.Renderer(model, 360, 360) as air, \
            mj.Renderer(model, 210, 400) as front, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def render(renderer, name):
            renderer.update_scene(data, camera=name, scene_option=opt)
            return Image.fromarray(renderer.render())

        for frame in range(int((end+1.2)*fps)):
            t = frame/fps
            canvas = Image.new("RGB", (1280, 800), "#0b1521")
            draw = ImageDraw.Draw(canvas)
            def label(x, y, value, size=20, color="#eff6ff"):
                draw.text((x, y), value, fill=color, font=font(size), anchor="lt")

            label(24, 20, "空地协同导航", 32)
            label(255, 30, f"配对实验   /   SEED {seed:03d}     ·     链路延迟 {delay*DT:.1f} s", 18, "#9fb6c9")
            label(1125, 22, f"{min(end,t):05.2f}  s", 28, "#5edfff")
            for j, (row, frames) in enumerate(runs):
                x = 24+416*j
                _, belief, phase, wrong = pose(model, data, frames, t)
                color = ("#ffbf59", "#59deff")[j]
                label(x, 80, ("01   关闭通信", "02   主动侦察 + 通信")[j], 22, color)
                canvas.paste(render(top, "map"), (x, 118))
                track = [(x+200+34*q[0], 418+34*(7-q[1])) for q, *_ in frames[:int(t/DT)+1]]
                if len(track) > 1:
                    draw.line(track, color, width=3)
                state = {"approach": "接近岔口", "choose": "选择通道", "cross": "穿越通道",
                         "return": "退回岔口", "finish": "驶向终点"}[phase]
                if t >= row["arrival_s"]:
                    state = f"到达  {row['arrival_s']:.1f} s" if row["success"] else "超时"
                label(x, 740, state, 21, color)
                label(x+256, 742, f"遇阻改道  {wrong} 次", 18)
            label(862, 80, "无人机下视", 21)
            canvas.paste(render(air, "aerial"), (883, 118))
            label(862, 498, "无人车前视", 21)
            canvas.paste(render(front, "front"), (862, 532))
            for i, val in enumerate(belief):
                label(862+136*i, 757, "左中右"[i]+" · "+{-1:"封闭", 0:"未知", 1:"通行"}[val],
                      17, {-1:"#ff856f", 0:"#98abba", 1:"#58edba"}[val])
            if frame == 5*fps:
                canvas.save("preview.png")
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video export failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--spread", type=float, default=4)
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--mode", choices=MODES, default="active")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if args.video:
        video(args.seed, args.spread, args.delay)
    else:
        play(args.seed, args.mode, args.spread, args.delay)

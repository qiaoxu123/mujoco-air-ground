"""空地联合导航试验场。"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
LANES = np.array([-3., 0., 3.])
GATE = 10.5
BLUE = ".04 .62 1"
GOLD = "1 .58 .045"
INK = ".055 .09 .14"
WHITE = ".86 .92 .96"
GREEN = ".08 .86 .55"


def vec(values):
    return " ".join(map(str, values))


def geom(parent, pos, size, color, kind="box", group=3, **attrs):
    collision = "1" if group in (1, 2, 4) else "0"
    return ET.SubElement(parent, "geom", type=kind, pos=vec(pos), size=vec(size),
                         rgba=color+" 1", group=str(group), contype=collision,
                         conaffinity=collision, mass="0", **attrs)


def robot(world, name, z, mass):
    body = ET.SubElement(world, "body", name=name, pos=f"0 1 {z}")
    ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass), diaginertia=".3 .3 .3")
    for axis in "xy":
        ET.SubElement(body, "joint", name=name+axis, type="slide",
                      axis="1 0 0" if axis == "x" else "0 1 0")
    return body


def build(open_lane=0, export=False):
    if open_lane not in range(3):
        raise ValueError("Invalid lane")
    root = ET.fromstring("""<mujoco model="Aerial scout">
      <option timestep=".01" gravity="0 0 0" integrator="implicitfast"/>
      <visual><global offwidth="1280" offheight="960"/>
        <quality shadowsize="2048" offsamples="2"/>
        <headlight ambient=".48 .48 .52" diffuse=".42 .42 .42" specular=".1 .1 .1"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1=".18 .36 .57" rgb2=".76 .87 .96"
          width="512" height="3072"/>
        <texture name="grid" type="2d" builtin="checker" rgb1=".21 .27 .33"
          rgb2=".22 .28 .34" mark="edge" markrgb=".32 .38 .44" width="256" height="256"/>
        <material name="road" texture="grid" texuniform="true" texrepeat="1 1"/>
      </asset>
      <worldbody>
        <light type="directional" pos="-4 4 12" dir=".4 .2 -1" diffuse=".56 .55 .51"/>
        <camera name="map" pos="0 8 23" fovy="42"/>
        <camera name="overview" pos="9 -11 17" xyaxes=".904 .428 0 -.26 .55 .8" fovy="43"/>
        <geom name="ground" type="plane" size="0 0 .1" material="road" contype="0" conaffinity="0"/>
      </worldbody></mujoco>""")
    world = root.find("worldbody")
    for x in (-4.5, 4.5):
        geom(world, (x, 8, .23), (.1, 8, .23), INK, group=2)
        geom(world, (x, 8, .47), (.095, 8, .015), WHITE)
    for x in (-1.5, 1.5):
        geom(world, (x, 8.5, .72), (.32, 3.5, .72), ".52 .63 .72", group=2)
        geom(world, (x, 8.5, 1.45), (.22, 3.43, .02), INK)
        for y in (5.15, 11.85):
            geom(world, (x, y, 1.49), (.22, .1, .025), GOLD)
    for i, x in enumerate(LANES):
        for y in np.arange(4.7, 12.6, .8):
            geom(world, (x, y, .008), (.032, .21, .008), WHITE)
        if i != open_lane:
            geom(world, (x, GATE, .48), (1.17, .18, .48), ".95 .16 .095",
                 group=1, name=f"barrier{i}")
            for dx in (-.9, -.3, .3, .9):
                geom(world, (x+dx, GATE, .97), (.105, .18, .014), WHITE)
    for y, color in ((1, GOLD), (15, GREEN)):
        geom(world, (0, y, .02), (.82, .018), color, "cylinder")
        geom(world, (0, y, .042), (.68, .008), INK, "cylinder")
        geom(world, (0, y, .06), (.31, .06, .01), color)
        geom(world, (0, y, .06), (.06, .31, .01), color)
    car = robot(world, "car", .34, 4)
    ET.SubElement(car, "joint", name="yaw", type="hinge", axis="0 0 1")
    ET.SubElement(car, "camera", name="front", pos="0 .47 .18", xyaxes="1 0 0 0 .14 .99", fovy="64")
    geom(car, (0, 0, 0), (.34, .46, .15), GOLD, group=4)
    geom(car, (0, -.04, .19), (.26, .24, .085), INK)
    geom(car, (0, 0, .31), (.13, .05), WHITE, "cylinder")
    drone = robot(world, "air", 7, 1)
    ET.SubElement(drone, "camera", name="aerial", pos="0 0 -.19", fovy="76")
    geom(drone, (0, 0, 0), (.25, .32, .12), BLUE)
    geom(drone, (0, .12, .125), (.14, .12, .02), WHITE)
    for s in (-1, 1):
        geom(car, (.21*s, .47, .01), (.08, .02, .047), WHITE)
        for t in (-1, 1):
            geom(car, (.35*s, .29*t, -.1), (.21, .08), INK, "cylinder", euler="0 90 0")
            geom(car, (.434*s, .29*t, -.1), (.105, .01), WHITE, "cylinder", euler="0 90 0")
            x, y = .52*s, .52*t
            ET.SubElement(drone, "geom", type="capsule", fromto=vec((0, 0, 0, x, y, 0)),
                          size=".066", rgba=INK+" 1", group="3", contype="0", conaffinity="0")
            geom(drone, (x, y, .06), (.32, .025), INK, "cylinder")
            geom(drone, (x, y, .09), (.25, .015), BLUE, "cylinder")
            geom(drone, (x, y, .12), (.09, .02), WHITE, "cylinder")
    actuators = ET.SubElement(root, "actuator")
    for joint, gain in zip(("carx", "cary", "yaw", "airx", "airy"), (60, 60, 6, 14, 14)):
        ET.SubElement(actuators, "velocity", joint=joint, kv=str(gain))
    ET.indent(root)
    xml = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    if export:
        # 独立查看器只默认显示第 0 至 2 组。
        for item in world.iter("geom"):
            if item.get("group") in ("3", "4"):
                item.set("group", "0")
        (ROOT / "scene.xml").write_text(ET.tostring(root, encoding="unicode"))
    return model

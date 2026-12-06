"""Writing identified parameters back into an MJCF file."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from .model import default_model_path
from .params import ServoParams


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def export_mjcf(params: ServoParams, out: str | Path, source: str | Path | None = None) -> Path:
    """Copy ``source`` (the bundled model by default) to ``out`` with ``params`` applied.

    Values are written as explicit attributes on each joint and position actuator, so
    they override any default classes. The actuator's kv is set to 0 because damping
    is identified as a single joint-level term. Latency cannot be expressed in MJCF;
    it is recorded in a comment and has to be applied in your control loop.
    """
    source = Path(source or default_model_path()).resolve()
    out = Path(out).resolve()
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))  # keep license notes
    tree = ET.parse(source, parser)
    root = tree.getroot()

    for name, p in params.joints.items():
        joint = root.find(f".//joint[@name='{name}']")
        act = root.find(f".//actuator/position[@joint='{name}']")
        if joint is None or act is None:
            raise KeyError(f"{source.name}: no joint {name!r} with a <position> actuator")
        joint.set("damping", _fmt(p.damping))
        joint.set("frictionloss", _fmt(p.frictionloss))
        joint.set("armature", _fmt(p.armature))
        act.set("kp", _fmt(p.kp))
        act.set("kv", "0")
        act.set("forcerange", f"{_fmt(-p.max_torque)} {_fmt(p.max_torque)}")

    # Keep relative asset paths working when the file moves to another folder.
    uses_files = any(el.get("file") for el in root.iter() if el.tag in ("mesh", "texture", "hfield", "skin"))
    if uses_files and out.parent != source.parent:
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.Element("compiler")
            root.insert(0, compiler)
        for attr in ("meshdir", "texturedir"):
            val = compiler.get(attr) or compiler.get("assetdir") or "."
            if not Path(val).is_absolute():
                compiler.set(attr, str((source.parent / val).resolve()))

    note = ET.Comment(
        f" Servo parameters identified with so101-sim2real. Command latency: "
        f"{params.latency * 1e3:.1f} ms (apply it in your controller; MJCF has no field for it). "
    )
    root.insert(0, note)
    ET.indent(tree)
    tree.write(out, encoding="unicode", xml_declaration=False)
    return out

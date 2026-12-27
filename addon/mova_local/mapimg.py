"""Saved map -> rooms, calibration and an indexed PNG; live frame header/tail -> pose and segments (ENTITIES §6).

Pure: no I/O, no logging of map values. Layout tables follow Tasshack dreame-vacuum v2.0.3 dreame/map.py
(`decode_map_data_from_partial`, `get_segments`); room type names from dreame/types.py (MIT).
"""
import base64
import binascii
import json
import struct
import zlib
from dataclasses import dataclass

LAYOUTS = ("A", "B", "C")
OUTSIDE, FLOOR, WALL = 0, 254, 255
NO_POSE = 32767
SCALE_MAX_PIXELS = 4_000_000

ROOM_TYPE_NAMES = {
    0: "Room", 1: "Living Room", 2: "Primary Bedroom", 3: "Study", 4: "Kitchen", 5: "Dining Hall",
    6: "Bathroom", 7: "Balcony", 8: "Corridor", 9: "Utility Room", 10: "Closet", 11: "Meeting Room",
    12: "Office", 13: "Fitness Area", 14: "Recreation Area", 15: "Secondary Bedroom",
}

# Palette (§6.6): 0 outside (alpha 0), 1 wall, 2 floor without a room, 3..6 room colours for color_index 0..3.
PALETTE = [(0, 0, 0), (128, 128, 128), (212, 212, 212),
           (110, 165, 235), (240, 165, 100), (115, 200, 130), (200, 130, 215)]


def _cell(p, layout):
    """One pixel byte -> (room grid value with borders as their room, image value with borders as wall)."""
    if layout == "A":
        rid = p & 0x3F
        if p & 0x80:
            return (rid, WALL) if rid else (WALL, WALL)
        return (rid, rid)  # bit 6 = carpet, ignored
    if layout == "B":
        rid = p >> 2
        if rid == 63:
            return WALL, WALL
        if rid == 62:
            return FLOOR, FLOOR
        if rid == 61:
            return OUTSIDE, OUTSIDE  # unknown: not drawn (the spec gives it no grid value)
        if rid:
            return rid, rid
        return ((WALL, WALL) if p == 2 else (FLOOR, FLOOR)) if p else (OUTSIDE, OUTSIDE)
    rid, wall = p & 0x1F, (p >> 5) & 3  # C; bit 7 = carpet
    if rid == 0:
        return OUTSIDE, OUTSIDE
    if wall == 3:
        return WALL, WALL  # hidden: excluded from rooms, as get_segments does
    if rid == 31:
        return (WALL, WALL) if wall else (FLOOR, FLOOR)
    return (rid, WALL) if wall else (rid, rid)


_TABLES = {lay: tuple(bytes(_cell(p, lay)[i] for p in range(256)) for i in (0, 1)) for lay in LAYOUTS}


def decode_cells(pixels, layout):
    """(room, image): bytes per cell, index width*y+x. room: 0 outside, 1..63 room (border included), 254 floor,
    255 wall. image: the same with a room's border as wall."""
    room_t, image_t = _TABLES[layout]
    return pixels.translate(room_t), pixels.translate(image_t)


def tail_json(frame):
    try:
        tail = json.loads(frame.tail.decode("utf-8").strip(" \t\r\n\x00"))
    except (ValueError, UnicodeDecodeError):
        return {}
    return tail if isinstance(tail, dict) else {}


def layout_for(tail):
    """The layout the integration would pick for an I frame (§6.3)."""
    if tail.get("fsm") == 1:
        return "B"
    if any(k in tail for k in ("saveMapId", "cover", "diff", "curtain")):
        return "C"
    return "A"


def _int(v):
    return type(v) is int


def origin(frame, tail):
    """(left, top): the tail's `origin` overrides the header (§6.2)."""
    o = tail.get("origin")
    if isinstance(o, list) and len(o) > 1 and _int(o[0]) and _int(o[1]):
        return o[0], o[1]
    return frame.left, frame.top


def bounds(room, width, height):
    """{id: [minx, miny, maxx, maxy]} for every room id 1..63 with at least one cell."""
    out = {}
    for y in range(height):
        row = room[y * width:(y + 1) * width]
        for rid in set(row):
            if not 1 <= rid <= 63:
                continue
            x0, x1 = row.find(rid), row.rfind(rid)
            b = out.get(rid)
            if b is None:
                out[rid] = [x0, y, x1, y]
            else:
                b[0], b[2], b[3] = min(b[0], x0), max(b[2], x1), y
    return out


def _label(room, width, rid, b):
    """Cell of the middle of the longest run of the room on the box's middle row (§6.5)."""
    y = (b[1] + b[3]) // 2
    row = room[y * width:(y + 1) * width]
    best, x, start = (0, (b[0] + b[2]) // 2), b[0], None
    while x <= b[2] + 1:
        inside = x <= b[2] and row[x] == rid
        if inside and start is None:
            start = x
        elif not inside and start is not None:
            if x - start > best[0]:
                best = (x - start, start + (x - start - 1) // 2)
            start = None
        x += 1
    return best[1], y


def _pixel_neighbours(room, width, height):
    """Room pairs touching directly or across one cell (a thin wall), along rows and columns."""
    pairs = set()
    rows = [room[y * width:(y + 1) * width] for y in range(height)]
    for y, row in enumerate(rows):
        others = [row[1:], row[2:]] + [rows[y + d] for d in (1, 2) if y + d < height]
        for other in others:
            pairs.update((a, b) for a, b in zip(row, other) if a != b and 1 <= a <= 63 and 1 <= b <= 63)
    out = {}
    for a, b in pairs:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def _colours(ids, seg_inf, room, width, height):
    """Ascending id, lowest index no already-coloured neighbour has (§6.5). Neighbours from nei_id when the tail
    has it for a room, else from pixels; made symmetric."""
    nei = {rid: set() for rid in ids}
    pix = None
    for rid in ids:
        listed = (seg_inf.get(str(rid)) or {}).get("nei_id") if isinstance(seg_inf.get(str(rid)), dict) else None
        if isinstance(listed, list):
            found = {n for n in listed if _int(n)}
        else:
            if pix is None:
                pix = _pixel_neighbours(room, width, height)
            found = pix.get(rid, set())
        for n in found:
            if n in nei and n != rid:
                nei[rid].add(n)
                nei[n].add(rid)
    colour = {}
    for rid in sorted(ids):
        used = {colour[n] for n in nei[rid] if n in colour}
        # shortcut: a fifth colour is needed when four coloured neighbours surround a room; reuse id % 4 then
        colour[rid] = next((i for i in range(4) if i not in used), rid % 4)
    return colour


def _name(info, rid):
    """(name, custom name or None, type, index) as Tasshack `Segment.set_name`."""
    rtype = info.get("type") if _int(info.get("type")) else 0
    index = info.get("index") if _int(info.get("index")) else 0
    custom = None
    raw = info.get("name")
    if isinstance(raw, str) and raw:
        try:
            custom = base64.b64decode(raw, validate=True).decode("utf-8") or None
        except (binascii.Error, ValueError):
            custom = None
    if custom:
        name = custom
    elif rtype != 0 and rtype in ROOM_TYPE_NAMES:
        name = ROOM_TYPE_NAMES[rtype] + (f" {index + 1}" if index > 0 else "")
    else:
        name = f"Room {rid}"
    return name, custom, rtype, index


def rooms(frame, layout):
    """(rooms attribute keyed by str id, room grid, (left, top)) for a saved map frame (§6.5)."""
    tail = tail_json(frame)
    left, top = origin(frame, tail)
    g, w, h = frame.grid_size, frame.width, frame.height
    room, _ = decode_cells(frame.pixels, layout)
    boxes = bounds(room, w, h)
    seg_inf = tail.get("seg_inf") if isinstance(tail.get("seg_inf"), dict) else {}
    cs = cleanset(tail)
    colour = _colours(boxes, seg_inf, room, w, h)
    out = {}
    for rid in sorted(boxes):
        b = boxes[rid]
        info = seg_inf.get(str(rid)) if isinstance(seg_inf.get(str(rid)), dict) else {}
        name, custom, rtype, index = _name(info, rid)
        lx, ly = _label(room, w, rid, b)
        r = {"room_id": rid, "name": name, "type": rtype, "index": index, "color_index": colour[rid],
             "x0": left + b[0] * g, "y0": top + b[1] * g, "x1": left + b[2] * g + g, "y1": top + b[3] * g + g,
             "x": left + lx * g + g // 2, "y": top + ly * g + g // 2}
        if custom:
            r["custom_name"] = custom
        _apply_cleanset(r, cs.get(str(rid)))
        out[str(rid)] = r
    return out, room, (left, top)


def hidden_rooms(tail):
    """Rooms hidden by the tail `delsr`: they have no pixels, so `rooms()` drops them. We list them from
    `seg_inf` ({room_id, name, type, hidden:True, custom_name?}) so the app can show them and offer to
    un-hide (set_room_hidden hidden=false). Empty list when none."""
    delsr = tail.get("delsr")
    if not isinstance(delsr, list):
        return []
    seg_inf = tail.get("seg_inf") if isinstance(tail.get("seg_inf"), dict) else {}
    out = []
    for rid in sorted({i for i in delsr if _int(i)}):
        info = seg_inf.get(str(rid)) if isinstance(seg_inf.get(str(rid)), dict) else {}
        name, custom, rtype, index = _name(info, rid)
        r = {"room_id": rid, "name": name, "type": rtype, "index": index, "hidden": True}
        if custom:
            r["custom_name"] = custom
        out.append(r)
    return out


# Per-room cleaning settings (`cleanset`) value tables (§ per-room). The ints are
# the robot's codes; names match the HA select options.
_SUCTION_NAMES = {0: "quiet", 1: "standard", 2: "strong", 3: "turbo"}
_WATER_NAMES = {1: "slightly_dry", 2: "moist", 3: "wet"}
_CLEAN_TYPE_NAMES = {0: "sweeping_and_mopping", 1: "mopping", 2: "sweeping", 3: "mopping_after_sweeping"}
_MOP_TEMP_NAMES = {0: "normal", 1: "warm"}


def cleanset(tail):
    """Per-room settings map from the tail `cleanset` (a JSON string): {str id: [mode, water, times, order,
    type, mopEffect, mopTemp]}. Empty when absent/malformed."""
    raw = tail.get("cleanset")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _apply_cleanset(r, a):
    """Merge a room's raw cleanset array into its attribute dict (raw array + decoded names)."""
    if not isinstance(a, list) or len(a) < 3:
        return
    r["clean_set"] = a  # raw ints, for an edit round-trip
    r["clean_mode"] = _SUCTION_NAMES.get(a[0])
    r["water_mode"] = _WATER_NAMES.get(a[1])
    r["clean_times"] = a[2]
    if len(a) >= 5:
        r["clean_type"] = _CLEAN_TYPE_NAMES.get(a[4])
    if len(a) >= 7:
        r["mop_temperature"] = _MOP_TEMP_NAMES.get(a[6])


# ---------- image ----------

def scale_for(width, height):
    s = 4
    while s > 1 and width * height * s * s > SCALE_MAX_PIXELS:
        s //= 2
    return s


def _chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def png(index_rows, width, palette, opaque_from=1):
    """Indexed 8-bit PNG; entries below `opaque_from` are fully transparent."""
    raw = b"".join(b"\x00" + bytes(r) for r in index_rows)
    height = len(raw) // (width + 1)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0))
            + _chunk(b"PLTE", b"".join(bytes(c) for c in palette))
            + _chunk(b"tRNS", bytes(opaque_from))
            + _chunk(b"IDAT", zlib.compress(raw, 9))
            + _chunk(b"IEND", b""))


def render(image_cells, width, height, colour, scale):
    """PNG of the image grid: rows flipped (row 0 = highest y), each cell `scale` x `scale` pixels (§6.6)."""
    lut = bytearray(256)
    lut[WALL], lut[FLOOR] = 1, 2
    for rid, ci in colour.items():
        lut[rid] = 3 + ci
    idx = image_cells.translate(bytes(lut))
    rows = []
    for y in range(height - 1, -1, -1):
        row = idx[y * width:(y + 1) * width]
        wide = bytearray(width * scale)
        for i in range(scale):
            wide[i::scale] = row
        rows.extend([wide] * scale)
    return png(rows, width * scale, PALETTE)


def calibration(left, top, grid, height, scale):
    """Three robot points -> image pixels, as the page's affine() reads them (§6.6)."""
    return [{"vacuum": {"x": vx, "y": vy},
             "map": {"x": int((vx - left) / grid * scale), "y": int((top + height * grid - vy) / grid * scale)}}
            for vx, vy in ((0, 0), (1000, 0), (0, 1000))]


# ---------- model ----------

@dataclass(frozen=True)
class SavedMap:
    map_id: int
    layout: str
    left: int
    top: int
    grid: int
    width: int
    height: int
    room: bytes  # room grid, borders as their room
    rooms: dict  # the camera's `rooms` attribute
    charger: object  # {"x","y","a"} or None
    png: bytes
    scale: int
    calibration: list
    updated_at: object  # ISO text given by the caller; only an image change sets it
    path: object = None  # saved-map snapshot of the cleaning path (`tr`), or None
    zones: object = None  # {"no_go","walls","no_mop"} from the tail `vw`, or None
    hidden: object = None  # [room dicts] hidden by `delsr` (no pixels), or None
    thresholds: object = None  # {"passable","impassable","ramps","cliff"} from the tail `vws`, or None
    curtains: object = None  # [line] from the tail `curtain.line` (else `ct.line`), or None
    carpets: object = None  # {"added","deleted","detected"} bbox rects from `vw`/`carpet_*`, or None
    furniture: object = None  # [rotated bbox rect + id] from the tail `funiture_info`, or None
    furniture_raw: object = None  # the raw `funiture_info` list (set_furniture `read`), or None


def build(frame, layout=None, updated_at=None):
    """SavedMap from a decoded saved-map frame, or None when it has no cells. `layout` defaults to `layout_for`."""
    if frame.width * frame.height == 0 or frame.grid_size <= 0:
        return None
    tail = tail_json(frame)
    layout = layout or layout_for(tail)
    attr, room, (left, top) = rooms(frame, layout)
    _, image = decode_cells(frame.pixels, layout)
    s = scale_for(frame.width, frame.height)
    colour = {int(k): r["color_index"] for k, r in attr.items()}
    charger = _pose(frame.charger_x, frame.charger_y, frame.charger_angle, tail.get("nc"))
    return SavedMap(frame.map_id, layout, left, top, frame.grid_size, frame.width, frame.height, room, attr,
                    charger, render(image, frame.width, frame.height, colour, s), s,
                    calibration(left, top, frame.grid_size, frame.height, s), updated_at, tail.get("tr"),
                    zones(tail), hidden_rooms(tail), thresholds(tail), curtains(tail), carpets(tail),
                    furniture(tail), tail.get("funiture_info") if isinstance(tail.get("funiture_info"), list) else None)


def zones(tail):
    """No-go rectangles, virtual-wall lines and no-mop rectangles from the tail `vw` (robot mm):
    {"no_go": [[x0,y0,x1,y1(,angle)], ...], "walls": [[x0,y0,x1,y1], ...], "no_mop": [[...], ...]}.
    Empty lists when the key is absent. Edited via the `set_zones` command (mapedit `_zones`)."""
    vw = tail.get("vw")

    def lst(key):
        v = vw.get(key) if isinstance(vw, dict) else None
        return [i for i in v if isinstance(i, list)] if isinstance(v, list) else []

    return {"no_go": lst("rect"), "walls": lst("line"), "no_mop": lst("mop")}


def thresholds(tail):
    """Virtual sills / ramps from the tail `vws` (robot mm): `passable` (`vwsl`) and `impassable` (`npthrsd`)
    sill lines, `ramps` (`ramp`, rects [x0,y0,x1,y1(,angle)]) and read-only `cliff` lines. Empty lists when
    the key is absent. The editable three are changed via the `set_thresholds` command (mapedit `_thresholds`)."""
    vws = tail.get("vws")

    def lst(key):
        v = vws.get(key) if isinstance(vws, dict) else None
        return [i for i in v if isinstance(i, list)] if isinstance(v, list) else []

    return {"passable": lst("vwsl"), "impassable": lst("npthrsd"), "ramps": lst("ramp"), "cliff": lst("cliff")}


def curtains(tail):
    """Curtain lines from the tail `curtain.line` (robot mm), else `ct.line` when `ct` is an object. Empty
    list when absent. Edited via the `set_curtains` command (mapedit `_curtains`)."""
    c = tail.get("curtain") if "curtain" in tail else tail.get("ct")
    c = c if isinstance(c, dict) else {}
    v = c.get("line")
    return [i for i in v if isinstance(i, list)] if isinstance(v, list) else []


def carpets(tail):
    """Carpet regions as bbox rects [x0,y0,x1,y1] (robot mm): `added` (`vw.addcpt`), `deleted` (`vw.nocpt`)
    and robot-`detected` (`carpet_polygon`/`carpet_info`). Reuses mapdata's parsers (ellipse/polygon -> bbox).
    Empty lists when absent."""
    from . import mapdata  # lazy: mapdata imports mapimg at module top (avoid the import cycle)
    vw = tail.get("vw") if isinstance(tail.get("vw"), dict) else {}

    def rects(items, with_id=False):
        out = []
        for c in (items or ()):
            if not (c and all(k in c for k in ("x0", "y0", "x1", "y1"))):
                continue
            r = [c["x0"], c["y0"], c["x1"], c["y1"]]
            if with_id and c.get("id") is not None:
                r.append(c["id"])  # added carpets carry their id so the app can replace/remove them
            out.append(r)
        return out

    def parsed(key):
        v = vw.get(key)
        return [mapdata._carpet(i) for i in v if isinstance(i, list)] if isinstance(v, list) else []

    return {"added": rects(parsed("addcpt"), with_id=True), "deleted": rects(parsed("nocpt")),
            "detected": rects(mapdata._detected(tail))}


def furniture(tail):
    """Furniture footprints as rotated bbox rects [x0,y0,x1,y1,angle°,id] (robot mm) from the tail
    `funiture_info` (sic); id is the row index (what set_furniture move/remove take). Hidden rows are
    skipped. Empty list when absent. Reuses mapdata's `_furniture`."""
    from . import mapdata  # lazy: avoid the mapimg<->mapdata import cycle
    v = tail.get("funiture_info")
    if not isinstance(v, list):
        return []
    out = []
    for n, r in enumerate(v):
        f = mapdata._furniture(n, r)
        if not f or f.get("hidden") or any(f.get(k) is None for k in ("x0", "y0", "x1", "y1")):
            continue
        ang = f["angle"] if isinstance(f.get("angle"), (int, float)) else 0
        out.append([f["x0"], f["y0"], f["x1"], f["y1"], ang, n])
    return out


def _pose(x, y, a, off=None):
    if off or a == NO_POSE or (x == NO_POSE and y == NO_POSE):
        return None
    return {"x": x, "y": y, "a": a}


def vacuum_position(saved, live, on_dock):
    """Charger position while on the dock, else the newest live frame's robot pose; None when unknown."""
    if on_dock:
        return saved.charger
    if live is None:
        return None
    return _pose(live.robot_x, live.robot_y, live.robot_angle, tail_json(live).get("nr"))


def segments(live, task_open):
    """(completed, pending) room ids from the newest live frame's tail; None when no task is open or a key is
    missing."""
    if not task_open or live is None:
        return None, None
    tail = tail_json(live)

    def ids(key):
        v = tail.get(key)
        if not isinstance(v, list):
            return None
        return [i[0] for i in v if isinstance(i, list) and len(i) == 1 and _int(i[0])]

    return ids("combinecleanedarea"), ids("combinenotcleanedarea")


def current_room(saved, pos):
    """Room id under the pose; else the smallest room box containing it; else None (§6.5)."""
    if not pos:
        return None
    x, y = pos["x"], pos["y"]
    cx, cy = (x - saved.left) // saved.grid, (y - saved.top) // saved.grid
    if 0 <= cx < saved.width and 0 <= cy < saved.height:
        rid = saved.room[cy * saved.width + cx]
        if 1 <= rid <= 63:
            return rid
    inside = [((r["x1"] - r["x0"]) * (r["y1"] - r["y0"]), r["room_id"]) for r in saved.rooms.values()
              if r["x0"] <= x < r["x1"] and r["y0"] <= y < r["y1"]]
    return min(inside)[1] if inside else None


def rooms_with_live_cleanset(saved, live):
    """saved.rooms, but each room's per-room settings (`cleanset`) taken from the live frame when it carries them.
    The cleanset lives in the live map; the saved /9 can lag or lack it (mapdata `cleanset` note), so an edit made
    while idle shows as soon as a live frame arrives, without waiting for a new /9 upload. No live cleanset -> the
    saved values, unchanged (same dict identity, so the camera page keeps its state)."""
    if live is None:
        return saved.rooms
    cs = cleanset(tail_json(live))
    if not cs:
        return saved.rooms
    merged, changed = {}, False
    for k, r in saved.rooms.items():
        a = cs.get(k)
        if a is None:
            merged[k] = r
            continue
        nr = dict(r)
        _apply_cleanset(nr, a)
        merged[k] = nr
        changed = changed or nr != r
    return merged if changed else saved.rooms


def camera_attributes(saved, live, on_dock, task_open, live_path=None):
    completed, pending = segments(live, task_open)
    # The cleaning path (`tr`): the live-accumulated one while a task runs, else the saved-map snapshot.
    # An SVG-ish string "M<x>,<y>L<dx>,<dy>...": M = absolute move (pen up, new stroke), L = relative draw.
    z = saved.zones or {"no_go": [], "walls": [], "no_mop": []}
    return {"rooms": rooms_with_live_cleanset(saved, live), "calibration_points": saved.calibration,
            "vacuum_position": vacuum_position(saved, live, on_dock), "charger_position": saved.charger,
            "completed_segments": completed, "pending_segments": pending,
            "path": live_path or saved.path,
            "no_go": z["no_go"], "walls": z["walls"], "no_mop": z["no_mop"],
            "hidden_rooms": saved.hidden or [],
            "thresholds": saved.thresholds or {"passable": [], "impassable": [], "ramps": [], "cliff": []},
            "curtains": saved.curtains or [],
            "carpets": saved.carpets or {"added": [], "deleted": [], "detected": []},
            "furniture": saved.furniture or [],
            "furniture_raw": saved.furniture_raw or [],
            "updated_at": saved.updated_at, "map_id": saved.map_id}


def vacuum_attributes(saved, live, on_dock, task_open):
    return {"completed_segments": segments(live, task_open)[0],
            "current_segment": current_room(saved, vacuum_position(saved, live, on_dock))}


def ha_segments(saved):
    """§2.3 HA segments: {"<map id>_<room id>": room}. The map id keeps a room mapped on one saved map from standing
    in for the same room id on another. The integration uses "<map index>_<segment id>" instead
    [Tasshack: vacuum.py `_get_segments`]: its index is the map's place in the sorted map list, so deleting an
    earlier map shifts it [Tasshack: dreame/map.py `_refresh_map_list`]."""
    return {f"{saved.map_id}_{r['room_id']}": r for r in saved.rooms.values()}


def current_room_sensor(saved, live, on_dock):
    """(state, attributes) of sensor.<P>_current_room, or (None, None) when no room is known."""
    rid = current_room(saved, vacuum_position(saved, live, on_dock))
    if rid is None:
        return None, None
    name = saved.rooms[str(rid)]["name"]
    return name, {"room_id": rid, "room_name": name, "room_icon": "mdi:home-outline"}

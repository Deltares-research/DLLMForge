"""Check a draw.io file written for an architecture decision record.

Usage: python check_drawio.py <file.drawio> [...]
Checks: well-formed XML, uncompressed pages, unique cell ids, edges point to existing cells,
a legend on every page. Exit code 1 if any check fails.
"""
import sys
import xml.etree.ElementTree as ET


def check(path):
    problems = []
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        return [f"not well-formed XML: {e}"]
    pages = root.findall("diagram")
    if not pages:
        return ["no <diagram> pages"]
    for page in pages:
        name = page.get("name", "?")
        model = page.find("mxGraphModel")
        if model is None:
            problems.append(f"[{name}] compressed or missing mxGraphModel; save uncompressed")
            continue
        ids, edges, legend = [], [], False
        for c in model.iter("mxCell"):
            ids.append(c.get("id"))
            if c.get("edge") == "1":
                edges.append(c)
            if "legend" in (c.get("id") or "").lower():
                legend = True
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            problems.append(f"[{name}] duplicate ids: {dup}")
        known = set(ids)
        for e in edges:
            for end in ("source", "target"):
                ref = e.get(end)
                if ref is None:
                    problems.append(f"[{name}] edge {e.get('id')} has no {end}")
                elif ref not in known:
                    problems.append(f"[{name}] edge {e.get('id')} {end}={ref} does not exist")
        if not legend:
            problems.append(f"[{name}] no legend (cells with id starting 'legend')")
    return problems


if __name__ == "__main__":
    failed = False
    for p in sys.argv[1:]:
        result = check(p)
        print(f"{p}: {'OK' if not result else 'FAIL'}")
        for r in result:
            print("  -", r)
        failed |= bool(result)
    sys.exit(1 if failed else 0)

# Architecture diagrams (draw.io)

Draw every option as a draw.io file so users can compare them and edit them later. Keep diagrams
simple: they show what decides the next step and where the guarantees sit, not every function.

## Files
- `assets/diagram-template.drawio`: empty page with title, note line and the legend.
- `assets/diagram-patterns.drawio`: one page per pattern to copy from: fixed workflow, single agent
  with tools, generator–critic, director with approval, agent harness with skills, composed.
- Output: `docs/architecture/diagrams/<option-name>.drawio` in the user's repository, one file per
  option (or one file with a page per option). Link it from the record and add a one-line text flow
  next to the link, e.g. `event → data view (code) → agent (harness) → validation (code) → report`.

## Legend (use these styles; copy them from the template)
| Element | Meaning | Style |
|---|---|---|
| Rounded white, bold | request / answer | `fillColor=#ffffff;strokeColor=#555555;arcSize=50` |
| Grey | code (no LLM): data access, tools, validation, rules | `fillColor=#f5f5f5;strokeColor=#666666` |
| Light blue | plain LLM call (one bounded call) | `fillColor=#dae8fc;strokeColor=#6c8ebf` |
| Green | agent (LLM + tools, loops) | `fillColor=#d5e8d4;strokeColor=#82b366` |
| Purple frame | agent harness; put its agent, skills, tools and hooks inside (container) | `fillColor=#e1d5e7;strokeColor=#9673a6;container=1` |
| Yellow | router / classifier | `fillColor=#fff2cc;strokeColor=#d6b656` |
| Orange dashed | human (approval, review, clarification) | `fillColor=#ffe6cc;strokeColor=#d79b00;dashed=1` |
| Dark-blue border | model run or external system | `fillColor=#cfe2f3;strokeColor=#1f4e79` |
| Cylinder | data, workspace, store | `shape=cylinder3` |

All shapes use `rounded=1;whiteSpace=wrap;html=1;`. Use `<br>` (escaped as `&lt;br&gt;`) for a line
break in a label, not a newline.

## Layout rules
- Left to right, one row for the main path; side boxes (model runs, blocked, data) below or above.
- Grid: boxes 110–170 wide, 50 high, 40 px gaps; legend row at the bottom.
- Label each box "name (level)", e.g. "find analogues (agent with tools)". The level matches the step
  table.
- Mark guarantees visibly: approval as a human box, validation as a grey box, sandbox and permissions as
  a hook inside the harness frame.
- Two edges between the same boxes in opposite directions: offset them
  (`exitY=0.25;entryY=0.25` one way, `exitY=0.75;entryY=0.75` back).
- A loop back over other boxes: `edgeStyle=orthogonalEdgeStyle`, leave from the top of the source,
  enter at the top of the target, with two waypoints above the row.

## XML rules
- Save uncompressed: `<mxfile><diagram name="…"><mxGraphModel><root>` with cells `0` and `1` first.
- Every `mxCell` id is unique; every edge has `source` and `target` that exist.
- Keep the legend cells (ids starting with `legend`).
- Check with `python scripts/check_drawio.py <file>` (needs only Python). If draw.io desktop is
  available, export a PNG (`draw.io -x -f png -o out.png <file>`) and look at it before handing over.

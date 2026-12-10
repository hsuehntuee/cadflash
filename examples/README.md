# Example traces

Small traces (schema v1, `SPEC.md` section 2.6) for trying the viewer without running anything:

```
cadflash ui examples/track_a_trace.jsonl
cadflash share examples/track_b_trace.jsonl -o replay.html
cadflash validate examples/track_a_trace.jsonl
```

They were written by `python tools/record_hero.py --seed 0 --family l_bracket` (the run behind `docs/media/hero.gif`):

| file | size | produced by |
|---|---|---|
| `track_a_trace.jsonl` | 845 KB | mesh2cad l_bracket seed 0 |
| `track_b_trace.jsonl` | 384 KB | demo b seed 0 |

The Track A trace carries the fields of its run's `summary.json` in its `run.end` event (exact
IoU, status, residual kinds, bodies, time budget), so the result card shows them without the
run folder. The traces hold output paths relative to the folder they were recorded in; the
viewer only shows file names. They carry no `final_mesh` (the viewer adds one only when a
`model.stl` lies next to the trace).

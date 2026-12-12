<div align="center">

# cadflash

**Turn an STL into editable CAD, one feature at a time.**

[![CI](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hsuehntuee/cadflash/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#install)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[**Interactive demos**](https://hsuehntuee.github.io/cadflash/) · [Install](#install) · [CLI](#cli) · [Releases](https://github.com/hsuehntuee/cadflash/releases)

[![Rebuild an Arduino case and edit its holes and notches](docs/media/hero.gif)](docs/media/hero.mp4)

<sub>"Arduino Cases" by variador, CC0 · [Video](docs/media/hero.mp4)</sub>

</div>

- Rebuild plates, holes, pockets and turned features from STL, OBJ or PLY files.
- Change dimensions in the browser and export CadQuery, OpenSCAD, STL or STEP.
- Trace a sketch or photo into DXF. Everything runs locally on your CPU.

## Install

Use Python 3.10+ in a virtual environment.

```bash
git clone https://github.com/hsuehntuee/cadflash.git
cd cadflash
python -m pip install ".[mesh,sketch]"
cadflash ui
```

Drop a mesh or image into the viewer. For STEP export, install `".[mesh,sketch,cad]"` instead.

## CLI

```bash
cadflash convert part.stl -o out/
cadflash ui out/trace.jsonl
cadflash edit out/ --list
cadflash edit out/ --set body_corner_r=4 -o edited/
cadflash share out/trace.jsonl -o replay.html
```

Use a parameter name from `--list`. Open `replay.html` in any browser to share the reconstruction offline.

### Sketch to DXF

```bash
cadflash sketch2dxf sketch.png --width-mm 100 -o drawing/
```

[![Trace a sketch into lines, arcs and circles](docs/media/sketch.gif)](docs/media/sketch.mp4)

## Demos

```bash
cadflash demo a --seed 0                 # 3D part
cadflash ui cadflash_out/a-0/trace.jsonl
cadflash demo b --seed 0                 # 2D sketch
cadflash ui cadflash_out/b-0/trace.jsonl
```

[Explore nine recorded examples](https://hsuehntuee.github.io/cadflash/) · [Offline gallery](docs/gallery/index.html)

## License

[Apache 2.0](LICENSE) · [Model credits](NOTICE)

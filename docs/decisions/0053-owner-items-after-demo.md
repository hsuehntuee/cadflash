# 0053. Items that need the owner after the demo milestone

Status: proposed, awaiting owner approval
Date: 2026-12-11

## Context
The milestone itself needs no download and no remote machine. Making its result visible does
need steps that only the owner or the orchestrator may take. The items of decision 0043 stay
open and are not repeated here.

## Wanted, in priority order

| # | Item | Who | Size or cost | Why |
|---|---|---|---|---|
| 1 | Push of the demo tree to `main` | orchestrator | about 20 MB of new media and gallery in the history | the README hero is public only then |
| 2 | Enable GitHub Pages, source `main`, folder `/docs` | owner, repository settings | none | serves `docs/gallery/index.html` as a live, scrubbable gallery; the README link then opens the page instead of its source |
| 3 | Upload `docs/media/hero.mp4` through the GitHub web editor into the README (drag and drop), replacing the GIF at the top | owner | none; the file is then hosted by GitHub's attachment service | an inline video is sharper and a tenth of the GIF's bytes |
| 4 | Set the repository's social preview image to `docs/media/hero.png` | owner, repository settings | none | the card shown when the link is shared |
| 5 | Repository description and topics (`cad`, `stl`, `step`, `reverse-engineering`, `cadquery`, `openscad`, `3d-printing`) | owner | none | search |
| 6 | Any post (Hacker News, Reddit, X) | owner | none | the lead's advice is to wait for the launch gate of decision 0034: a green CI run and the M4 held-out result; a demo that outruns the numbers costs trust |
| 7 | Photos of hand sketches for the Track B clip (decision 0042 item 4) | owner's phone | under 500 MB | replaces the generated sketch |

Not requested: a download, the remote RTX 5090, money, a PyPI release.

## Consequences
- Without item 2 the gallery works after cloning and from the single file; the README says so.
- Without item 3 the README shows the GIF.

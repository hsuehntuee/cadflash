# 0002. License

Status: accepted
Date: 2026-12-09

## Context
Most CAD reconstruction repositories are non-commercial (CC BY-NC) or have unclear weights
licences, and at least one (CADFit) mentions a provisional patent. A permissive licence is one
of our few structural advantages.

## Options
1. Apache-2.0: permissive, explicit patent grant, accepted by companies.
2. MIT: shorter, no patent grant.
3. AGPL/GPL: protects against closed forks, but blocks the FreeCAD-plugin, SaaS and
   agent-tool integrations we want other people to build.

## Decision
Apache-2.0 for code, generated data and any weights we release. Weights will only be trained on
our own procedural data plus CC0 / CC BY data (SPEC 6.2). We do not read or copy code from
non-commercial repositories.

## Consequences
- `LICENSE` and `pyproject.toml` already say Apache-2.0; no change.
- Every new runtime dependency must be permissive. manifold3d (Apache-2.0), trimesh (MIT),
  numpy/scipy (BSD) are fine. CadQuery (Apache-2.0) wraps OCCT (LGPL-2.1 with exception): allowed
  only as an optional extra, never bundled.

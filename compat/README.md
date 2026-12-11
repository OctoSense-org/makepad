# compat

Crates that apps on the OctoSense fork of Makepad depend on and upstream `work` has no
equivalent for, ported so those apps run under relax (hagency-desktop / Rinx):

- `makepad-markdown`: the fork's `libs/markdown` (Markdown parsing and passive HTML rendering),
  copied unchanged from OctoSense-org/makepad a0ad1839c.
- `makepad-markdown-widgets`: the fork's `libs/markdown_widgets`, ported to this tree's widgets.

They are not workspace members.

## The fork's app crate names

OctoSense (and Octoscript-Makepad) name Makepad's apps by the fork's crate names
(`makepad-calculator`, `makepad-terminal`, …); upstream renamed them
`makepad-app-<name>`. Each of those crates here is that old name re-exporting the new
crate, with its `standalone` feature forwarded. `makepad-ai` is empty: the OctoSense
features that need it are off until that library is ported to the HAL widgets.

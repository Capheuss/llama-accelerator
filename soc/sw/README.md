# soc/sw/

Board-side software that is not part of llama.cpp: the run-time bitstream load and unload
script with the PS configuration check (#8), the tutorial-style driver used for bring-up (#6),
and a device tree overlay if one turns out to be needed.

Anything run on the shared board that loads a bitstream, inserts a module or changes CPU mode
needs a heads-up in the team channel first (AGENTS.md section 4).

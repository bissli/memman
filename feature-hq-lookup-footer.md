# Feature Request: Lookup Footer for `hq` Rows in Recall

## Problem

`memman recall` prints a row's `hq` meta as a trailing tag:

    6b31e3ee 0.74 2026-10-20 alice | The retry cap stays at three ... [hq=.handoff/retry-policy/]

The tag names the handoff folder that holds the row's evidence: the probe
scripts, their outputs and the findings index. Nothing in the recall
output or the SessionStart text says how to follow it. An agent that sees
the tag either ignores it and re-derives the result, or greps the folder
raw. A large handoff can hold hundreds of output files, and a raw grep
hits cycle snapshots that repeat the same finding many times.

The handoff tool already has the right lookup:

1. `hq standing <slug> --grep "<a figure or phrase from the row>"` prints
   the matching finding, whose `source:` line names the output file and
   the note section behind it.
2. `hq artifacts <slug> | grep <file>` names the probe that wrote the
   file.
3. `hq read <slug> <path> --section <anchor>` reads the note.

## Request

When any row on a recall page carries `hq`, print one footer line below
the rows:

    [hq] evidence: hq standing <slug> --grep "<phrase>", then hq artifacts <slug>

Add the same line to the Recall section of the SessionStart text, so an
agent knows the route before its first recall.

## Scope

- One static line, printed once per page, only when an `hq` row appears.
- No listing of the handoff's files, and no call into `hq` from memman.
- A per-row finding id (`--meta hqid=e94`) would turn step 1 into one
  exact command. Hold it until a phrase grep misses in practice, since
  it adds a field to every `memman remember`.

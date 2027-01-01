# memman

## Recall

On a new user message, a new task, a topic switch, a design decision,
or a delegation, the agent first runs

    memman recall "<focused query>"

The query is focused keywords, never the raw user prompt. The
exception is a direct follow-up whose topic is already in context.
The agent judges each row against the query, never against a fixed
score, and opens one with `memman insights show <id>`.

## Remembering

A finding is worth storing when a later session without it would
redo work, repeat a mistake, or ask the user again. Anything else
stays out. So does a fact that one read or search of the code,
config, or cloud account recovers.

Worth storing:

- a user preference, only when it changes future work and no file
  that loads every session already holds it
- a decision or user ruling about the work, with its reason
- a system, vendor, or tool fact the code does not show, or a data
  problem
- a root cause and its fix
- an experiment's result and what it means
- an approach ruled out, with the reason
- a hard-to-derive conclusion about code: a cause across files, a
  non-obvious interaction

The agent stores a user correction or ruling about the work at once.
A claim about how unsettled code or design works waits for the commit
or the end of the task, whichever is first. Any other settled finding
never waits. Progress, next steps, plans, open questions,
working-tree state, and receipts never go in.

    memman remember "<self-contained text>"

Every write states the claim that holds, never the event that
changed it.

One thought per call, as one paragraph that opens on its subject and
keeps its reasoning with it. The text names its subject outright,
with no "this" or "it", and never opens with a label or with who
wrote it or when.

    BAD   Decision (alice, 2026-09-24): retry cap stays at three.
    GOOD  The retry cap stays at three, since a fourth try only adds load.

A correction replaces the row it corrects. The new text restates
every claim of the old row still true.

    memman replace <id> "<corrected text>"

The id is from a recall page or an earlier write's reply, even a
write still queued. With neither, recall the topic first.

`remember` replies with `related`: at most three rows sharing the
most words with the new text. The agent acts only on a row with an
outdated sentence. `memman forget <id>` retires the outdated row
when the new row holds all its still-true claims. Otherwise
`replace` it with only those claims. When every listed row is
outdated, the agent recalls the topic.

memman refuses text over 1,000 bytes. A behavioral rule
("always", "never") goes to the project CLAUDE.md `## Directives`
section instead.

The memman skill is the full manual: what never to store,
corrections, `related`.

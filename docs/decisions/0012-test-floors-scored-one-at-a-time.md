# ADR 0012: Score each test floor once, on its own day, with a list fixed first

- Status: Accepted
- Date: 2026-12-07
- Plan step: P5a

## Context

The real photos are the only check that the models work outside the simulator,
so the test set has to be used once and only once (P5). Floor 15 is validation,
and floors 14 and 2 are test. Floor 14 was shot and labelled by 2026-12-07, but
floor 2 could not be shot until the morning of 2026-12-08, the day the report is
due.

Waiting for both floors would leave no time to write up the results. Scoring
floor 14 first and floor 2 later opens two ways to fool myself. I could change
the list of models after seeing floor 14's numbers, for example by dropping a
model that did badly. Or I could shoot floor 2 to cover what floor 14 got wrong,
which would make it a sample chosen with knowledge of the test results.

## Decision

Each test floor is frozen and scored on its own day, and the model list is fixed
before the first one is scored.

- `real.refreeze` adds a floor to `docs/real-photo-manifest.json` and leaves
  every entry already in it as it was. It refuses if a frozen photo changed or a
  photo was added to a frozen floor.
- The harness scores one floor with `real-test:14` or `real-test:02`.
- `scripts/real_test.sh` holds the full model list and was committed (7642549)
  before floor 14 was scored. It refuses a floor without a committed manifest,
  and a floor that is already in `runs/harness/real-test.jsonl`. Every result
  row records the commit it ran at.
- Floor 2 is shot as floors 14 and 15 were, with the same heights and the same
  mix of corridors, doors, signs and open areas, not aimed at what floor 14 got
  wrong.
- The report gives each floor and their mean, and says that floor 2 was frozen
  and scored later.

## Consequences

- Git history shows the list was committed before the manifest that froze floor
  14, and each score row names the commit it ran at, so anyone can check that
  the list did not change between the two floors. The score logs themselves are
  not in git.
- A crash during a floor's run means deleting its rows by hand. That is
  deliberate, so a rerun is a visible choice that the report has to mention.
- Floor 14's numbers are known while floor 2 is shot. The protocol limits what
  that knowledge can change, but cannot remove it.
- If floor 2 is not ready in time, floor 14 alone is the test set, and the
  report says so.

## Alternatives considered

- **Wait and score both floors together.** The cleanest protocol, but floor 2's
  photos arrive on the due date, which leaves no time to write up any of the
  real-photo results.
- **Use floor 14 alone.** Simple, but 60 photos from one floor is a small
  sample. Floor 2 adds a second, independent floor.
- **Treat floor 14 as validation and test on floor 2 only.** This would put the
  floor 14 numbers, already seen, into model choice after the fact, and leave a
  single test floor shot under time pressure.

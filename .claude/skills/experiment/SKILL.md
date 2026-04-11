---
name: experiment
description: Experiment lifecycle commands. Sub-commands: proposal, result, validate.
---

Arguments: $ARGUMENTS

Split `$ARGUMENTS` on the first space into `<sub-command>` and `<args>`.

Read the file for the sub-command and follow its instructions, treating `<args>` as that command's input:

| Sub-command | File |
|-------------|------|
| `proposal` | `.claude/skills/experiment/proposal.md` |
| `result` | `.claude/skills/experiment/result.md` |
| `validate` | `.claude/skills/experiment/validate.md` |

If `$ARGUMENTS` is empty or unrecognized, list the sub-commands above with their descriptions and ask which to use.

---
name: opsx
description: OpenSpec experimental workflow commands. Sub-commands: apply, archive, explore, propose.
---

Arguments: $ARGUMENTS

Split `$ARGUMENTS` on the first space into `<sub-command>` and `<args>`.

Read the file for the sub-command and follow its instructions, treating `<args>` as that command's input:

| Sub-command | File |
|-------------|------|
| `apply` | `.claude/skills/opsx/apply.md` |
| `archive` | `.claude/skills/opsx/archive.md` |
| `explore` | `.claude/skills/opsx/explore.md` |
| `propose` | `.claude/skills/opsx/propose.md` |

If `$ARGUMENTS` is empty or unrecognized, list the sub-commands above with their descriptions and ask which to use.

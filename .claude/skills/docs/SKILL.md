---
name: docs
description: Research documentation commands. Sub-commands: concept, reference, kaggle-summary, vendor.
---

Arguments: $ARGUMENTS

Split `$ARGUMENTS` on the first space into `<sub-command>` and `<args>`.

Read the file for the sub-command and follow its instructions, treating `<args>` as that command's input:

| Sub-command | File |
|-------------|------|
| `concept` | `.claude/skills/docs/concept.md` |
| `reference` | `.claude/skills/docs/reference.md` |
| `kaggle-summary` | `.claude/skills/docs/kaggle-summary.md` |
| `vendor` | `.claude/skills/docs/vendor.md` |

If `$ARGUMENTS` is empty or unrecognized, list the sub-commands above with their descriptions and ask which to use.

---
name: kaggle
description: Kaggle competition commands. Sub-commands: leaderboard, package, push, status, submit.
---

Arguments: $ARGUMENTS

Split `$ARGUMENTS` on the first space into `<sub-command>` and `<args>`.

Read the file for the sub-command and follow its instructions, treating `<args>` as that command's input:

| Sub-command | File |
|-------------|------|
| `leaderboard` | `.claude/skills/kaggle/leaderboard.md` |
| `package` | `.claude/skills/kaggle/package.md` |
| `push` | `.claude/skills/kaggle/push.md` |
| `status` | `.claude/skills/kaggle/status.md` |
| `submit` | `.claude/skills/kaggle/submit.md` |

If `$ARGUMENTS` is empty or unrecognized, list the sub-commands above with their descriptions and ask which to use.

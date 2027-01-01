# Change log fragments

Every pull request with a user-visible change adds a file to this directory
instead of editing `CHANGELOG.md`. At a release,
[towncrier](https://towncrier.readthedocs.io) collects the files into the
change log and deletes them:

    towncrier build --version 1.7.0 --date 04Dec26

(`--draft` shows the result without writing anything.)

## The file

Name it `<slug>.<type>.md`, e.g. `energy-cg.enh.md`. The slug is any short
name in lower case with dashes; it only has to be unique and does not appear
in the change log. The type is one of

| type    | prefix in the change log | for                  |
|---------|--------------------------|----------------------|
| `enh`   | `ENH:`                   | a new feature        |
| `bug`   | `BUG:`                   | a fix                |
| `api`   | `API:`                   | an interface change  |
| `perf`  | `PERF:`                  | speed or memory      |
| `maint` | `MAINT:`                 | maintenance          |
| `tst`   | `TST:`                   | tests                |
| `doc`   | `DOC:`                   | documentation        |
| `build` | `BUILD:`                 | the build            |
| `ci`    | `CI:`                    | continuous integration |

The file holds the text of one bullet, without the `- ` and the prefix, e.g.

    Conjugate gradients can stop on an estimate of the energy-norm error relative to the
    solution's energy, at one global reduction per iteration less than the residual test

towncrier adds the prefix and rewraps the text at 100 columns, so where the
lines break in the file does not matter. `towncrier create --content "..."
energy-cg.enh.md` writes the file for you.

## Style

- One file per user-visible change, at most 200 characters including its
  `- TYPE: ` prefix (checked). No bullet or prefix of your own (checked).
- Say what changed for the user and, if useful, why or by how much. Omit
  internals: no function, class, file or variable names, no environment
  variables, no commit or PR references.
- Small related fixes may share one file. No trailing period (checked).
- A follow-up pull request that changes an entry of a pull request not yet
  released edits that file instead of adding one.

A pull request without a user-visible change carries the label
`no-changelog`; otherwise CI asks for a fragment. Entries already released
keep the same length and line width (a test checks `CHANGELOG.md`). The fragments a pull
request adds or changes are checked in either case. To check locally:

    python .github/check_changelog_fragments.py

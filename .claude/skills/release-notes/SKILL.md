---
name: release-notes
description: Write the GitHub release notes of a crate of rust-libs and publish or edit the release, always in the same format. Use for every release (after the tag), and when asked to write, fix or standardize release notes.
---

# Release notes

Every release of a crate has a GitHub Release with notes in the format below.

## Steps

1. CI green on the commit, tag `<crate>-vX.Y.Z` pushed.
2. Read what changed: `git log <previous tag>..<tag>`, and the diff of the
   public items (`git diff <previous tag> <tag> -- crates/<crate>/src/lib.rs`).
   Compatibility is stated from the diff, not from the version number.
3. Write the notes to a file outside the repository, from `template.md`.
4. Publish: `gh release create <tag> --verify-tag --title "<crate> X.Y.Z" --notes-file <file>`.
   An older version being filled in takes `--latest=false`. To change a
   release: `gh release edit <tag> --notes-file <file>`.
5. Read it back with `gh release view <tag>`.

## Rules

- English, for whoever uses the crate: what changes for them, not how the
  code changed. No commit hashes, test counts or review history.
- Sections in the order of the template; leave out an empty one.
- One bullet per change, one or two sentences, public names in backticks.
- A number goes in only if it was measured for that release.
- A fix says the symptom first.
- The repository is public: no names of private programs, no paths of a
  machine, nothing about a private fork.

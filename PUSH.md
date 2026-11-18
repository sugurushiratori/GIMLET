# Pushing this repository

The repository is already initialised and has one commit, authored and committed as
`Suguru Shiratori <sshrator@tcu.ac.jp>`.

```sh
cd GIMLET
git log --format='%an <%ae> / %cn <%ce>'    # check the identity before pushing

# create an empty public repository named GIMLET on GitHub first, then:
git remote add origin git@github.com:sugurushiratori/GIMLET.git
git push -u origin main
```

## The remote may already have a commit

If the repository was created on GitHub with a README or a licence, `git push` is rejected because
the two histories are unrelated. Check first:

```sh
git ls-remote origin
```

Nothing listed means the remote is empty and the push above just works. If it lists a `main`, and
that commit is only GitHub's initial file, overwrite it:

```sh
git push -u --force origin main
```

Never force-push once anyone else has cloned the repository.

## Zenodo

The GitHub-Zenodo integration is already enabled for this repository, so a release gets a DOI
automatically. Then:

```sh
git tag -a v1.0.0 -m "Release accompanying the JCP paper"
git push origin v1.0.0
```

and publish a GitHub release from that tag. Zenodo archives the whole repository, including the
data and the weights, and mints a DOI. Add that DOI to `CITATION.cff` and to the paper's data
availability statement, and `git push` the change.

## Before publishing, check

* `REPRODUCTION.md` no longer says *pending* (the Kuramoto-Sivashinsky and rotated-frame runs).

Settled already: `torch-ssbroyden` is public; Scimba is MIT (Copyright (c) 2023 Emmanuel Franck,
reproduced in `LICENSES/scimba-MIT.txt`); the co-authors agree to the MIT licence.

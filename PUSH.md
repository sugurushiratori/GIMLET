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

## Zenodo

Enable the GitHub-Zenodo integration for this repository on https://zenodo.org/account/settings/github/
*before* making a release. Then:

```sh
git tag -a v1.0.0 -m "Release accompanying the JCP paper"
git push origin v1.0.0
```

and publish a GitHub release from that tag. Zenodo archives the whole repository, including the
data and the weights, and mints a DOI. Add that DOI to `CITATION.cff` and to the paper's data
availability statement, and `git push` the change.

## Before publishing, check

* the account name `sugurushiratori` is correct in `README.md`, `CITATION.cff`,
  `THIRD_PARTY.md`, `requirements/torch.txt` and this file;
* `torch-ssbroyden` is public, otherwise `pip install -r requirements/torch.txt` fails for readers;
* the co-authors agree to the MIT licence;
* the Scimba licence terms, for the notice in `THIRD_PARTY.md`;
* `REPRODUCTION.md` no longer says *pending* (the KS and rotated-frame runs).

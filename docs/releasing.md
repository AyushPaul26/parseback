# Releasing

For maintainers. A release is a tag: the [workflow](../.github/workflows/release.yml) builds, tests and publishes it.

## Once, before the first release

On GitHub, in the settings of the repository:

1. Turn on **Discussions** and **private vulnerability reporting**. The documentation sends people to both.
2. Create the environment **`pypi`**, with yourself as a required reviewer, and allow only tags `v*` to deploy to it.
3. Add a ruleset for `main`: changes come from pull requests, the checks of CI must pass, and nobody can force a push.
4. Add a ruleset for the tags `v*`, so that they cannot be moved or deleted.
5. Turn on secret scanning with push protection, and Dependabot alerts.

On PyPI, add a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for the
project `parseback`, with the owner and the name of the repository, the workflow `release.yml` and the environment
`pypi`. There is no token to keep.

## Every release

1. Run the [Real models](../.github/workflows/real-models.yml) workflow by hand, and wait for it to pass.
2. Open a pull request that sets the version, with `uv version 0.2.0`, and gives `CHANGELOG.md` a section for it with
   the date, as in `## [0.2.0] - 2027-01-31`. Update the links at the end of that file.
3. Merge it, and tag the merged commit:

   ```console
   $ git switch main && git pull
   $ git tag v0.2.0
   $ git push origin v0.2.0
   ```

4. Approve the deployment to `pypi` when GitHub asks. The workflow stops before that if the tag, the version and the
   changelog do not agree, if a test fails, or if the wheel does not work on its own.
5. Try what users will get: `uvx parseback@0.2.0 derive Qwen/Qwen3-8B`.

## Which number

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0:

- a new **minor** version (0.2.0) may change the Python API, the exit codes, the statuses of the report or the oldest
  Transformers that is supported, and the changelog says how to adapt
- a new **patch** version (0.1.1) reads more, or fixes something, without breaking what worked

## When something went wrong

A version on PyPI cannot be replaced. Yank it there, which hides it from new installations without breaking those that
ask for it by number, and release a new patch version.

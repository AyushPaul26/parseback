# Contributing

Thank you for helping. Bugs, ideas and questions are all welcome, and so are pull requests of any size.

## A model that does not work

This is the most useful report there is. Open an issue with the name of the model and the output of
`parseback derive org/model`. Nothing else is needed, because anyone can run it again.

If you want to fix it yourself, [How it works](docs/how-it-works.md) explains the code in ten minutes.

## Set up

You need [uv](https://docs.astral.sh/uv/). It takes care of Python and of the dependencies.

```console
$ git clone https://github.com/nulleondev/parseback
$ cd parseback
$ uv run pytest
```

The tests take a few seconds. They need no GPU, no connection and no account.

Before you open a pull request:

```console
$ uv run ruff format
$ uv run ruff check
$ uv run ty check src
$ uv run pytest
```

## Teach it a new format

1. **Write a test that fails.** If the format is new, add a small chat template to `tests/formats/`. If it is an odd
   detail of a format that already works, add it to `tests/test_quirks.py` instead. Write the template yourself, as
   small as it can be: do not copy the one of the model, since its license may not allow it.
2. **Make it pass.** Most changes go in `layout.py` or `calls.py`. Look for what the chat template prints, not for the
   name of the model: a rule must work for any model that writes the same way.
3. **Save the expected result** of a new format: `uv run parseback derive tests/formats/new.jinja >
   tests/formats/new.json`. Read it, and check that you would have written the same.
4. **Try real models**: `uv run benchmarks/models.py org/model` adds yours to the table, and without arguments it tells
   whether any other changed. This one needs a connection.

## What we care about

- **The proof is the referee.** If a change makes a probe pass by weakening the probe, it is not a fix.
- **Refuse instead of guessing.** A clear `Underivable` is better than a template that is quietly wrong.
- **Everything that parseback writes must work in Transformers 5.16, vLLM 0.35 and SGLang 1.0.1**, and not only in the
  newest parser. `test_engines_can_serve_it` has the list of what they accept.
- **Patterns must be safe on any text.** See [Bounded patterns](docs/how-it-works.md#bounded-patterns).
- **Small and readable.** There are no plugins and no options that nobody asked for. Comments say why, not what.

## Pull requests

- One change per pull request, with a line in `CHANGELOG.md` if users will notice it.
- You may use AI tools. You are responsible for what you send, so read it and test it first, and be ready to explain it.
- Your contribution is under the [Apache License 2.0](LICENSE), like the rest. There is nothing to sign.

We try to answer within a week. If we do not, please remind us in the thread.

How a version gets published is in [Releasing](docs/releasing.md).

Everyone here follows the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, see
[SECURITY.md](SECURITY.md).

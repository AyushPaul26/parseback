# Roadmap

This is where parseback is heading, in order. It is a plan and not a promise, and what users report comes first. To
discuss any of it, or to add something, [start a discussion](https://github.com/nulleondev/parseback/discussions).

## Next

- **Run the engines for real.** Serve a few models in vLLM and SGLang with a derived template, and publish what
  happens. Everything so far was measured with the parser of Transformers.
- **`check --engine vllm`.** Say if an engine will refuse a template before you start the server, since each accepts a
  little less than Transformers does.
- **OLMo 3 and Apertus.** They write calls in ways that are refused today. Good first issues for somebody who likes
  puzzles.

## Later

- **An option to forgive mistakes of the model**, such as a call that is not closed before the next one starts.
- **A warning when the instructions of a chat template show a different format from the one it prints**, as in Falcon 3.
- **Arguments as nested tags**, for MiniMax M3.
- **A GitHub Action** that runs `parseback check` in the repository of a model.
- **A report as JSON**, for tools that want to read it.

## Not planned

- Repairing invalid JSON. Other tools do this well, and they can run after the parser.
- Parsers for a single model. The point of a `response_template` is that nobody has to write those.
- Running models. parseback only needs the chat template.

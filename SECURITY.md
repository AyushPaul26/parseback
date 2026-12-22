# Security

## Report a problem

Please do not open a public issue. Use a
[private report](https://github.com/nulleondev/parseback/security/advisories/new), which only the maintainers can see.
You will get an answer within a week. When it is fixed we publish an advisory and credit you, unless you prefer not to
be named.

Fixes go into the newest version. Older ones are not patched.

## What to expect from it

parseback works with files from strangers, so this is what it does with them.

- **Chat templates are programs, and it runs them.** They run in the sandbox that Transformers uses for them, without
  access to files, to the network or to Python objects. The sandbox has no limit on time or memory, so a hostile
  template can hang the process or fill the memory. So can the regular expressions of a published
  `response_template`, which `check` runs. If you run parseback on models that anybody can send you, put a limit on
  the process.
- **It does not run code from the Hub.** There is no `trust_remote_code`. `derive --save` copies the Python files of a
  tokenizer that has them, because the tokenizer needs them to load, but does not run them.
- **It does not download weights**, only files with the names that those of a tokenizer have.
- **It does not follow the links in the model directory that you give it.** Git keeps links, so a repository could have
  one to a secret of yours. The exception is the cache of Hugging Face, whose links lead to files named after a hash of
  what is in them.
- **It writes only where you tell it to**, besides that cache, where downloads go. `--save DIR` changes one key of
  `DIR/tokenizer_config.json`. If there is no such file, it first copies those of the tokenizer to `DIR`, which has to
  be new or empty.
- **The command line spells out control characters**, so that a model cannot rewrite what your terminal shows.

The regular expressions of a derived `response_template` run on whatever a model writes, possibly on a server. They are
bounded so that a hostile or stuck model cannot make them take long. If you find a reply that does, that is a security
problem, and we want to know. The parser that runs them has
[a limit of its own](docs/limits.md#replies-made-of-delimiters).

What is in a reply is still up to the model. That a call parses does not make it safe to run.

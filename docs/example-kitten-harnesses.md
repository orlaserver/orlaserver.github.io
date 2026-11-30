# Claude Code and Codex

Create Olive and save the result by following [Python in a Kitten](example-managed-agents-in-kittens.md). Keep Olive running for this example. Install your chosen CLI inside Olive, then run its command from your local terminal.

## Claude Code

With `ANTHROPIC_API_KEY` exported locally, pass the key into the kitten by name. Use `-p` to ask Claude Code a question and print its answer.

```bash
orlactl kitten exec --env ANTHROPIC_API_KEY olive -- claude -p \
  'Read /tmp/agent-result. Reply with just the text in the file.'
```

The expected answer is `kitten online`.

## Codex

Export your OpenAI API key locally as `CODEX_API_KEY`. Use `codex exec` to run one prompt. The example directory has no Git repository, so include `--skip-git-repo-check`.

```bash
orlactl kitten exec --env CODEX_API_KEY olive -- codex exec --skip-git-repo-check \
  'Read /tmp/agent-result. Reply with just the text in the file.'
```

The expected answer is `kitten online`.

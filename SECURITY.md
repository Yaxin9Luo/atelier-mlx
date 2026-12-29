# Security and local data

Atelier MLX is designed for one user on a trusted Mac. Keep it on the loopback interface. Do not expose it through a public tunnel or share it as a multi-user gateway.

- The service issues temporary credentials at startup. Treat the output of `./atelier env` as secret. Avoid shell tracing, terminal recordings and shared logs.
- The local dashboard shows performance and hardware metrics. Anyone able to make requests from the same computer may see those metrics. A session label controls cache reuse and provides no access control.
- On macOS, use a private directory such as the default `~/Library/Application Support/AtelierMLX`. A custom `ATELIER_HOME` must be owned by you with mode `0700`. Keep the directory out of public and shared storage.
- Metrics exclude prompts, answers, images and tool arguments. Reports can still reveal model aliases, hardware and request timing. Use `--no-record` to avoid persistent metrics. This leaves previous records intact.
- Token IDs in RAM may disclose content. Use `--cache-idle` to expire idle prefixes and stop the worker when done. The separate `handoff save` command writes an unencrypted file manifest with relative paths, digests and operator-supplied check labels and results. These are sensitive. Only use a trusted folder and [remove a manifest](docs/agent-memory.md) with `handoff forget` when it is no longer needed. The server has no route to read it.
- SSD snapshots are optional, **unencrypted** and may reveal inputs. Inspect usage with `./atelier cache`. While the server is stopped, `./atelier cache clear --yes` removes all Atelier snapshots in the selected data directory. It does not remove model files or old reports.
- Use trusted local weights with `link`. The preset downloader checks pinned weight digests. Check upstream licenses and do not run untrusted tools. Client permissions, credentials and network behavior remain under client control.

## Reporting a vulnerability

Use the repository's Security tab to send a private report if available. Otherwise open an issue asking for a private reporting channel without disclosing the vulnerability. Please leave secrets, personal data, snapshots and private prompt content out of all reports. Include the affected revision and a minimal synthetic example in the private report.

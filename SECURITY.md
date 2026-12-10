# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x (alpha) | yes, best effort |

## Reporting a vulnerability

Please report privately through GitHub Security Advisories:
https://github.com/OWNER/opmem/security/advisories/new

Do not open a public issue for a vulnerability. Expect an acknowledgement within a few days. This is a small
maintainer team, so fixes are best effort. The maintainers can be reached at this address (placeholder, to be set
before publication): `security@OWNER.example`.

## Scope

In scope:

- The local SQLite store (file handling, schema migration, deletion through `forget`).
- The MCP server (`opmem-mcp`) and its tools: `remember`, `recall`, `forget`, `stats`, `ask`.
- How the library reads credentials: API keys are read from environment variable names that you configure. They are
  never written to the store, to logs or to exports, and keys passed in `request_extra` that look like credentials are
  refused.

What is never sent anywhere: there is no telemetry. The library sends nothing to the maintainers. Memory text is sent
only to the model endpoint you configure (for note writing and for `ask`), and `recall` and `remember` from an MCP
host need no model endpoint at all. Embeddings are computed locally.

Out of scope: the security of the model endpoint you choose, of the MCP host application, and of other users on a
shared machine (the store is a single-user local file with the permissions of your account).

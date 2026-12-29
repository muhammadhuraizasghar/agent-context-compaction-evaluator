# Security policy

## Supported versions

This project is at version 0.1.0 and does not yet maintain parallel release
branches. Security fixes are applied to the `main` branch and included in the
next release. Please test against the current `main` before reporting an
issue that may already be fixed.

## Reporting a vulnerability

Please do not open a public issue with exploit details. Use GitHub private
vulnerability reporting for this repository if it is available under the
Security tab. If that option is not available, contact the maintainer through
the GitHub profile linked from this repository and share only enough detail
to arrange a private exchange. Include the affected version or commit, the
smallest reproduction you have, and the impact you observed.

## Security boundaries

The bundled benchmark is synthetic and the core package makes no network
calls and reads no credentials. That changes when you plug in a real
summarizer or tokenizer: a `Summarizer` implementation receives transcript
content, so sending real conversations to a third-party model is a data
sharing decision for the operator, not something this package does for you.

Compaction is not redaction. Extractive summaries and retrieval keep
original sentences and turns verbatim, including any identifiers or secrets
present in the input. Do not treat a compacted context as safe to publish,
and do not feed production transcripts into benchmark reports without
reviewing what the retained text contains. Token estimates are an
approximation for comparison, not a billing or rate-limit control.

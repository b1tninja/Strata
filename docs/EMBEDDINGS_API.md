# Embeddings from the loaded model (server side only)

**No engine can make embeddings yet.** On a real server `POST /v1/embeddings` still answers 404, also when it is
switched on. This is the server's half; the engine's half is not written.

## Switching it on

`"embeddings_api": true` in the run config. Without it nothing changes.

## What the server does

OpenAI's request and answer: `input` as a string or up to 2048 strings, `encoding_format` `float` or `base64`,
`usage` with the token counts. Token ids as input and `dimensions` are refused with a 400. Vectors are normalised.
Each input takes its own turn, so chat requests can run between the inputs of a long list.

Not done yet: the request monitor, per-key limits and the admission limit do not count these requests.

## What an engine has to offer

`engine.embed(ids, cancel) -> list[float]`: one vector for one input, the final-layer hidden states (after the output
norm, before the output head) averaged over the tokens. It must leave the conversation cache as it was.

## What is not known

How well these vectors search. A chat model is not trained for it. Measure against a dedicated embedding model on the
same documents and questions before relying on them. Speed is not measured either.

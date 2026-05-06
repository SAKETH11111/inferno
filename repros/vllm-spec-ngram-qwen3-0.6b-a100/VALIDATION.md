# Validation

Primary A100 repro:

```text
prompt: "serving" * 48
baseline vs ngram speculative: 20/20 mismatches
```

Representative baseline output:

```text
'\nOkay, let\'s see. The user provided a string of "servingservingservingservingservingservingservingservingservings'
```

Representative ngram speculative output:

```text
'\nOkay, let\'s see. The user has provided a string of "servingservingservingservingservingservingservingservingserv'
```

Control prompt:

```text
prompt_sha256=b6121388b5507fd3e4e2354da3e558b58a239a53976c3406815c7c90031f2a9a
baseline vs ngram speculative: 20/20 matches
```

The control prompt used the same model, servers, and generation parameters.

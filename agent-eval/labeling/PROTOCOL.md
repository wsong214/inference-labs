# Human trace labeling protocol

This packet is for **human** labels. Model-made labels are not a substitute.

## Sample

After a real GPU run, build the unlabeled sample:

```sh
python -m eval.labeling \
  --traces runs/modal/main/traces_react.jsonl runs/modal/main/traces_verifier_retry.jsonl \
  --out labeling/sample-50.jsonl
```

The command refuses to run if fewer than 50 real traces exist.

## Labels

For each row, fill:

- `human_label`: `correct` or `incorrect` relative to the task prompt and gold key
- `human_taxonomy`: one of `retrieval`, `reasoning`, `schema_or_tool_misuse`, `premature_stopping`, `hallucinated_evidence`, `verifier_failure`, `correct`, `other`
- `human_notes`: one sentence

Programmatic grades stay in `programmatic_success`. Do not overwrite them.

## What this is not

- Not an LLM judge
- Not a Cohen's kappa against a judge (the judge was dropped)
- Not complete until a person fills all 50 rows

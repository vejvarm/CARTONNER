# Recovered research state

This branch preserves the locally modified CARTON/CARTONNER research code and evidence as found in
July 2026. It is an archive, not the clean rerun implementation. New controlled experiments belong
in the sibling `CARTON-family-repro` repository.

Useful recovered material:

- `experiments/results/old/train_multitask_original_code_params.log` is the 2022 CARTON training
  log ending at epoch 100 with validation loss 0.0283.
- `experiments/snapshots/CARTONNER__e*.pth.tar` contains a later 200-epoch CARTON-style extension;
  filenames record 0.2121 at epoch 100, 0.2062 at epoch 200, and minima around 0.2052.
- `lab/train_stat_scripts/stats_from_train_log.py` and its adjacent outputs preserve the recovered
  plotting workflow.
- `knowledge_graph/entity_embeddings.jsonl` is an 11 GB JSONL collection of 768-dimensional entity
  label embeddings used by the experimental entity pointer.

The 200-epoch extension is not suitable as the clean reviewer response. In this recovered port,
entity batch padding and the explicit `NA` candidate could share a zero representation and padded
candidates were not consistently masked. Its trend is audit evidence only.

Credentials formerly embedded in `constants.py` were removed. Elasticsearch authentication now
uses the `ELASTIC_PASSWORD` environment variable.

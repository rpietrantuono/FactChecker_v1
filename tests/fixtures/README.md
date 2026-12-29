# Test fixtures

`averitec_dev_sample.json` contains the first 20 claims of the AVeriTeC
development set, unchanged, taken from https://github.com/MichSchli/AVeriTeC
(Schlichtkrull, Guo, Vlachos, "AVeriTeC: A Dataset for Real-world Claim
Verification with Evidence from the Web", NeurIPS 2023 Datasets and Benchmarks).
The dataset is released under CC BY-NC 4.0.

The AVeriTeC knowledge store and the FEVER data are not redistributed here.
The tests build small stand-ins in the same file formats:

- knowledge store: one `<claim id>.json` file per claim, JSON Lines, each line
  with a `url2text` list of sentences (here filled with the gold answers of
  the sample claims plus filler text);
- FEVER: claims with `evidence` as `[[annotation_id, evidence_id, page, sentence]]`
  and an SQLite database with the `wiki_articles` and `wiki_fts` tables.

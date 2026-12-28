# Third-Party Notices

The Python source code of **ai-memory** is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

This repository also bundles a compact derived lexical frequency asset under a separate open data license:

## `src/ai_memory/nlp/data/ru_en_zipf.zlib`

- **License:** Creative Commons Attribution-ShareAlike 4.0 International (**CC BY-SA 4.0**)
  - Full license text: <https://creativecommons.org/licenses/by-sa/4.0/>
- **Original Source:** [HermitDave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) (2018 OpenSubtitles word frequency lists: `content/2018/ru/ru_50k.txt` and `content/2018/en/en_50k.txt`, derived from OpenSubtitles corpus data).
- **Modifications / Derivation:**
  - Generated reproducibly by [`scripts/build_ru_en_zipf.py`](scripts/build_ru_en_zipf.py).
  - Russian surface forms (`ru_50k.txt`) are lemmatized with `pymorphy3` (weighting ambiguous homonym parses by `parse.score`, normalizing `ё -> е` after lemmatization) and their surface probabilities are summed per canonical lemma before converting to the Zipf scale (`log10(sum_p * 1e9)`).
  - English surface forms (`en_50k.txt`) are lemmatized with `simplemma` (`lang="en"`) and summed per lemma before converting to Zipf scale.
  - Filtered to the top 12,000 Russian lemmas and top 10,000 English lemmas (`Zipf >= 2.50`), rounded to centi-Zipf integers (`round(zipf * 100)`), sorted alphabetically, and stored as a zlib-compressed UTF-8 TSV table (`ru_en_zipf.zlib`).
- **ShareAlike Notice:** Any redistribution or modified derivative of `src/ai_memory/nlp/data/ru_en_zipf.zlib` must preserve attribution and remain under CC BY-SA 4.0. This applies solely to the bundled frequency data file and does not change the MIT license of the `ai-memory` source code.

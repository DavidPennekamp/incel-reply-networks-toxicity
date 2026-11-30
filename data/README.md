# Data

The scraped forum data are not shared. The folders here show where each input goes. Everything
else under `data/` (`pipeline*/`, `graphs/`) is written by the pipeline.

| Folder | Contents | Where it comes from |
|---|---|---|
| `incels_is/tar/` | the crawled thread pages, as `.tar.xz` archives of HTML files | `src/crawl_incremental.py` |
| `incels_is/parquet_final/` | `posts.csv`, `references.csv`, `threads.csv` | `src/parse_forum_pseudonymized.py` (needs `PSEUDO_SALT_{USER,THREAD,POST}`) |
| `models/` | `lid.176.bin`, fastText's language identification model | https://fasttext.cc/docs/en/language-identification.html |
| `external/gajo2023/` | incel-BERT, the labelled data `IFD-EN-5203.csv` and the fine-tuned classifiers (`hs_seed<s>/`) | downloaded and trained by `src/gajo_toxicity.py` (only for `TARGET_SCORE=gajo`) |
| `external/extremism/` | a clone of https://github.com/humanlab/extremism at commit `50543df45270825a9c672379122ea8911bc6b9a5` | clone by hand (only for `TARGET_SCORE=extremist_eleven`) |

Toxic-BERT (`unitary/toxic-bert`) and the Extremist Eleven embedder
(`mixedbread-ai/mxbai-embed-large-v1`) are downloaded from Hugging Face on first use.

## The three CSVs

Ids are salted SHA3-256 hashes. Empty values and `None` are read as missing.

- `posts.csv`: `thread_id, post_id, author_id, datetime, text`
- `references.csv`: `post_id, referenced_post_id` (a post quoting an earlier post in the same thread)
- `threads.csv`: `thread_id, title, author_id, datetime, tag, category, subcategory`

```bash
git clone https://github.com/humanlab/extremism data/external/extremism
git -C data/external/extremism checkout 50543df45270825a9c672379122ea8911bc6b9a5
```

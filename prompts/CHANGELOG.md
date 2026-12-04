# Prompt changelog

Each version is a file in this folder and is never edited once released. A change is a new version with a section here
saying what changed and why, and the results it was released with ([RESULTS.md](RESULTS.md)).

## store_figures v1

Released 30 Nov 2026 with the store-figures assistant. The model must:

- answer from the supplied facts only and quote every figure exactly as written;
- add no figure, store name, advice, opinion or comparison that isn't in the facts;
- say so in one sentence when the facts don't answer, and keep under 60 words.

These are the things the guard checks.

Results: stand-in run recorded 4 Dec 2026. No real-model run recorded yet.

## handbook v1

Released 30 Nov 2026 with the handbook assistant. The model must:

- answer from the numbered excerpts only and cite the excerpt id after every sentence;
- use no figure, name or claim that isn't in the excerpts;
- say so when the excerpts don't answer, and be brief.

The citation guard checks the citations, the figures and that each sentence is supported.

Results: stand-in run recorded 4 Dec 2026. No real-model run recorded yet.

# Paper Lookup: detailed usage, read on demand

This file keeps the upstream notes on identifiers, credentials, requests, pagination, script examples and output. Read only the sections the current operation needs, not the whole file every time. All local paths are relative to the skill root; endpoints and response formats follow each database's reference file. Sizes, limits and historical responses in the examples are not current query results.

### Cross-Database Queries

| User is asking about... | Databases to query |
|---|---|
| Everything about a paper (metadata + citations + OA) | Crossref + Semantic Scholar + Unpaywall |
| Entities mentioned in a paper | PubTator3 export + PubMed/Europe PMC for the record |
| Affiliation string to a stable org ID | ROR (`affiliation=`), then OpenAlex for that org's works |
| Comprehensive literature search | PubMed + Europe PMC + OpenAlex + Semantic Scholar |
| Find and read a paper | PubMed (find) + Unpaywall (OA link) + Europe PMC or CORE (full text) |
| Preprint and its published version | Europe PMC or bioRxiv/medRxiv + Crossref |
| Author overview with citation metrics | Semantic Scholar + OpenAlex |

**Preprint keyword search — use Europe PMC.** bioRxiv and medRxiv have *no keyword search* of their own: only date-range browsing and DOI lookup. Europe PMC indexes both and searches them directly:

```bash
curl -s --get "https://www.ebi.ac.uk/europepmc/webservices/rest/search" \
  --data-urlencode 'query=(SRC:"PPR" AND PUBLISHER:"bioRxiv" AND "organoid")' \
  --data-urlencode 'format=json' \
  --data-urlencode 'pageSize=10' \
  --data-urlencode 'resultType=lite'
```

Take the `10.1101/...` DOIs from those results to the bioRxiv/medRxiv API for preprint-specific metadata such as the published-version link. Semantic Scholar and OpenAlex also index preprints and remain reasonable alternatives.

When a query genuinely spans multiple needs (e.g., "find papers on CRISPR and get me the PDFs"), query the relevant databases and reconcile — find candidates in one, resolve open access per-DOI in another.

## Common Identifier Formats

Different databases use different identifier systems. When a lookup fails, a wrong identifier format is the most common cause — check here first.

| Identifier | Format | Example | Used by |
|---|---|---|---|
| DOI | `10.xxxx/xxxxx` | `10.1038/nature12373` | All databases |
| PMID | Integer | `34567890` | PubMed, PMC, Europe PMC, Semantic Scholar |
| PMCID | `PMC` + digits | `PMC7029759` | PMC, Europe PMC |
| arXiv ID | `YYMM.NNNNN` or legacy `archive/YYMMNNN` | `2103.15348`, `hep-th/9901001` | arXiv, Semantic Scholar |
| OpenAlex ID | `W` + digits | `W2741809807` | OpenAlex |
| Semantic Scholar ID | 40-char hex | `649def34f8be...` | Semantic Scholar |
| Europe PMC ID | `{source}/{id}` pair | `MED/32117569`, `PPR1283561` | Europe PMC |
| ORCID | `0000-XXXX-XXXX-XXXX` | `0000-0001-6187-6610` | OpenAlex, Crossref |
| ISSN | `XXXX-XXXX` | `0028-0836` | Crossref, OpenAlex, DOAJ |
| ROR ID | `https://ror.org/` + 9 chars | `https://ror.org/05a0ya142` | ROR, OpenAlex, Crossref |
| OCI | `{citing}-{cited}` omid suffixes | `06101801781-06180334099` | OpenCitations |
| Zenodo record | integer, concept ≠ version | `3246411` (version of `3246410`) | Zenodo |
| BioStudies accession | `S-` / `E-` prefix | `S-BSST12345`, `E-MTAB-1234` | BioStudies |

**Cross-referencing IDs:** Semantic Scholar accepts DOI, PMID, PMCID, and arXiv ID via prefixes (`DOI:10.1038/nature12373`, `PMID:34567890`, `ARXIV:2103.15348`). OpenAlex accepts DOI and PMID via prefixes (`doi:10.1038/...`, `pmid:34567890`). Use the PMC ID Converter to translate between PMID, PMCID, and DOI. When one database has no result for an identifier, converting it and trying another is usually faster than reformulating the query.

Two traps worth knowing before you convert:

- **A Europe PMC `id` is not unique on its own.** `MED/32117569` and `PPR1283561` are `{source}/{id}` pairs; carry the source.
- **A constructed arXiv DOI is not a portable key.** `10.48550/arXiv.{id}` resolves at doi.org but is not in Crossref, and not every arXiv paper is under that prefix in OpenAlex. Cross-reference by arXiv ID instead. See `references/arxiv.md`.

## API Keys and Access

Most of these APIs are fully open. A few benefit from a key for higher rate limits, and two need one for their best features.

| Database | Env Variable | Required? | Registration |
|---|---|---|---|
| NCBI (PubMed, PMC) | `NCBI_API_KEY` | No (3 req/s without, 10 with) | https://www.ncbi.nlm.nih.gov/account/settings/ |
| CORE | `CORE_API_KEY` | Yes for full text | https://core.ac.uk/services/api |
| Semantic Scholar | `S2_API_KEY` | No (shared pool without, often 429s) | https://www.semanticscholar.org/product/api#api-key-form |
| OpenAlex | `OPENALEX_API_KEY` | Recommended | https://openalex.org/settings/api |

**Fully open (no key):** Europe PMC (nothing at all — no key, no email), bioRxiv/medRxiv (no documented limits), arXiv (1 req / 3 s), Crossref (add `mailto` for the polite pool), Unpaywall (requires a real `email` parameter — placeholders like `test@example.com` are rejected with HTTP 422), OpenCitations (180 req/min/IP), PubTator3 (3 req/s), Zenodo public search (30 req/min), Figshare public records (recommended 1 req/s), ROR (2000 req / 5 min), BioStudies, DOAJ search (2 req/s).

**Loading keys:** Check the environment first (`$NCBI_API_KEY`, etc.). If a key is absent there and a `.env` exists in the working directory, read **only** the four variables named in the table above — do not load the file wholesale into the environment or into your context, since it routinely holds unrelated secrets that have nothing to do with literature search. If a key is missing, proceed at the lower rate limit and note which key would have helped — don't stall.

Never echo a key, and never let one reach your output. Two of these APIs authenticate by query string, so the URL you fetched *is* a credential — `scripts/paginate.py` redacts `api_key`, `email`, `mailto`, and `tool` values from the provenance it emits, and any URL you record by hand needs the same treatment.

## Making API Calls

**Use `curl` via Bash.** That is what this skill's `allowed-tools` grants, and it is what these APIs need — a summarizing fetch tool cannot serve most of them:

- **Custom headers.** Semantic Scholar authenticates with `x-api-key: $S2_API_KEY`; CORE uses `Authorization: Bearer $CORE_API_KEY`.
- **POST bodies.** Semantic Scholar's `/paper/batch` and `/recommendations/papers/` endpoints, and CORE's complex search, are POST with a JSON body.
- **Raw structured payloads.** arXiv returns Atom **XML**; PMC eFetch and Europe PMC `fullTextXML` return JATS **XML**. `curl` returns the exact bytes so the bundled parsers can work on them.
- **Seeing the real failure.** These APIs signal failure inside a 200 body. `curl` shows you the body and the status; a tool that summarizes prose hides both.

Example with a header and JSON accept:
```bash
curl -s -H "Accept: application/json" -H "x-api-key: $S2_API_KEY" \
  "https://api.semanticscholar.org/graph/v1/paper/DOI:10.1038/nature12373?fields=title,year,citationCount,tldr"
```

### Request guidelines

- **URL-encode query parameters — including brackets.** DOIs contain `/` (encode as `%2F`), and titles and queries contain spaces, quotes, and parentheses. With `curl`, `--data-urlencode` combined with `--get` is the safe way to pass a search term. Never interpolate an unescaped user string into a URL or shell command. Square brackets need `%5B`/`%5D`: curl reads a literal `[` as a globbing range and **exits 3 before sending the request**, which is how the arXiv date-range syntax silently fetches nothing.
- **Serialize requests to rate-limited APIs.** NCBI (PubMed, PMC): 3 req/s without key, 10 with. arXiv: **1 request per 3 seconds** — be patient. Crossref list queries: 1 req/s public, 3 with `mailto`; single records: 5/10 req/s respectively. The paginator conservatively uses 1 req/s.
- **Parallelize across *different* open APIs only.** OpenAlex, Crossref, Semantic Scholar, Europe PMC, Unpaywall, OpenCitations, Zenodo, ROR, BioStudies, and DOAJ can run concurrently; keep it to a handful of requests in flight, and never parallelize against the same rate-limited host. Serialize PubTator3 (3 req/s) and NCBI.
- **Bound total work.** Start with a count or first page. Don't continue past ~1,000 records or ~50 calls without first writing a short plan in your notes (why the larger search is needed, expected calls and records) — the defaults in `scripts/paginate.py` enforce exactly these bounds, and raising them is your decision to record. For truly bulk needs, point to the database's snapshot/dump (Unpaywall, OpenAlex, CORE all offer one).
- **On HTTP 429/503**, honor `Retry-After` or service reset headers and retry once when allowed. A depleted daily budget needs a reset, not a short retry. Semantic Scholar without a key hits this often — one retry, then record that a key would help and switch source.

### Error recovery

1. **Check whether it actually failed.** A 200 is not success here. No `<body>` in JATS, an entry titled `Error` from arXiv, `errCode` in a Europe PMC body, `status: "no articles found"` from bioRxiv — all arrive as 200.
2. **Check the identifier format** — use the Common Identifier Formats table. A PMID won't work in arXiv; an arXiv ID won't work in PubMed directly.
3. **Convert or try an alternative identifier** — if a DOI fails in one database, try the title, or convert to PMID/PMCID via the PMC ID Converter.
4. **Try a different database** — if PubMed returns nothing for a CS paper, try Semantic Scholar or OpenAlex; check the "Also consider" column. For full text, Europe PMC's honest 404 beats eFetch's bodyless 200.
5. **Record the failure** — note which database failed, the error, and what you tried instead. A reported gap is useful; a silent one is misleading.

### Completeness and reproducibility

For exhaustive retrievals or any result that feeds downstream analysis:

1. **Count first** when the API exposes a total (`count`, `total-results`, `meta.count`, `totalHits`, `hitCount`). Several endpoints expose none — bioRxiv DOI and N-most-recent lookups among them — and that is a documented state to report, not a total to invent.
2. **Paginate deterministically** — offset/cursor/token per the reference file — and retrieve in a stable sort order where possible. **Step by the page size the response reported**, never an assumed one.
3. **Reconcile counts** — report expected total vs. retrieved total, pages fetched, and any local filtering you applied.
4. **Fail visible, not plausible** — if pagination stopped early or counts disagree, say so before drawing a conclusion.

`scripts/paginate.py` does all four for the APIs it covers, and distinguishes "you set a bound" from "records went missing."

For a targeted lookup, still record the endpoint, parameters, and access date so the single result can be repeated.

For retraction or correction checks, distinguish the original article from its notice.
A Crossref `update-type:retraction` search can return the retraction notice, whose
`update-to` metadata identifies the affected DOI; inspect that relationship before
labeling a paper. Check the publisher record when status is material, and report
"no notice found in the sources checked" when evidence is absent. An empty OA or
Crossref response does not establish that a paper has never been retracted. See
[Crossref post-publication updates](https://community.crossref.org/t/ticket-of-the-month-june-2026-post-publication-updates-in-metadata-manager/16253).

## Bundled Scripts

Standard library only, Python 3.11+. Each exists because the logic is fragile, repetitive, and has a specific way of going quietly wrong. Run with `python3 scripts/<name>.py --help` for full options.

| Script | Use it for | Exit codes beyond 0/1 |
|---|---|---|
| `scripts/paginate.py` | Walking bioRxiv, medRxiv, Europe PMC, OpenAlex, or Crossref with the correct step, stop condition, rate limit, and count reconciliation | **4** = walk ended on its own but came up short (records missing) |
| `scripts/jats_to_text.py` | PMC / Europe PMC JATS XML → sectioned text | **2** = no `<body>`: metadata only, not full text |
| `scripts/arxiv_atom.py` | arXiv Atom XML → JSON records | **3** = arXiv error feed (arrives as HTTP 200); **5** = throttled (`Rate exceeded.`, plain text, not XML) |
| `scripts/openalex_abstract.py` | Reconstructing abstracts from `abstract_inverted_index` | — |

```bash
# Exhaustive preprint walk, reconciled against the reported total
python3 scripts/paginate.py --api europepmc --query 'SRC:"PPR" AND "organoid"' --max-records 200

# Full text, with the non-OA trap caught rather than reported as success
curl -s "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=7029759&retmode=xml" \
  | python3 scripts/jats_to_text.py - --sections METHODS,RESULTS

# arXiv Atom, with the Error entry and the version suffix handled
curl -s "https://export.arxiv.org/api/query?id_list=1706.03762" | python3 scripts/arxiv_atom.py -

# OpenAlex abstracts, without the duplicate-position bug the naive inversion has
curl -s "https://api.openalex.org/works/doi:10.7717/peerj.4375" | python3 scripts/openalex_abstract.py -
```

`paginate.py --list-apis` prints each API's query format. `paginate.py --dry-run` prints the first URL without fetching, which is the cheap way to check a query before spending calls.

A non-zero exit from any of these is information, not an obstacle. Report what it says; do not work around it by re-parsing the payload yourself.

## Output Format

Lead with the answer, then give the provenance. Structure it like this:

```
## Retrieval Summary
- Query: <what you searched for and why>
- Scope: targeted lookup | exhaustive retrieval
- Databases queried: PubMed (esearch+esummary), Unpaywall (DOI lookup)
- Access date: <date>

## Results
### PubMed
<the papers: title, authors, year, journal, DOI/PMID — the fields the task needs>

### Unpaywall
<OA status and best PDF link>

## Provenance
- Endpoints & parameters: <enough to repeat the call>
- Identifier conversions: <if any>
- Count reconciliation: <expected vs. retrieved, pages fetched, for exhaustive searches>
- Warnings: <empty results, partial pagination, metadata-only full text, missing keys, stale endpoints>
```

Default to a readable summary of the fields that matter, not a raw JSON dump. Raw JSON is fine when the task needs it or the payload is small — quote only the relevant slice and label it as untrusted third-party data. For large full-text pulls (PMC, Europe PMC, CORE), save the payload to a local file and report the path rather than flooding the response.

**Never present metadata as full text.** If `jats_to_text.py` exits 2, the honest report is "full text is not available for this article; here is the abstract and where an open-access copy might be," not a summary built from the title and author list.

---
description: Compare options side by side and recommend one.
argument_hint: "[options and what matters, e.g. 'Kindle vs Kobo for reading in bed']"
read_only: true
tools: [search_web, fetch_url, memory, read_file]
schedulable: false
required_tools: [search_web, fetch_url]
---
Compare: $ARGUMENTS

Use the core preferences supplied with this session to identify the options
and the criteria that matter to me. If either is unclear, ask one short
question first.

Look up current facts (prices, specifications, opening hours, reviews) with
`search_web` and `fetch_url`, and note the date and source of each figure.

Present a compact table with one row per criterion and one column per option,
then a recommendation in two or three sentences that says which option fits me
best and what would change that choice. Mark anything you could not verify.

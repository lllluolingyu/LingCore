# Emotional support with the psycho profile

Use this profile to talk through a difficult day, ask for a listening ear
or work out a manageable next step. It replies in your language. Its tools
are limited to approved memory and web lookups. The clock supplies date and
time context.

## Start a conversation

From the LingCore checkout, connect a ChatGPT account if needed with
`uv run lingcore siwc login`. The bundled ChatGPT choice starts at
`xhigh` effort. To use DeepSeek Flash instead, set
`LINGCORE_PSYCHO_BACKEND=deepseek` and supply `DEEPSEEK_API_KEY` in
your private [profile environment](../profiles/psycho/.env.example) or
the shell. Check your choice before sharing personal details.

```sh
uv run lingcore doctor -p profiles/psycho
uv run lingcore -p profiles/psycho
```

For an installed package, create a writable copy with
`lingcore profile init psycho --destination ./my-support`. Pass that
directory to `-p`. From the LingChat project, run
`uv run lingchat -p ../profiles/psycho` or use **LingCore · Emotional support**
in AgentGUI's stock catalog. Choose the **same profile directory** in each
frontend to share saved notes.

| Try | What it does |
| --- | --- |
| `/listen I felt left out at lunch.` | Invites reflection without advice. |
| `/checkin` | Starts a gentle check-in. |
| “Remember that I like a little time to vent before we brainstorm.” | Proposes a note for approval. |
| `/memories` | Reviews saved entries and their keys. |
| “Please forget my note about venting.” | Proposes removing the entry. |

## What carries over

Each chat has its own history. Approved preferences, goals and helpful
strategies live in the profile's `memory.md`. A change requires confirmation
and is available on the next request, even in another open conversation.
The notes have a 16 KiB limit. The assistant has no tool to search other
chats. Removing a note leaves earlier messages intact.

**Use a private profile directory per person.** Treat `memory.md` and the
local `sessions.db` as sensitive plaintext. A frontend such as AgentGUI can
also keep its own transcript. Keep the directory out of shared storage and
source control. The selected chat provider receives the current conversation
and saved notes. Review the [model switching behavior](model-selection.md)
before changing providers.

## Current facts and news

For a fresh installation choose a trusted JSON-enabled SearXNG server via
`SEARXNG_URL`, or set `LINGCORE_SEARCH_PROVIDER=deepseek` or `exa` and put
the corresponding key in `PSYCHO_SEARCH_API_KEY` in this profile's private
`.env`. See the [environment template](../profiles/psycho/.env.example).
The optional DeepSeek **chat** choice uses a separate variable,
`DEEPSEEK_API_KEY`. You can use the profile without configuring search.

The assistant is instructed to use short public queries, keep personal
details out of searches, verify facts, and cite sources with dates. Review
the actual query or URL before approving it. Each redirect needs separate
approval. You can decline and continue talking. To disable web tools entirely,
set `plugins: [clock]` and `tools: [memory]` in the profile configuration
and restart.

## Limits

This is an AI support profile. It cannot provide clinical care, monitor
your safety or contact emergency services. Its
[role](../profiles/psycho/role.md) and [workflow](../profiles/psycho/workflow.md)
emphasize listening, practical help and reaching out to people nearby when
safety is at stake. The design draws on the
[WHO psychological first aid guide](https://www.who.int/publications/i/item/9789241548205)
and [NIMH guidance on helping someone in emotional pain](https://www.nimh.nih.gov/health/publications/5-action-steps-for-helping-someone-in-emotional-pain).

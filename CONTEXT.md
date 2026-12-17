---
status: Living
updated_at: "2026-12-17"
---

# Domain Context — arxiv_scrubber

## Glossary

- Action — one unit of work the researcher starts with a button or the run schedule starts on its own: the digest run for one announcement, analysing one paper, one paper question, one import of own papers, extracting claims from one draft, one initial review, one search of papers for a period, one connection test, one evaluation run started by the maintainer's evaluation tool. The record of an action (name, object, start and end, outcome) is kept for good. Every language-model call and job event recorded since the activity journal started is attributed to exactly one action. NOT a single model call (an action usually makes several), and NOT a model role.
- Action summary — the short account shown when an action finishes or stops: how many model calls it made, through which connections and models, tokens in and out, money spent (or "counted, not priced" for free and subscription connections), how long it took, its outcome, and a link to its rows in the activity journal. NOT a notification sent outside the product.
- Activity journal — the researcher's page listing every language-model call and every key job event (started, finished, failed, retried, paused for a budget or limit, resumed, interrupted), each with its action, the object it concerns, connection, model, provider address, a worded description of what was sent, tokens, cost, duration and outcome, with filters and totals. It never contains the text of papers, drafts, research claims or keys. NOT the analytics (which counts papers, not work) and NOT the server's technical log.
- AI connection — one way the product reaches a language model, set up by the researcher: a paid API key, a free hosted model, or a subscription signed in through the provider's own command-line tool, with its provider, model list and whether calls cost money. NOT a model role (one connection can serve several roles).
- Announcement — one arXiv publication batch: the set of new and replaced papers arXiv makes public on a given announce day. NOT a single paper, and NOT a calendar day (arXiv skips weekends and holidays).
- Analytics — the page with counts and trends over the papers screened for the researcher, each paper counted once under its latest version: the flow in the subscribed categories, directly related and related otherwise papers, and claim verdicts per research claim over time. NOT spending reports.
- Candidate paper — an arXiv paper from an announcement, an on-demand search or an initial review that is in the researcher's subscribed categories or method categories and has not yet been screened. NOT a paper the researcher already saw in a digest.
- Claim verdict — the system's judgement of how one analysed paper relates to one research claim: supports, contradicts, extends, unrelated or unclear; supports, contradicts and extends always carry the quoted passage they rest on. Supports and contradicts need the same quantity or conclusion as the claim, compatible (or incompatible) within the stated uncertainties, not an exact numeric match; extends means the paper answers the claim's question with a different model, method or data (ADR-0015). NOT a relevance score (a paper can be highly relevant and still unrelated to every claim).
- Cost estimate — what an action that may spend money is expected to do before the researcher starts it: how many papers or calls, which connections and models, and a money range; when it exceeds the researcher's confirmation threshold or the money left in the budget or limit the action draws from, the action starts only after the researcher confirms it; free and subscription work never asks. NOT a limit (the spending budget and one-off limit still cap the real spend).
- Deep analysis — the second, costly stage: reading a paper's full text to produce claim verdicts. Runs only for papers in the directly related group, or in the related otherwise group with a high method relevance, within the spending budget (or, in an initial review, within its one-off limit). NOT screening.
- Digest — the ranked list of screened papers the system prepares for the researcher after each announcement, each with a relevance score and a one-sentence reason. NOT an email or a message; it is read in the web interface.
- Directly related — the review/digest group for papers about the same object and subject of research as the researcher's topics or claims, whatever method they use: the paper's main question is one of the researcher's topics or claims (ADR-0015). NOT a paper that only shares a method.
- Disputed verdict — a claim verdict the researcher has marked as disagree in their feedback; counted apart as "disputed by you" instead of under its kind, while the system's own verdict stays as it was. NOT a verdict the researcher rewrote.
- Draft — an unpublished document (PDF) the researcher uploads so the system can extract research claims from it. Confidential. NOT an own paper (which is already public on arXiv).
- Feedback — the researcher's mark on a digest entry (relevant / not relevant) or on a claim verdict (agree / disagree), or a report of a relevant paper the digest missed, used to tune later ranking and to measure quality. NOT an edit of the interest profile.
- Initial review — a one-off judgement of every paper from a researcher-chosen recent period, run at the end of onboarding (and rerunnable from the profile), bounded by its own one-off limit; its result is shown in the directly related / related otherwise groups. NOT a digest (not tied to one announcement) and NOT an on-demand search (it has its own limit and runs deep analysis on both groups above their thresholds).
- Interface language — the language the product's own texts are shown in (English, Ukrainian or Russian), chosen by the researcher or negotiated from the browser; paper content and the researcher's own text are never translated. NOT the language of a paper.
- Interest profile — the researcher's subscribed arXiv categories plus free-text topics, keywords, methods and method categories that define what "relevant" means. NOT the research claims.
- Model role — the job a model does in the pipeline: reading (summarising raw paper text, a cheap model), judging (relevance scores, claim verdicts and other decisions, a strong model) or answering paper questions (a cheap model; uses the reading role's connection and model until it is bound); each role is bound to one AI connection and model. NOT a pipeline stage (several stages can share a role).
- Method — a short free-text phrase naming a technique the researcher uses in their work (e.g. a sampling, fitting or numerical method), part of the interest profile. NOT a topic: a paper can share a method while being about a different problem.
- Method category — an arXiv category outside the researcher's field that the researcher adds as a source of method papers; its papers are shown only when their method relevance is high for a method in the profile. NOT a subscribed category.
- Method relevance — a 0–100 score saying how much a paper studies one of the researcher's methods in its own right (develops, tests or criticises it) in a form the researcher could use in their own research field, with the method named in the reason; general mathematical theory of the method, or its development for unrelated fields, scores low (ADR-0015). NOT topic relevance, and NOT a mere use of the method.
- One-off limit — the money the researcher allows a single initial review to spend, set before it starts; separate from the daily spending budget. NOT a daily budget.
- Overview card — the researcher's home page after onboarding: a summary of the interest profile, research claims, AI connections, run schedule, counters of what was found and what needs attention, each block leading to the page where it is edited. NOT the analytics (trends and lists over time).
- Paper provenance — for one paper, which models screened and analysed it, through which connections, from which text (abstract only or full text) and paper version, when, and at what cost. NOT the relevance score or verdicts themselves.
- Paper question — one question the researcher types about the papers already in the product, answered once with up to five of those papers, each with a one-sentence explanation and a passage quoted from its abstract that is found verbatim in it; neither the question nor the answer is kept. NOT a conversation (no follow-up turns, no history), NOT an on-demand search (it never fetches papers from arXiv), and NOT a claim verdict.
- Own paper — a paper by the researcher already on arXiv, given by its arXiv identifier, used to propose interests and claims. NOT a draft.
- Question limit — the researcher-set ceiling on money spent on paper questions per day, drawn from inside the spending budget: a question runs only if it fits both. NOT the spending budget, and NOT a per-question price.
- Related otherwise — the review/digest group for papers above the threshold that study one of the researcher's methods in its own right, in a form usable in the researcher's field, from the subscribed or method categories. NOT a paper that merely applies such a method to a different problem (that one is not related for now).
- Relevance score — the pair of 0–100 scores, topic relevance and method relevance, that screening gives a paper against the interest profile, with a one-sentence reason; the pair decides the paper's group. NOT a claim verdict.
- Research claim — one short statement of the researcher's own scientific result (e.g. a measured value, a predicted effect and its conditions) that new papers are compared against. NOT an interest topic.
- Researcher — the one scientist who owns this instance: sets the profile and claims, reads digests, gives feedback, and controls the budget. NOT a visitor.
- Run schedule — the researcher-set daily time or times at which work that costs money or uses a subscription or free limit may run for new announcements; free collecting and ranking happen at once, and "run now" overrides it. NOT the arXiv announcement time.
- Screening — the first, cheap stage: ranking every candidate paper against the interest profile and research claims at no cost, then paid topic and method relevance scores with a one-sentence reason, judged from title and abstract and from the full text only when those do not settle it. NOT deep analysis (no claim verdicts).
- Spending budget — the researcher-set ceiling on money spent on language-model analysis per day, covering the paid part of screening first, then deep analysis, on-demand search and paper questions (the last also capped by the question limit). Free ranking never draws on it, and an initial review spends from its one-off limit instead. Only calls through AI connections that cost money draw on it; calls through free and subscription connections are counted, not priced. NOT a per-paper limit.
- Topic relevance — a 0–100 score saying how closely a paper's research problem matches the researcher's topics and claims. NOT method relevance.
- Visitor — anyone who reaches the instance without being signed in as the researcher. Sees nothing of the researcher's data. NOT a second user (the first version has exactly one researcher).

## Interface terms (en / ru / uk)

One name per concept in every template and catalog.

| Concept | en | ru | uk |
|---|---|---|---|
| Initial review | initial review | первичный обзор | початковий огляд |
| Research claim | research claim (short: claim) | исследовательское утверждение (short: утверждение) | дослідницьке твердження (short: твердження) |
| Digest | digest | дайджест | дайджест |
| Overview page `/` | Overview | Обзор | Огляд |
| `/search` page and menu | Papers by period | Статьи за период | Статті за період |
| `/feedback` page and menu | Ranking quality | Качество подборки | Якість добірки |
| Role `judging` | paper judging | оценка статей | оцінювання статей |
| Role `reading` | paper reading | чтение статей | читання статей |
| Role `judging_analysis` | analysis decision | решение об анализе | рішення про аналіз |
| Role for paper questions | paper questions | вопросы по статьям | питання до статей |
| Paper question page and menu | Ask about papers | Вопрос по статьям | Питання до статей |
| Question limit | question limit | лимит на вопросы | ліміт на питання |

- The short form of "research claim" is used where the context is already about claims, for example a column header on `/claims`. "научное утверждение" and "наукове твердження" are not used.
- "первоначальный", "начальный", "первинний" and similar variants of "initial" are not used.
- Stored role ids (`reading`, `judging`, `judging_analysis`) never appear in a user-facing text; show the role name from this table.

## Invariants

- A supports, contradicts or extends claim verdict must always quote the passage of the paper it rests on; without a quote it can only be unclear.
- A draft can never be sent to an external language-model provider without the researcher's explicit consent for that draft. Research claims are sent to the provider during deep analysis, and methods whenever papers are judged; the researcher is told so when adding the first claim and the first method. Methods are proposed from a draft only after that draft's consent.
- Spending on language-model analysis through connections that cost money can never exceed the spending budget for the day; an initial review spends only from its own one-off limit and can never exceed it.
- A claim verdict always names the paper version it was made on.

## Out of scope

- Sources other than arXiv (journals, bioRxiv, conference proceedings) · the first version proves the idea on one source.
- Using a subscription through a command-line tool where the provider's terms forbid it · protects the researcher's account.
- Several researchers per instance · the first version is a personal tool for one scientist.

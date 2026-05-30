"""Generate a small, self-contained corpus of synthetic user interviews.

Why synthetic: a demo should run for anyone with no data access and no privacy
concerns. The corpus is authored so each transcript has one dominant theme with
distinctive vocabulary, which gives the retrieval metrics real ground truth:
the transcripts whose primary_theme matches a question's theme are exactly the
ones a good search should surface.

Each transcript has eight turns (four participant) so the conversation reads
like an actual interview rather than a one-line bug report: a context turn,
a pain-point quote, a wish/fix elaboration, and an impact statement. All four
participant turns are on-theme by design, so a working retriever has multiple
right answers per transcript and the metrics still measure something real.

Run:  python -m rc.generate_data
Writes: rc/data/transcripts.json and rc/data/questions.json
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

PERSONAS = ["SMB admin", "enterprise PM", "solo designer"]

# Per-theme participant turns. The ordering across the four dicts is aligned:
# CONTEXTS[theme][i], QUOTES[theme][i], ELABORATIONS[theme][i], IMPACTS[theme][i]
# all belong to the same transcript and the same persona (PERSONAS[i]).

THEME_CONTEXTS: dict[str, list[str]] = {
    "onboarding": [
        "We are a twelve-person agency. I was setting things up for the whole team "
        "and needed to get everyone in by end of day so we could use it on Monday.",
        "I am a product manager at a four thousand person company. Setup involved "
        "coordinating with IT for SSO, which the onboarding flow did not anticipate.",
        "I work freelance, so it is just me. I was evaluating this on a Sunday "
        "because I had time to actually sit and try things.",
    ],
    "pricing": [
        "We are a small marketing team, eight seats. Cost is the first thing my "
        "boss looks at, so I was trying to figure out what plan to recommend.",
        "Our procurement process needs a fixed quote up front. I was building the "
        "budget case for the next fiscal year and needed numbers I could defend.",
        "I pay for my own tools, so it has to be worth it on a per-month basis to "
        "me personally. There is no expense report to hide behind.",
    ],
    "mobile": [
        "Our team is mostly remote and a lot of us check things on phones during "
        "the day. The mobile app is supposed to be where we get quick visibility.",
        "Our field sales team is on Android phones in customer meetings. Mobile is "
        "not a nice-to-have for us, it is the primary surface.",
        "I use the mobile app to triage notifications when I am away from my desk. "
        "Tap, glance, get back to it.",
    ],
    "integrations": [
        "We live in Slack and our CRM. Any tool that does not talk to those two "
        "is extra work for me to bridge by hand every day.",
        "We have a Zapier setup that feeds three downstream systems. The "
        "integration is load-bearing for our weekly reporting pipeline.",
        "I am a one-person shop, but I still need things to flow between Figma, "
        "Notion, and my client billing tool.",
    ],
    "support": [
        "When something breaks, I am the one our team comes to. So when I cannot "
        "answer a question fast, the whole team is waiting on me.",
        "We have an SLA we need to hit with our internal customers. Vendor "
        "responsiveness directly feeds into that number every month.",
        "There is no one else to ask, so when I am stuck I am really stuck. "
        "Support is my safety net.",
    ],
}

# Each theme maps to three participant statements rich in that theme's language.
THEME_QUOTES: dict[str, list[str]] = {
    "onboarding": [
        "Honestly the onboarding felt long. I had to create an account, verify my "
        "email, then walk through five setup screens before I could do anything useful.",
        "The getting started checklist was confusing. It was not clear which steps "
        "were required versus optional, so I skipped the wrong ones and got stuck.",
        "First time setup asked me to invite my whole team before I had even tried "
        "the product myself, which felt backwards and slowed down our initial setup.",
    ],
    "pricing": [
        "The pricing page was hard to parse. The tiers all looked similar and I could "
        "not tell what justified the jump in cost to the higher plan.",
        "Billing surprised us. We upgraded expecting one price and the invoice was "
        "higher because of per-seat charges nobody flagged during the sales call.",
        "For a small team the plans feel expensive. I would pay if the value were "
        "clearer, but the cheaper tier is missing the one feature we actually need.",
    ],
    "mobile": [
        "The mobile app crashes whenever I open a long report on my phone. On iOS "
        "especially it freezes and I have to force close it.",
        "Everything is slow on mobile. Loading the dashboard on Android takes forever "
        "compared to the desktop site.",
        "There is a bug on the phone app where tapping a notification opens the wrong "
        "screen. It has been broken for weeks.",
    ],
    "integrations": [
        "We really need a Slack integration. Right now I export data manually and "
        "paste it in, which defeats the point of having an API at all.",
        "The Zapier connection kept breaking. Every time the webhook fired it sent "
        "duplicate records into our CRM.",
        "I wish it connected to our existing tools. Without a proper integration or "
        "API access we cannot automate any of the handoff.",
    ],
    "support": [
        "Support response time is rough. I opened a ticket about a billing issue and "
        "did not hear back for four days.",
        "The documentation is thin. When I had a question the help articles did not "
        "cover it and the chat support was slow to reply.",
        "When something breaks, getting help is painful. The support team is friendly "
        "but the reply time on tickets is too long for an urgent problem.",
    ],
}

# A second on-theme participant turn per transcript. Keeping the elaboration on
# the same theme makes each transcript coherent and gives retrieval a clean
# signal, which is what real interview transcripts look like anyway.
THEME_ELABORATIONS: dict[str, list[str]] = {
    "onboarding": [
        "If the onboarding had a clearer guided setup, I would have been productive "
        "on day one instead of day three.",
        "A shorter getting started flow with sensible defaults would have saved me "
        "from the confusing setup screens.",
        "I would redo the first time setup so that trying the product comes before "
        "any team invitation step in onboarding.",
    ],
    "pricing": [
        "Clearer pricing tiers and an upfront billing breakdown would make the "
        "upgrade decision much easier.",
        "If the plan comparison showed exactly which feature unlocks at each price, "
        "the cost would feel justified.",
        "Per-seat billing charges should be shown before checkout so the plan price "
        "is not a surprise on the invoice.",
    ],
    "mobile": [
        "If the mobile app stopped crashing on large reports, I would actually use it "
        "on my phone day to day.",
        "The Android app needs to load the dashboard faster; the mobile experience "
        "lags the desktop site badly.",
        "Fixing the notification bug on the phone app is the single thing that would "
        "improve mobile for me.",
    ],
    "integrations": [
        "A native Slack integration and a stable webhook would let us drop the manual "
        "export step entirely.",
        "If the Zapier integration stopped sending duplicate records, our CRM sync "
        "through the API would finally be reliable.",
        "Proper API access and prebuilt integrations are what we need to automate the "
        "handoff between our tools.",
    ],
    "support": [
        "Faster support response times and a visible ticket status would make outages "
        "far less stressful.",
        "Better documentation and quicker chat support replies would cut the number of "
        "support tickets we file.",
        "If the support team replied to urgent tickets within a day, the slow response "
        "time problem would mostly disappear.",
    ],
}

# Closing turn: the business or personal impact of the issue. Keeps the
# transcript on-theme while sounding like the kind of "what does this cost
# you" answer a moderator would actually probe for.
THEME_IMPACTS: dict[str, list[str]] = {
    "onboarding": [
        "We lost a full afternoon to the onboarding. By the time everyone was set "
        "up, the project we wanted to use this for was already half-done in another tool.",
        "Rollout slipped by two weeks because we had to redo the org setup once IT "
        "got involved. That made my exec sponsor visibly impatient with the evaluation.",
        "I almost gave up and went back to my old tool. If a friend had not told me "
        "to skip the team invite step, I would have written this product off entirely.",
    ],
    "pricing": [
        "I ended up not recommending the upgrade. The CFO said no when I could not "
        "explain the price jump, and we are still on the cheaper plan that is missing "
        "the analytics feature we actually need.",
        "Finance bounced our renewal back twice because the per-seat charges did not "
        "match what I had submitted. It cost us a month and a half of back-and-forth.",
        "I am still on the cheaper tier and I work around the missing feature manually. "
        "It saves money but adds maybe two hours a week of busywork.",
    ],
    "mobile": [
        "We stopped sending people to the mobile app. Now we just send long-form "
        "emails with PDFs, which kind of defeats the point of having a live dashboard.",
        "Sales reps started taking screenshots of the desktop dashboard before going "
        "into meetings, because the Android app is too slow to be usable live.",
        "I muted notifications because tapping them sends me to the wrong place. So "
        "now I miss things I would otherwise want to act on.",
    ],
    "integrations": [
        "I spend about an hour a day copy-pasting between this product and Slack. "
        "That hour was supposed to be the time this tool saved me in the first place.",
        "Duplicate records broke our weekly executive report twice last quarter. I "
        "had to write a reconciliation script in Python just to clean up the Zapier mess.",
        "I picked a competitor for the last project specifically because it had a "
        "Figma plugin. I would prefer this product but the integration gap blocked it.",
    ],
    "support": [
        "Twice in the last quarter we had to switch to a backup tool for a day or two "
        "because support could not unblock us in time. That is bad for trust.",
        "I had to escalate to our account manager twice to get tickets moved along. "
        "That is fine once, but it is becoming the only way to get a real response.",
        "I lost a half-day of billable work last week waiting for a chat reply on "
        "something the docs should have covered. That is real money to me as a freelancer.",
    ],
}

INTERVIEWER_PROMPTS = {
    "context": "Before we dig in, give me a sense of your role and what you were trying to do with the product.",
    "experience": "Thanks for making the time. Walk me through a recent experience with the product.",
    "followup": "Got it. Can you say more about what that was like for you?",
    "impact": "When that happened, what was the impact on you or the team?",
}


def build_transcripts() -> list[dict]:
    transcripts: list[dict] = []
    n = 0
    for theme, quotes in THEME_QUOTES.items():
        for i, quote in enumerate(quotes):
            n += 1
            persona = PERSONAS[(n - 1) % len(PERSONAS)]
            turns = [
                {"speaker": "interviewer", "text": INTERVIEWER_PROMPTS["context"]},
                {"speaker": "participant", "text": THEME_CONTEXTS[theme][i]},
                {"speaker": "interviewer", "text": INTERVIEWER_PROMPTS["experience"]},
                {"speaker": "participant", "text": quote},
                {"speaker": "interviewer", "text": INTERVIEWER_PROMPTS["followup"]},
                {"speaker": "participant", "text": THEME_ELABORATIONS[theme][i]},
                {"speaker": "interviewer", "text": INTERVIEWER_PROMPTS["impact"]},
                {"speaker": "participant", "text": THEME_IMPACTS[theme][i]},
            ]
            transcripts.append(
                {
                    "id": f"GQ-{n:03d}",
                    "persona": persona,
                    "primary_theme": theme,
                    "turns": turns,
                }
            )
    return transcripts


def build_questions() -> list[dict]:
    return [
        {
            "id": "Q1",
            "theme": "onboarding",
            "text": "What frustrates users about onboarding and initial setup?",
        },
        {
            "id": "Q2",
            "theme": "pricing",
            "text": "How do users feel about pricing, plans, and billing?",
        },
        {
            "id": "Q3",
            "theme": "mobile",
            "text": "What problems are users hitting on the mobile app?",
        },
        {
            "id": "Q4",
            "theme": "integrations",
            "text": "What integrations do users want or struggle with?",
        },
        {
            "id": "Q5",
            "theme": "support",
            "text": "What do users say about customer support and documentation?",
        },
    ]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    transcripts = build_transcripts()
    questions = build_questions()
    (DATA_DIR / "transcripts.json").write_text(json.dumps(transcripts, indent=2))
    (DATA_DIR / "questions.json").write_text(json.dumps(questions, indent=2))
    print(f"Wrote {len(transcripts)} transcripts and {len(questions)} questions to {DATA_DIR}")


if __name__ == "__main__":
    main()

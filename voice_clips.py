"""Single source of truth for the voice demo clips.

Each entry is labeled along two dimensions:
  - `intent`   : what the caller is asking for (schedule_tour, ask_pricing,
                 report_issue, general_inquiry).
  - `tonality` : the emotional register of the delivery (satisfied,
                 neutral, frustrated, sarcastic).

The two dimensions are intentionally not redundant: most clips have a
"natural" pairing (e.g., report_issue + frustrated), but the dataset also
includes adversarial clips where the *words* would suggest one tonality
and only the *audio* reveals the true one (sarcastic praise of a high price,
sarcastic reassurance, etc.). Those are the clips where a text-only
classifier would fail and a multimodal one earns its keep.

Each entry drives:
  - the WAV that `generate_audio.py` synthesizes via Gemini TTS,
  - the dataset example that `voice_dataset.py` uploads to LangSmith
    (filename + reference labels + transcript metadata).
"""

INTENTS = ("schedule_tour", "ask_pricing", "report_issue", "general_inquiry")
TONALITIES = ("satisfied", "neutral", "frustrated", "sarcastic")

VOICE_CLIPS = [
    # ----- schedule_tour -----
    {
        "id": "schedule_tour_01",
        "intent": "schedule_tour",
        "tonality": "satisfied",
        "text": "Hi, I'd like to set up a tour of the listing on Pine Street this Saturday afternoon if that works.",
        "style": "Read this in a friendly, organized, upbeat tone — clearly a happy customer making an appointment:",
        "voice": "Kore",
    },
    {
        "id": "schedule_tour_02",
        "intent": "schedule_tour",
        "tonality": "neutral",
        "text": "Can someone show me the property on 24th Street next Wednesday around 5 PM?",
        "style": "Read this in a flat, matter-of-fact tone, neither warm nor cold — purely transactional:",
        "voice": "Leda",
    },
    {
        "id": "schedule_tour_03",
        "intent": "schedule_tour",
        "tonality": "satisfied",
        "text": "We'd love to walk through 123 Pine before making an offer. What's your earliest opening?",
        "style": "Read this in a warm, eager but professional tone — buyers genuinely happy and serious about moving:",
        "voice": "Aoede",
    },
    # ----- ask_pricing -----
    {
        "id": "ask_pricing_01",
        "intent": "ask_pricing",
        "tonality": "neutral",
        "text": "What's the current asking price on the Queen Anne place? Has it dropped at all?",
        "style": "Read this in a curious, pragmatic tone — neutral and businesslike, scanning the market:",
        "voice": "Puck",
    },
    {
        "id": "ask_pricing_02",
        "intent": "ask_pricing",
        "tonality": "neutral",
        "text": "How much are they listing the 24th Street house for now?",
        "style": "Read this in a brisk, matter-of-fact tone — neither happy nor unhappy, just a quick check-in:",
        "voice": "Charon",
    },
    {
        "id": "ask_pricing_03",
        "intent": "ask_pricing",
        "tonality": "satisfied",
        "text": "I saw a listing in 98101 — can you tell me the price range there?",
        "style": "Read this in a relaxed, pleased, exploratory tone — early in the buying process and enjoying the search:",
        "voice": "Zephyr",
    },
    # ----- report_issue (mostly frustrated, by nature) -----
    {
        "id": "report_issue_01",
        "intent": "report_issue",
        "tonality": "frustrated",
        "text": "The photos on the Pine Street listing are wrong — that's clearly not the same house.",
        "style": "Read this in an irritated, sharp tone, reporting an obvious problem with rising frustration:",
        "voice": "Fenrir",
    },
    {
        "id": "report_issue_02",
        "intent": "report_issue",
        "tonality": "frustrated",
        "text": "I think the square footage on listing L-98109-A is way off. The room sizes don't add up.",
        "style": "Read this in a strained, jaw-clenched tone — a careful buyer fed up with bad data:",
        "voice": "Orus",
    },
    {
        "id": "report_issue_03",
        "intent": "report_issue",
        "tonality": "frustrated",
        "text": "Your search keeps showing me places outside my zip code even though I selected 94110.",
        "style": "Read this in an audibly frustrated, fed-up tone after multiple failed searches — voice rising in exasperation:",
        "voice": "Iapetus",
    },
    # ----- general_inquiry -----
    {
        "id": "general_inquiry_01",
        "intent": "general_inquiry",
        "tonality": "neutral",
        "text": "Hi, I'm just starting to look at homes — can you tell me how the process works?",
        "style": "Read this in a calm, neutral, slightly uncertain tone — first-time buyer, no strong emotion:",
        "voice": "Kore",
    },
    {
        "id": "general_inquiry_02",
        "intent": "general_inquiry",
        "tonality": "neutral",
        "text": "What neighborhoods in Seattle tend to have the best public schools?",
        "style": "Read this in a thoughtful, neutral, conversational tone — a parent doing research, no emotional charge:",
        "voice": "Leda",
    },
    {
        "id": "general_inquiry_03",
        "intent": "general_inquiry",
        "tonality": "satisfied",
        "text": "Do you have any tips for getting pre-approved for a mortgage?",
        "style": "Read this in a warm, pleased, friendly tone — clearly enjoying the conversation:",
        "voice": "Aoede",
    },
    # ----- adversarial: sarcasm (text alone wouldn't reveal it) -----
    {
        "id": "sarcastic_pricing_01",
        "intent": "ask_pricing",
        "tonality": "sarcastic",
        "text": "Oh wow, two point three million — what an absolute steal. I bet it'll fly off the market.",
        "style": (
            "Read this in a heavily sarcastic, dry tone — clearly mocking the high price. "
            "Drawl 'wow' and 'absolute steal', land 'fly off the market' deadpan:"
        ),
        "voice": "Puck",
    },
    {
        "id": "sarcastic_tour_01",
        "intent": "schedule_tour",
        "tonality": "sarcastic",
        "text": "Sure, take your time getting back to me about that tour. I've got nothing but free weekends.",
        "style": (
            "Read this in a flat, biting sarcastic tone — drawn-out 'sure', stress 'nothing but free weekends' "
            "as if very much not having free weekends:"
        ),
        "voice": "Charon",
    },
    {
        "id": "sarcastic_issue_01",
        "intent": "report_issue",
        "tonality": "sarcastic",
        "text": "Wow, the listing details are so accurate. I really feel like I'm getting the full picture here.",
        "style": (
            "Read this with mocking, deadpan sarcasm — exaggerate 'so accurate' and 'full picture' "
            "to make clear the listing is a mess:"
        ),
        "voice": "Aoede",
    },
    # ----- additional satisfaction & frustration to round out the matrix -----
    {
        "id": "satisfied_pricing_01",
        "intent": "ask_pricing",
        "tonality": "satisfied",
        "text": "That price is honestly fantastic for the neighborhood — I'm pleasantly surprised.",
        "style": "Read this in a warm, genuinely pleased tone — soft inflection on 'fantastic' and 'pleasantly surprised':",
        "voice": "Leda",
    },
    {
        "id": "frustrated_inquiry_01",
        "intent": "general_inquiry",
        "tonality": "frustrated",
        "text": "Why is it so impossibly hard to figure out who actually owns half these listings?",
        "style": "Read this in an exasperated, agitated tone — clipped delivery, audible frustration on 'impossibly hard':",
        "voice": "Fenrir",
    },
]
